"""SPARK-G grounder (g2b, the paper model; trained by g2b_train_ddp.py, run by g2b_infer.py). Inference input = video + question only.
Pipeline: pass 1 (no grad) [sys][video][question] -> video states V, question-blind boundary head on the per-patch means -> proposals (runs of
1..run_max=2 segments between boundary peaks >= thr_b, N_max cap, deterministic rank = mean endpoint boundary probability, ties shorter then
earlier) -> candidate tokens (attention pooling with learned queries over ALL video tokens inside [s, e] + optional boundary context + time
embedding; explicit timestamp text per candidate) -> pass 2 [sys][video][question][<candidates> 's-e' <cand> ... </candidates><select>
<SEL>][<fb> per selection]</select>[event blocks] as ONE ordinary forward (the cache-gradient path is not implemented) ->
pointer: step t state h_t (at <SEL>, then at each fed-back token), logit_tj = content(h_t, z_j) + prior_j(t) and an END logit (+ prior END),
masks: no repeat, tIoU < nms with chosen, k_max, >= 1 event. Greedy at inference; END bias is the only calibrated scalar.
Token conventions: candidate placeholder <|box_start|>, fed-back placeholder <|box_end|>, SELECT-start <|quad_start|> (all three have
their input embedding replaced through a forward hook on the input embedding layer). Candidate input embedding e_j = s * LN(W c_j) with s
initialised to the per-element RMS of the text embedding table. Fed-back input after choosing j = fb(e_j) + sel_type (fb initialised to the
identity): the chosen candidate's INPUT embedding, because its output state z_j is not available inside one ordinary teacher-forced forward.
z_j = last-layer state at candidate j's placeholder. Quality head q_j = sigmoid(MLP(z_j)) (aux; re-ranking off by default).
Options (cfg): prior none|frozen|joint, ctx 1|0 (boundary context), label soft|best (training), rerank 0 (inference weight).
This module never reads GT or candidate-GT files; training labels are in g2b_data.py."""
import copy, math, os, sys
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g1_model as GM, g2_model as M2, stage_g as SG
from g2_model import tiou, time_feats, ev_text, NTF
PDEF = dict(d=512, n_q=2, n_max=48, run_max=2, k_max=4, thr_b=.5, nms=.5, ctx=1, ctx_w=1., prior='frozen', bnd_layers=4, rerank=0., bnd_arch='conv', rel_interv=0, rel_repr='full')
# options: bnd_arch 'tf' (the paper setting) = LN -> Linear(D, 256) -> + sinusoidal encoding of the patch time (in patch units, .5 s) -> 2 bidirectional
# pre-LN transformer layers (4 heads, FFN 1024, GELU, dropout .1) -> LN -> Linear(256, 1); padding masked in attention (key padding) and loss.
# rel_interv 1: learned null vectors for do(E_i = empty) on f_R (pooled visual and description state of E_i), training-only auxiliary.
TF_D, TF_H, TF_FF, TF_L, TF_DROP, PATCH_S = 256, 4, 1024, 2, .1, .5


def sincos(t, d=TF_D):
    """t (..., T) times in seconds -> (..., T, d) sinusoidal encoding of t / PATCH_S (patch units)"""
    x = t.float()[..., None] / PATCH_S; k = torch.arange(d // 2, device=t.device, dtype=torch.float32); om = torch.exp(-math.log(10000.) * 2 * k / d)
    return torch.cat([torch.sin(x * om), torch.cos(x * om)], -1)
TOK_C, TOK_F, TOK_S = '<|box_start|>', '<|box_end|>', '<|quad_start|>'
NH, NE = 9, 7


def mlp(a, b, c):
    return nn.Sequential(nn.LayerNorm(a), nn.Linear(a, b), nn.GELU(), nn.Linear(b, c))


def fmt(x):
    return '%.1f' % x


def tiou_mat(C):
    N = len(C); M = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N): M[i, j] = M[j, i] = tiou(C[i], C[j])
    return M


def allowed(C, hist, k_max, nms, TM=None):
    """-> (candidate mask (N) bool, END allowed, stop): no repeats, tIoU < nms with every chosen candidate; END only after >= 1 selection;
    stop (no further step) when k_max candidates are chosen or nothing is allowed after >= 1 selection"""
    N = len(C); TM = tiou_mat(C) if TM is None else TM; m = np.ones(N, dtype=bool)
    for h in hist:
        m[h] = False; m &= TM[h] < nms
    stop = len(hist) >= k_max or (len(hist) >= 1 and not m.any())
    return m, len(hist) >= 1, stop


# ------------------------------------------------------------------------------------------------ prior (time features + selection history)
def hist_feats(C, T, hist):
    """(N, NH) per-candidate history features given the chosen list (order of selection)"""
    out = []; last = C[hist[-1]] if hist else None
    for c in C:
        if last is None: out.append([len(hist) / 4., 0., 0., 0., 0., 0., 0., 0., 0.]); continue
        mx = max(tiou(c, C[h]) for h in hist); gap = min(min(abs(c[0] - C[h][1]), abs(C[h][0] - c[1])) for h in hist)
        out.append([len(hist) / 4., 1., (c[0] - last[1]) / T, (c[0] - last[0]) / T, (c[1] - last[1]) / T, tiou(c, last), float(c[0] >= last[1] - 1e-6), mx, gap / T])
    return torch.tensor(out, dtype=torch.float32).reshape(len(C), NH)


def end_feats(C, T, hist):
    last = C[hist[-1]] if hist else None
    return torch.tensor([len(hist) / 4., float(last is not None), (last[1] / T) if last else 0., ((T - last[1]) / T) if last else 1., T / 60., sum(C[h][1] - C[h][0] for h in hist) / T, 1.], dtype=torch.float32)


class Prior(nn.Module):
    """time-only pointer prior: candidate logit = MLP(time features, history features), END logit = MLP(history-only features)"""
    def __init__(s, hid=64):
        super().__init__(); s.c = mlp(NTF + NH, hid, 1); s.e = mlp(NE, hid, 1)

    def forward(s, tf, C, T, hist):
        dev = tf.device; return s.c(torch.cat([tf, hist_feats(C, T, hist).to(dev)], -1)).squeeze(-1), s.e(end_feats(C, T, hist).to(dev)).squeeze(-1)


# ------------------------------------------------------------------------------------------------ main module
class PointerSel(nn.Module):
    def __init__(s, D, emb_rms, cfg=None):
        super().__init__(); c = s.cfg = dict(PDEF, **(cfg or {})); d = c['d']; s.D = D
        s.b_in = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 256))      # boundary head (question-blind): residual dilated temporal convs
        if c['bnd_arch'] == 'conv':
            s.b_cv = nn.ModuleList([nn.Conv1d(256, 256, 5, padding=2 * dl, dilation=dl) for dl in (1, 2, 4, 1)[:c['bnd_layers']]])
            s.b_nm = nn.ModuleList([nn.GroupNorm(1, 256) for _ in s.b_cv])
        elif c['bnd_arch'] == 'tf':   # 2-layer temporal transformer
            s.b_tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(TF_D, TF_H, TF_FF, TF_DROP, activation='gelu', batch_first=True, norm_first=True), TF_L, enable_nested_tensor=False)
            s.b_ln = nn.LayerNorm(TF_D)
        else: raise ValueError(c['bnd_arch'])
        s.b_out = nn.Linear(256, 1)
        s.vtok = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d)); s.pk = nn.Linear(d, d); s.pq = nn.Parameter(torch.randn(c['n_q'], d) * .02)   # attention pooling
        s.tenc = mlp(NTF, d, d)
        if c['ctx']: s.vpat = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d)); s.cmlp = mlp(5 * d + 4, d, d)
        s.cin = mlp(c['n_q'] * d + d + (d if c['ctx'] else 0), d, d); s.cout = nn.Linear(d, D)
        s.e_scale = nn.Parameter(torch.tensor(float(emb_rms))); s.sel_start = nn.Parameter(torch.randn(D) * float(emb_rms))
        s.fb = nn.Linear(D, D); s.sel_type = nn.Parameter(torch.zeros(D))
        with torch.no_grad(): s.fb.weight.copy_(torch.eye(D)); s.fb.bias.zero_()
        s.hq = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d)); s.zk = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d)); s.end = mlp(D, d, 1); s.end_b = nn.Parameter(torch.zeros(1))
        s.qual = mlp(D, d, 1)
        s.prior = Prior() if c['prior'] != 'none' else None
        if c['rel_repr'] == 'vis': s.ev_fuse_vis = nn.Sequential(nn.LayerNorm(2 * D), nn.Linear(2 * D, D))   # rel_repr 'vis': f_R reps without the description state
        if c['rel_interv'] == 1: s.null_vis = nn.Parameter(torch.randn(D) * .02); s.null_desc = nn.Parameter(torch.randn(D) * .02)

    def rep_vis(s, V, ts, hq, a, b):
        """rel_repr 'vis': f_R event representation of the interval [a, b] = ev_fuse_vis([mean of the video states of the patches
        inside [a, b] (stage_g.event_reps pooling; all patches if none); question state]) -- identical for a GT event and a candidate segment
        with the same interval"""
        idx = [k for k in range(len(ts)) if a - 1e-6 <= ts[k] <= b + 1e-6]
        vis = V[idx].float().mean((0, 1, 2)) if idx else V.float().mean((0, 1, 2))
        return s.ev_fuse_vis(torch.cat([vis, hq.float()]))

    def boundary(s, Vp, ts=None, det=False):
        """Vp (t, D) per-patch means, ts patch times (seconds; required for 'tf') -> (t) boundary logits. det: dropout off (pass-1 / proposal
        use while training) without changing the module mode."""
        if s.cfg['bnd_arch'] == 'conv':
            h = s.b_in(Vp.float()).T[None]
            for cv, nm in zip(s.b_cv, s.b_nm): h = h + F.gelu(nm(cv(h)))
            return s.b_out(h[0].T).squeeze(-1)
        assert ts is not None, "bnd_arch 'tf' needs the patch times"
        return s.boundary_batch(Vp[None], torch.as_tensor(np.asarray(ts, dtype=np.float32), device=Vp.device)[None], None, det)[0]

    def boundary_batch(s, X, tB, pad=None, det=False):
        """'tf' head on a padded batch: X (B, t, D), tB (B, t) seconds, pad (B, t) bool True = padding -> (B, t) logits (padding rows are
        excluded from attention; callers exclude them from the loss)"""
        h = s.b_in(X.float()) + sincos(tB)
        was = s.b_tf.training
        if det: s.b_tf.eval()
        try: h = s.b_tf(h, src_key_padding_mask=pad)
        finally: s.b_tf.train(was)
        return s.b_out(s.b_ln(h)).squeeze(-1)

    def cand_emb(s, V, ts, C, T, bprob):
        """V (t, h, w, D) pass-1 video states (detached), ts patch times, C candidates, bprob (t) pass-1 boundary probabilities -> (N, D) input
        embeddings (gradient into the pooling / context / time parameters only)"""
        c = s.cfg; d = c['d']; dev = V.device; t = V.shape[0]; N = len(C); V = V.detach()
        X = s.vtok(V.reshape(t, -1, V.shape[-1]).float())                                   # (t, hw, d)
        lg = torch.einsum('tpd,qd->tpq', s.pk(X), s.pq) / math.sqrt(d)                     # (t, hw, nq)
        lse = torch.logsumexp(lg, 1); S = torch.einsum('tpq,tpd->tqd', lg.softmax(1), X)  # per patch: (t, nq), (t, nq, d)
        M = torch.zeros(N, t, device=dev, dtype=torch.bool)
        for n, idx in enumerate(M2.patch_index(C, ts)): M[n, idx] = True
        W = (lse[None] + torch.where(M, 0., -1e9)[..., None]).softmax(1)                  # (N, t, nq) softmax over the candidate's tokens
        pooled = torch.einsum('ntq,tqd->nqd', W, S).reshape(N, -1)
        parts = [pooled, s.tenc(time_feats(C, T).to(dev))]
        if c['ctx']:
            P = s.vpat(V.float().mean((1, 2))); w = c['ctx_w']; tsa = np.asarray(ts); rows = []; flags = []
            for (a, b) in C:
                for lo, hi in ((a - w, a), (a, a + w), (b - w, b), (b, b + w), (a, b)):
                    m = (tsa >= lo - 1e-6) & (tsa < hi + 1e-6) if hi > lo else np.zeros(t, bool)
                    rows.append(m / m.sum() if m.any() else m.astype(float)); flags.append(float(m.any()))
            A = torch.tensor(np.stack(rows), device=dev, dtype=torch.float32); Wn = (A @ P).reshape(N, 5, d); fl = torch.tensor(flags, device=dev).reshape(N, 5)
            out_ = (Wn[:, 0] * fl[:, :1] + Wn[:, 3] * fl[:, 3:4]) / (fl[:, 0:1] + fl[:, 3:4]).clamp_min(1)
            near = lambda x: float(bprob[int(np.argmin(np.abs(tsa - x)))]) if 0 < x < T - 1e-6 else .5
            pb = torch.tensor([[near(a), near(b), fl[n, 0].item(), fl[n, 3].item()] for n, (a, b) in enumerate(C)], device=dev)
            parts.append(s.cmlp(torch.cat([Wn[:, 0], Wn[:, 1], Wn[:, 2], Wn[:, 3], Wn[:, 4] - out_, pb], -1)))
        h = s.cout(s.cin(torch.cat(parts, -1)))
        return s.e_scale * F.layer_norm(h, (s.D,))

    def feed(s, e):
        """fed-back input embedding for a chosen candidate (input-side state, see module doc)"""
        return s.fb(e) + s.sel_type

    def content(s, Hs, Z):
        """Hs (S, D) step states, Z (N, D) candidate states -> (S, N) content logits, (S) END content logits"""
        return (s.hq(Hs.float()) @ s.zk(Z.float()).T) / math.sqrt(s.cfg['d']), s.end(Hs.float()).squeeze(-1) + s.end_b

    def quality(s, Z):
        return s.qual(Z.float()).squeeze(-1)

    def prior_logits(s, C, T, hist, dev):
        if s.prior is None: return None
        return s.prior(time_feats(C, T).to(dev), C, T, hist)


# ------------------------------------------------------------------------------------------------ text / LM passes
def cand_text(C):
    return '<candidates>\n' + ''.join('  %s-%s %s\n' % (fmt(a), fmt(b), TOK_C) for a, b in C) + '</candidates>\n<select>' + TOK_S


def target_text(C, n_sel, blocks):
    return cand_text(C) + TOK_F * n_sel + '</select>\n' + ev_text(blocks)


class Inject:
    """forward hook on the input embedding layer: rows at given positions replaced by given vectors (keeps their gradient)"""
    def __init__(self, G):
        self.emb = G.lm.get_input_embeddings(); self.pos = None; self.vec = None; self.h = self.emb.register_forward_hook(self.fn)

    def fn(self, mod, inp, out):
        if self.pos is None: return out
        assert out.shape[1] > int(self.pos.max()), 'injection positions outside the sequence'
        o = out.clone(); o[0, self.pos] = self.vec.to(o.dtype); return o

    def __call__(self, pos, vec):
        self.pos, self.vec = pos, vec; return self

    def __enter__(self): return self

    def __exit__(self, *a): self.pos = self.vec = None


def emb_rms(G):
    W = G.lm.get_input_embeddings().weight; return float(W.float().pow(2).mean(-1).sqrt().mean())


def tok_ids(G):
    t = G.P.tokenizer; ids = [t.convert_tokens_to_ids(x) for x in (TOK_C, TOK_F, TOK_S)]; assert all(isinstance(i, int) and i >= 0 for i in ids); return ids


def pass2(G, PS, inj, r, C, E, fb_idx, blocks, ce=True, w_blk=None, cache=False, logits_keep=None):
    """ONE ordinary forward over [sys][video][question][candidates][SEL][fb x len(fb_idx)]</select>[event blocks].
    E (N, D) candidate embeddings (grad), fb_idx chosen candidate indices (teacher in training). blocks None -> prefix only (ends at <SEL>,
    no '<|im_end|>'; for cached greedy decoding). -> dict(V, Q, hq, ts, t, h, w, T, Z (N, D), Hs (1 + n_fb, D), ce, ev_states, cache, ...)"""
    idc, idf, ids_ = tok_ids(G); prefix = blocks is None
    tgt = cand_text(C) if prefix else target_text(C, len(fb_idx), blocks)
    b, n_t, meta = G.encode(r, tgt, with_target=not prefix); ids = b['input_ids'][0]; L = len(ids); base = L - n_t
    pc = (ids == idc).nonzero().flatten(); pf = (ids == idf).nonzero().flatten(); ps_ = (ids == ids_).nonzero().flatten()
    assert len(pc) == len(C) and len(pf) == (0 if prefix else len(fb_idx)) and len(ps_) == 1, (len(pc), len(C), len(pf), len(ps_))
    vec = [E, PS.sel_start[None].to(E.dtype)] + ([PS.feed(E[torch.as_tensor(fb_idx, device=E.device)])] if len(fb_idx) and not prefix else [])
    pos = torch.cat([pc, ps_] + ([pf] if len(fb_idx) and not prefix else []))
    kw = dict(output_hidden_states=True, use_cache=cache)
    kw['logits_to_keep'] = logits_keep if logits_keep is not None else ((n_t + 1) if (ce and not prefix) else 1)
    with inj(pos, torch.cat(vec, 0)):
        out = G.lm(**b, **kw)
    H = out.hidden_states[-1][0]
    if not cache: G.lm.model.rope_deltas = None
    t, Hg, Wg = [int(x) for x in b['video_grid_thw'][0]]; h, w = Hg // 2, Wg // 2
    vpos = (ids == G.vid).nonzero().flatten(); V = H[vpos].reshape(t, h, w, -1)
    qpos = torch.arange(int(vpos[-1]) + 1, base - 5, device=ids.device); Q = H[qpos]
    fi = meta['frames_indices']; ts = [((fi[2 * k] + fi[min(2 * k + 1, len(fi) - 1)]) / 2) / r.get('fps', 4.0) for k in range(t)]
    res = dict(V=V, Q=Q, hq=Q.mean(0), ts=ts, t=t, h=h, w=w, T=float(meta.get('duration') or (ts[-1] + .25)), Z=H[pc], Hs=H[torch.cat([ps_, pf])] if not prefix else H[ps_],
               ce=None, ev_states=[], n_desc_tok=0, cache=out.past_key_values if cache else None, logits=out.logits, ids=ids)
    if not prefix and blocks:
        enc = G.P.tokenizer(tgt, add_special_tokens=False, return_offsets_mapping=True); om = enc['offset_mapping']
        assert enc['input_ids'] == ids[base:base + len(enc['input_ids'])].tolist(), 'target tokenisation differs inside the full sequence'
        wt = torch.zeros(n_t, device=ids.device); pos_ = tgt.index('<evidence>')
        for k, bl in enumerate(blocks):
            c0 = tgt.index('<description>' + bl['description'], pos_) + len('<description>'); c1 = c0 + len(bl['description']); c2 = c1 + len('</description>'); pos_ = c2
            toks = [i for i, (a_, z_) in enumerate(om) if a_ < c1 and z_ > c0]
            res['ev_states'].append(H[base + torch.tensor(toks, device=ids.device)].mean(0))
            for i, (a_, z_) in enumerate(om):
                if a_ < c2 and z_ > c0 and i < n_t: wt[i] = (w_blk[k] if w_blk else 1.)
        if ce:
            lg = out.logits[0, :n_t].float(); l = F.cross_entropy(lg, ids[L - n_t:], reduction='none')
            res['ce'] = (l * wt).sum() / (wt > 0).sum().clamp_min(1); res['n_desc_tok'] = int((wt > 0).sum())
    return res


def pointer_logits(PS, Hs, Z, C, T, hists, use_content=True, use_prior=True):
    """Hs (S, D) step states, hists[t] = history before step t -> list of (cand logits (N), END logit, content part, prior part) per step"""
    dev = Z.device; out = []
    cl, el = PS.content(Hs, Z) if use_content else (None, None)
    for t_, hist in enumerate(hists):
        pr = PS.prior_logits(C, T, hist, dev) if (use_prior and PS.prior is not None) else None
        a = (cl[t_] if cl is not None else 0.) + (pr[0] if pr is not None else 0.); e = (el[t_] if el is not None else 0.) + (pr[1] if pr is not None else 0.)
        out.append((a, e, (cl[t_], el[t_]) if cl is not None else None, pr))
    return out


def step_embed(G, cache, e):
    """one incremental step with a fed-back embedding -> (last-layer state (D), cache). Requires rope_deltas from the prefix pass."""
    out = G.lm(inputs_embeds=e.reshape(1, 1, -1).to(G.lm.get_input_embeddings().weight.dtype), past_key_values=cache, use_cache=True, output_hidden_states=True, logits_to_keep=1)
    return out.hidden_states[-1][0, -1], out.past_key_values


def decode_forced(G, PS, pre, C, T, E, mode='combined', k_max=4, nms=.5, rerank=0.):
    """greedy pointer with END disabled until stop (k_max or nothing allowed): records per step the chosen candidate, the best-candidate logit
    and the END logit. With an END bias b the greedy selection is the prefix up to the first step t >= 1 with END + b > best (the candidate
    argmax does not depend on b) -> one decode serves every b. mode: combined | content | prior. pre = pass2(prefix, cache=True) output;
    the cache is deep-copied (pre['cache'] stays reusable). -> dict(path, best, end, step0 dict)"""
    TM = tiou_mat(C); hist = []; h = pre['Hs'][-1]; cache = copy.deepcopy(pre['cache']) if mode != 'prior' else None; dev = E.device
    Z = pre['Z']; qb = PS.quality(Z).sigmoid().float() if rerank else None; rec = dict(path=[], best=[], end=[])
    while True:
        m, end_ok, stop = allowed(C, hist, k_max, nms, TM)
        if stop or not m.any(): break
        if mode == 'prior':
            a, e = PS.prior_logits(C, T, hist, dev)
        else:
            cl, el = PS.content(h[None], Z); a, e = cl[0], el[0]
            if mode == 'combined' and PS.prior is not None:
                pa, pe = PS.prior_logits(C, T, hist, dev); a = a + pa; e = e + pe
        a = a.float().clone()
        if rerank: a = a + rerank * torch.logit(qb.clamp(1e-4, 1 - 1e-4))
        if not hist: rec['step0'] = dict(cand=[round(float(x), 4) for x in a.tolist()], end=round(float(e), 4))
        a[torch.as_tensor(~m, device=dev)] = -float('inf'); j = int(a.argmax())
        rec['path'].append(j); rec['best'].append(float(a[j])); rec['end'].append(float(e)); hist.append(j)
        if mode != 'prior':
            m2, _, stop2 = allowed(C, hist, k_max, nms, TM)
            if stop2 or not m2.any(): break
            h, cache = step_embed(G, cache, PS.feed(E[j]))
    return rec


def apply_end_bias(rec, b):
    """selection (candidate indices, selection order) for END bias b: greedy stops before step t >= 1 when END_t + b > best_t (ties ->
    candidate); a forced path that ended by k_max / nothing allowed has no further END decision"""
    for t_ in range(1, len(rec['path'])):
        if rec['end'][t_] + b > rec['best'][t_]: return rec['path'][:t_]
    return list(rec['path'])


# ------------------------------------------------------------------------------------------------ cached text generation (inference)
@torch.no_grad()
def feed_ids(G, cache, ids):
    out = G.lm(input_ids=torch.as_tensor(ids, device=G.dev)[None], past_key_values=cache, use_cache=True, logits_to_keep=1)
    return out.logits[0, -1], out.past_key_values


@torch.no_grad()
def greedy_until(G, cache, logits, stop='</description>', max_new=96):
    """greedy continuation from logits (the next-token distribution after the forced text) until the stop string / eos / max_new
    -> (text before the stop string, truncated flag, cache after the generated tokens, logits)"""
    tok = G.P.tokenizer; out = []; eos = {tok.eos_token_id, tok.convert_tokens_to_ids('<|im_end|>')}
    for _ in range(max_new):
        n = int(logits.argmax())
        if n in eos: break
        out.append(n); txt = tok.decode(out, skip_special_tokens=True)
        if stop in txt: return txt[:txt.index(stop)], False, cache, logits, out
        logits, cache = feed_ids(G, cache, [n])
    txt = tok.decode(out, skip_special_tokens=True); return (txt[:txt.index(stop)] if stop in txt else txt), stop not in txt, cache, logits, out


class G2b(nn.Module):
    """G1 (fresh LoRA, f_S ActionSetHead, aux, f_R) + PointerSel"""
    def __init__(self, cfg=None, pcfg=None, dev='cuda'):
        super().__init__()
        self.g1 = GM.G1(None, cfg, dev=dev); self.G, self.H = self.g1.G, self.g1.H; self.dev = dev
        torch.manual_seed(9876); self.PS = PointerSel(self.G.D, emb_rms(self.G), pcfg).to(dev); self.inj = Inject(self.G)

    def load_prior(self, path):
        S = torch.load(path, map_location='cpu', weights_only=False); self.PS.prior.load_state_dict(S['prior']); return S

    def load_ckpt(self, path):
        S = torch.load(path, map_location='cpu', weights_only=False); self.H.load_state_dict(S['head']); self.PS.load_state_dict(S['ps']); named = dict(self.G.named_parameters())
        with torch.no_grad():
            for n, v in S['grounder'].items(): named[n].data.copy_(v.to(named[n].device, named[n].dtype))
        return S
