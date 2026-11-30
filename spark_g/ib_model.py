"""Integrated grounding + answering architecture: Video + Question -> Answer + Grounding with one external call.
In SPARK-G it provides the dual-LoRA language model (DualLoRALinear: LoRA_G of the grounder + LoRA_A of the answering module), the
grounding readers and the system prompt SYS_A used by ec_model / bn_model.
Reuses Stage G unchanged: GModel, Event generation, S1, B3-B K=2 tuples, relation head.
New here:
  DualLoRALinear   LoRA_G (A, B: same state-dict names as the Stage G checkpoints) and LoRA_A (A_a, B_a) on one language model
  ground()         Pass G: free-run grounding, identical rules to stage_g.evaluate (c)
  gt_grounding(), shuffled_grounding()   oracle / donor grounding in the same structure
  EvidenceFusion   tuple features -> event features -> relation message passing -> gated residual on the full video tokens
  IB.pass_a()      Pass A: model's own forward with get_video_features replaced by H_V + delta (mrope, masked_scatter untouched)
  IB.infer()       the single external API
Grounding structure (JSON-able; boxes 0-1000 xyxy, as the heads and labels):
  {source, grid: [t, h, w], ts: [...], text, events: [{id, start, end, description, tokens: [...],
     instants: [{token, time, score, tuples: [{hand, target, tool|absent, obj, pres}]}]}], rel: {"i,j": [before, causes, enables]}} with i < j"""
import math, os, sys, types
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_g as SG
from stage_g import ROLES, parse_events, load_video, VideoMetadata, TP, MP, prompt_text, SYSTEM_PROMPTS
from src.models.fulltrace_aux import coverage
from src.data.video import video_info

SYS_A = 'Answer the question from the video. Answer concisely.'
D = 2048
ALIGN = dict(context_fps=4.0, longest_edge=TP, shortest_edge=MP, merge=2, temporal_patch=2, mask='fulltrace_aux.coverage area fraction on the merged (h, w) grid', instant='S1 token index k = frame pair (2k, 2k+1) of the input list', event='token k in an event iff start <= ts[k] <= end, ts[k] = midpoint of the pair')


class DualLoRALinear(nn.Module):
    """same names and same output as c2model.LoRALinear while state['lora'] == 'g'"""

    def __init__(self, lo, state):
        super().__init__()
        self.base, self.scale, self.A, self.B = lo.base, lo.scale, lo.A, lo.B
        self.A_a = nn.Parameter(lo.A.data.clone()); self.B_a = nn.Parameter(lo.B.data.clone())
        self.state = state

    def forward(self, x):
        m = self.state['lora']
        if m == 'off':
            return self.base(x)
        A, B = (self.A, self.B) if m == 'g' else (self.A_a, self.B_a)
        return self.base(x) + ((x.float() @ A.t()) @ B.t() * self.scale).to(x.dtype)


def dualise(lm, state):
    from c2model import LoRALinear
    n = 0
    for mod in list(lm.modules()):
        for child, sub in list(mod.named_children()):
            if isinstance(sub, LoRALinear):
                setattr(mod, child, DualLoRALinear(sub, state)); n += 1
    return n


def mlp(a, h, b):
    return nn.Sequential(nn.LayerNorm(a), nn.Linear(a, h), nn.GELU(), nn.Linear(h, b))


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0., x1 - x0) * max(0., y1 - y0); u = max(0., a[2] - a[0]) * max(0., a[3] - a[1]) + max(0., b[2] - b[0]) * max(0., b[3] - b[1]) - i
    return i / max(u, 1e-6)


def geometry(tp, dev):
    """role boxes (0-1000) -> relative geometry; absent tool = zeros + flag"""
    def cs(b):
        return [(b[0] + b[2]) / 2000, (b[1] + b[3]) / 2000, max(0., b[2] - b[0]) / 1000, max(0., b[3] - b[1]) / 1000]
    h, o = cs(tp['hand']), cs(tp['target']); has = 'tool' in tp; u = cs(tp['tool']) if has else [0.] * 4
    rel = [o[0] - h[0], o[1] - h[1]] + ([u[0] - h[0], u[1] - h[1], o[0] - u[0], o[1] - u[1]] if has else [0.] * 4)
    return torch.tensor(h + o + u + rel + [iou(tp['hand'], tp['target']), iou(tp['hand'], tp['tool']) if has else 0., iou(tp['tool'], tp['target']) if has else 0., float(has)], device=dev, dtype=torch.float32)


GEOM = 22


def timefeat(x, dev):
    x = torch.tensor(x, device=dev, dtype=torch.float32)
    return torch.cat([x, torch.sin(x * math.pi), torch.cos(x * math.pi), torch.sin(x * 4 * math.pi), torch.cos(x * 4 * math.pi)])


class EvidenceFusion(nn.Module):
    """H_V (t, h, w, D: pre-LLM visual features with within-frame-pair context) + grounding -> delta (t, h, w, D).
    delta = 0 at init (zero last layer). Support, enforced by an explicit mask at any training state: every patch of a token inside a
    predicted event (event context) + the role-box cells of a tuple at its instant (tuple context); exactly 0 elsewhere."""

    def __init__(self, D=D, d=512, residual_scale=.1, rho=.25):
        super().__init__()
        self.d = d; self.residual_scale = residual_scale; self.rho = rho   # fixed residual scale; per-token cap ||delta|| <= rho ||H_V||
        self.role_proj = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))
        self.role_emb = nn.Parameter(torch.randn(3, d) * .02)
        self.tuple_mlp = mlp(3 * d + GEOM + 10 + 1, d, d)      # roles in fixed order hand, tool, target; geometry; time; objectness
        self.pool_phi = mlp(d, d, d)
        self.ev_proj = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))
        self.ev_mlp = mlp(2 * d, d, d)
        self.W_c = nn.Linear(d, d, bias=False); self.W_e = nn.Linear(d, d, bias=False)
        self.rel_gate = nn.Linear(2 * d, d)
        nn.init.zeros_(self.rel_gate.weight); nn.init.constant_(self.rel_gate.bias, -3.)   # sigmoid(-3) = .047 at init
        self.msg_role = mlp(2 * d, d, d)
        self.msg_ev = nn.Linear(d, d)
        self.vis_h = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))
        self.vis_gate = nn.Linear(2 * d, D)
        self.vis_mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, D, bias=False))
        nn.init.zeros_(self.vis_mlp[-1].weight)                # H'_V = H_V exactly at init

    def role_feat(self, Hk, box, ri, h, w):
        """coverage-weighted mean of the frame's tokens, one role of one tuple"""
        c = coverage([box], h, w, device=Hk.device)
        if float(c.sum()) <= 0:                                 # degenerate box: no token
            return self.role_emb[ri], c
        return self.role_proj((c[..., None] * Hk).sum((0, 1)) / c.sum()) + self.role_emb[ri], c

    def forward(self, HV, g, use_tuple=True, use_rel=True, use_visual=True, parts=False, use_event_residual=True):
        HV = HV.float(); t, h, w, Dm = HV.shape; dev = HV.device; d = self.d
        tot = max(g['ts'][-1], 1e-6) if g['ts'] else 1.
        tok = {}                                                # token k -> [num (h, w, d), den (h, w)]
        Z, hs, valid = [], [], []
        for i, e in enumerate(g['events']):
            zs, ws = [], []
            if use_tuple:
                for ins in e['instants']:
                    k = ins['token']
                    if not 0 <= k < t:
                        raise ValueError('instant token %d outside [0, %d)' % (k, t))
                    for tp in ins['tuples']:
                        fs, cs = [], []
                        for ri, r in enumerate(ROLES):
                            if r in tp:
                                f_, c_ = self.role_feat(HV[k], tp[r], ri, h, w); fs.append(f_); cs.append(c_)
                            else:
                                fs.append(torch.zeros(d, device=dev)); cs.append(None)   # absent tool: no feature, no mask
                        rel_t = (ins['time'] - e['start']) / max(e['end'] - e['start'], 1e-6)
                        o = float(tp.get('obj', 1.))
                        x = torch.cat(fs + [geometry(tp, dev), timefeat([ins['time'] / tot, rel_t], dev), torch.tensor([o], device=dev)])
                        z = self.tuple_mlp(x); zs.append(z); ws.append(o)
                        Z.append(dict(event=i, token=k, z=z))
                        for ri in range(3):                     # a tuple's message reaches only its own role boxes
                            if cs[ri] is None:
                                continue
                            m = self.msg_role(torch.cat([z, fs[ri]]))
                            cell = tok.setdefault(k, [torch.zeros(h, w, d, device=dev), torch.zeros(h, w, device=dev)])
                            cell[0] = cell[0] + o * cs[ri][..., None] * m; cell[1] = cell[1] + o * cs[ri]
            if any(not 0 <= k < t for k in e['tokens']):
                raise ValueError('event token outside the grid')
            zev = self.ev_proj(HV[e['tokens']].mean((0, 1, 2))) if e['tokens'] else torch.zeros(d, device=dev)   # empty event: missing, not whole-video
            pool = (torch.tensor(ws, device=dev)[:, None] * self.pool_phi(torch.stack(zs))).sum(0) / max(sum(ws), 1e-6) if zs else torch.zeros(d, device=dev)
            ok_ = bool(e['tokens']) or bool(zs); valid.append(ok_)      # no evidence token and no tuple: zero contribution, no whole-video fallback
            hs.append(self.ev_mlp(torch.cat([zev, pool])) if ok_ else torch.zeros(d, device=dev))
        hp, ms = list(hs), []
        if use_rel and hs:                                      # earlier j -> later i, soft causes / enables only
            for i in range(len(hs)):
                m = torch.zeros(d, device=dev); mass = 0.
                for j in range(i):                              # messages from the original h_j (one-layer propagation)
                    p = g['rel'].get('%d,%d' % (j, i))
                    if p is not None and valid[j] and valid[i]:
                        m = m + p[1] * self.W_c(hs[j]) + p[2] * self.W_e(hs[j]); mass += p[1] + p[2]
                m = m / max(1., mass)                           # bounded by event count, tiny probabilities are not amplified
                ms.append(m)
                hp[i] = hs[i] + torch.sigmoid(self.rel_gate(torch.cat([hs[i], m]))) * m
        ev_at = {}                                              # token -> event indices
        if use_event_residual:
            for i, e in enumerate(g['events']):
                for k in e['tokens']:
                    ev_at.setdefault(k, []).append(i)
        out = dict(Z=Z, h=hs, h_p=hp, m=ms, tok=tok, valid=valid)
        if not use_visual:
            return (None, out) if parts else None
        rows = []; touched = 0; n_clip = 0; pre = []
        gm = []
        for k in range(t):
            if k not in tok and k not in ev_at:
                rows.append(torch.zeros(h, w, Dm, device=dev)); continue
            c = torch.zeros(h, w, d, device=dev)
            if k in tok:
                num, den = tok[k]; c = c + num / den.clamp_min(1.)[..., None]        # overlaps are averaged, weak coverage stays weak
            if k in ev_at:
                c = c + self.msg_ev(torch.stack([hp[i] for i in ev_at[k]]).mean(0))[None, None]
            mask = ((tok[k][1] > 0) if k in tok else torch.zeros(h, w, dtype=torch.bool, device=dev)) | (k in ev_at)
            if not mask.any():                                  # every role box of this token is degenerate
                rows.append(torch.zeros(h, w, Dm, device=dev)); continue
            cc = c[mask]; Hc = HV[k][mask]
            gate = torch.sigmoid(self.vis_gate(torch.cat([self.vis_h(Hc), cc], -1)))
            dl = self.residual_scale * gate * self.vis_mlp(cc); gm.append(gate.detach().mean())
            nd = dl.norm(dim=-1, keepdim=True); cap = self.rho * Hc.norm(dim=-1, keepdim=True); fac = (cap / nd.clamp_min(1e-8)).clamp_max(1.)
            n_clip += int((fac < 1).sum()); pre.append((nd / cap.clamp_min(1e-8)).detach().flatten() * self.rho); dl = dl * fac
            row = torch.zeros(h, w, Dm, device=dev); row[mask] = dl; rows.append(row); touched += int(mask.sum())
        delta = torch.stack(rows)
        sup = delta.detach().norm(dim=-1) > 0; tr_ = (delta.detach().norm(dim=-1)[sup] / HV.norm(dim=-1)[sup].clamp_min(1e-6)) if sup.any() else torch.zeros(1)
        out.update(touched=touched, gate_mean=float(torch.stack(gm).mean()) if gm else 0., delta_ratio=float(delta.detach().norm() / HV.norm().clamp_min(1e-6)),
                   delta_ratio_supported=float((delta.detach()[sup].norm() / HV[sup].norm().clamp_min(1e-6))) if sup.any() else 0., h_token_norm=float(HV.norm(dim=-1).mean()), token_ratio_median=float(tr_.median()), token_ratio_max=float(tr_.max()), clip_frac=n_clip / max(touched, 1), pre_cap_ratio_median=float(torch.cat(pre).median()) if pre else 0., pre_cap_ratio_max=float(torch.cat(pre).max()) if pre else 0.)
        return (delta, out) if parts else delta


# ---------------------------------------------------------------------------------------- grounding sources
def token_ts(meta, r, t):
    fi = meta['frames_indices']
    return [((fi[2 * k] + fi[min(2 * k + 1, len(fi) - 1)]) / 2) / r.get('fps', 4.0) for k in range(t)]


def tokens_of(e, ts):
    return [k for k in range(len(ts)) if e['start'] - 1e-6 <= ts[k] <= e['end'] + 1e-6]


def gt_grounding(it, grid, ts):
    """GT events, instants, tuples, relations in the predicted structure (oracle diagnostic only)"""
    t = grid[0]; ev = it['events']; out = []
    for e in ev:
        by = {}
        for x in it['lab'].get('gt_interactions') or []:
            if x['event'] == e['id'] and x['token'] < t:
                tp = {r: [float(v) for v in x['roles'][r]['box']] for r in ROLES if r in x['roles']}
                tp.update(obj=1., pres=1. if 'tool' in tp else 0.)
                by.setdefault(x['token'], []).append(tp)
        out.append(dict(id=e['id'], start=e['start'], end=e['end'], description=e['description'], tokens=tokens_of(e, ts),
                        instants=[dict(token=k, time=ts[k], score=1., tuples=by[k]) for k in sorted(by)]))
    rel = {}
    for i in range(len(ev)):
        for j in range(i + 1, len(ev)):
            y = it['rel'].get((ev[i]['id'], ev[j]['id']), 0); p = [0., 0., 0.]; p[y] = 1.; rel['%d,%d' % (i, j)] = p
    return dict(source='oracle', grid=list(grid), ts=ts, events=out, rel=rel)


def shuffled_grounding(g, donor, grid, ts):
    """another question's grounding rescaled to this question's timeline and grid (intervention)"""
    t = grid[0]; a = max(ts[-1], 1e-6) / max(donor['ts'][-1], 1e-6) if donor['ts'] else 1.; ev = []
    for e in donor['events']:
        e2 = dict(id=e['id'], start=e['start'] * a, end=e['end'] * a, description=e['description']); e2['tokens'] = tokens_of(e2, ts)
        ins = []
        for x in e['instants']:
            k = min(t - 1, int(round(x['token'] * t / max(donor['grid'][0], 1))))
            ins.append(dict(token=k, time=ts[k], score=x['score'], tuples=x['tuples']))
        e2['instants'] = ins; ev.append(e2)
    return dict(source='shuffled', grid=list(grid), ts=ts, events=ev, rel=donor['rel'])


def safe_parse_events(text):
    """stage_g.parse_events with malformed entries dropped and counted, never raised (format errors are handled consistently)"""
    ev, bad = [], 0
    for m in SG.EV_RE.finditer(text):
        try:
            e = dict(id=m.group(1), start=float(m.group(2)), end=float(m.group(3)), description=m.group(4).strip())
        except ValueError:
            bad += 1; continue
        if not e['description']:                                # the head needs description tokens
            bad += 1; continue
        ev.append(e)
    return ev, dict(closed='</evidence>' in text, parsed=len(ev), dropped=bad)


class IB(nn.Module):
    def __init__(self, ckpt=None, answer_lora='copy', d=512):
        super().__init__()
        self.state = dict(lora='g')
        self.G = SG.GModel()
        self.n_lora = dualise(self.G.lm.model.language_model, self.state)
        self.ckpt = ckpt
        if ckpt:
            m = self.G.load_state_dict(torch.load(ckpt, map_location='cpu'), strict=False)
            assert not m.unexpected_keys, m.unexpected_keys[:3]
            missing = [k for k in m.missing_keys if (k.endswith(('.A', '.B')) or not k.startswith('lm.')) and not k.startswith('b3.head.')]   # b3.head is aux (shared, saved once)
            assert self.G.b3.head is self.G.aux
            assert not missing, missing[:3]
        for mod in self.G.lm.modules():
            if isinstance(mod, DualLoRALinear):
                if answer_lora == 'copy':
                    mod.A_a.data.copy_(mod.A.data); mod.B_a.data.copy_(mod.B.data)
                elif answer_lora == 'zero':
                    mod.B_a.data.zero_()
                else:
                    raise ValueError(answer_lora)
        self.G.requires_grad_(False)
        torch.manual_seed(1234); self.F = EvidenceFusion(d=d).to(self.G.dev)
        self.P = self.G.P; self.tok = self.P.tokenizer; self.lm = self.G.lm
        eos = self.lm.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos]) | {self.tok.convert_tokens_to_ids('<|im_end|>')}
        self._orig_gvf = self.lm.model.get_video_features

    def lora_a_params(self):
        return [p for n, p in self.G.lm.named_parameters() if n.endswith(('.A_a', '.B_a'))]

    def lora_g_params(self):
        return [p for n, p in self.G.lm.named_parameters() if n.endswith(('.A', '.B'))]

    def freeze_phase_a(self):
        self.G.requires_grad_(False)
        for p in self.lora_a_params():
            p.requires_grad_(True)

    # ------------------------------------------------------------------------------------ Pass G
    @torch.no_grad()
    def ground(self, r):
        """free-run grounding: same rules as stage_g.evaluate (c): greedy events to </evidence>, S1 NMS (<=5, >=.5, spacing > 1 token), B3 obj/pres >= .5"""
        G = self.G; was = G.training; G.eval(); self.state['lora'] = 'g'
        b, _, meta = G.encode(r, '', with_target=False)
        gen = G.lm.generate(**b, max_new_tokens=400, do_sample=False, stop_strings=['</evidence>'], tokenizer=self.tok)
        G.lm.model.rope_deltas = None
        text = self.tok.decode(gen[0, b['input_ids'].shape[1]:], skip_special_tokens=True); pev, fmt = safe_parse_events(text)
        tg, Hg, Wg = [int(x) for x in b['video_grid_thw'][0]]; grid = [tg, Hg // 2, Wg // 2]; ts = token_ts(meta, r, tg); events = []; rel = {}
        if pev:
            p = G.forward_seq(r, pev, ce=False); reps = G.event_reps(p)
            for i, e in enumerate(pev):
                idx = reps[i][0]; ins = []
                if idx:
                    s = G.s1(G.s1_feats(p['V'], p['hq'], idx, p['ts'], e)).sigmoid()
                    order = sorted(range(len(idx)), key=lambda j: -float(s[j])); kept = []
                    for j in order:
                        if len(kept) >= 5 or float(s[j]) < .5:
                            break
                        if all(abs(j - q) > 1 for q in kept):
                            kept.append(j)
                    for j in sorted(kept):
                        k = idx[j]; maps, obj, pres = G.b3_at(p['V'][k], p['hq'], reps[i][1]); tps = []
                        for sl in range(len(obj)):
                            if float(obj[sl].sigmoid()) < .5:
                                continue
                            tp = {x: [float(v) for v in (maps[x][1][sl].clamp(0, 1) * 1000).tolist()] for x in ('hand', 'target')}
                            if float(pres[sl].sigmoid()) >= .5:
                                tp['tool'] = [float(v) for v in (maps['tool'][1][sl].clamp(0, 1) * 1000).tolist()]
                            tp.update(obj=float(obj[sl].sigmoid()), pres=float(pres[sl].sigmoid())); tps.append(tp)
                        ins.append(dict(token=k, time=p['ts'][k], score=float(s[j]), tuples=tps))
                events.append(dict(e, tokens=idx, instants=ins))
            for (i, j), lg in G.rel_logits(p, reps):
                rel['%d,%d' % (i, j)] = [float(v) for v in lg.float().softmax(-1).tolist()]
        if was:
            G.train()
        return dict(source='predicted', grid=grid, ts=ts, text=text, format=fmt, events=events, rel=rel)

    # ------------------------------------------------------------------------------------ Pass A
    def prompt_a(self, question):
        c = [{'type': 'video'}, {'type': 'text', 'text': 'Question: ' + question}]
        return self.P.apply_chat_template([{'role': 'system', 'content': SYS_A}, {'role': 'user', 'content': c}], tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def batch_a(self, r, tail=''):
        frames, meta = load_video(r, ALIGN['context_fps'])
        b = self.P(text=[self.prompt_a(r['question']) + tail], videos=[frames], video_metadata=[VideoMetadata(**meta)], do_sample_frames=False, return_tensors='pt', size={'longest_edge': TP, 'shortest_edge': MP})
        b = {k: v.to(self.G.dev) for k, v in b.items()}
        t, Hg, Wg = [int(x) for x in b['video_grid_thw'][0]]
        return b, (t, Hg // 2, Wg // 2), meta

    @torch.no_grad()
    def visual(self, b, grid):
        x = self._orig_gvf(b['pixel_values_videos'].to(self.lm.dtype), b['video_grid_thw'], return_dict=True).pooler_output
        x = torch.cat(list(x), 0) if isinstance(x, (list, tuple)) else x
        t, h, w = grid
        return x.reshape(t, h, w, -1)

    def fuse(self, HV, g, flags):
        if g is None or not flags.get('use_visual', True):
            return None
        return self.F(HV, g, use_tuple=flags.get('use_tuple', True), use_rel=flags.get('use_rel', True), use_visual=True)

    def _patch(self, Hp):
        lmm = self.lm.model

        def gvf(pixel_values_videos, video_grid_thw=None, **kw):
            return types.SimpleNamespace(pooler_output=(Hp,))
        lmm.get_video_features = gvf

    def _unpatch(self):
        self.lm.model.__dict__.pop('get_video_features', None)

    def answer_loss(self, r, g, flags):
        """answer CE; the caller must call backward while state['lora'] == 'a' (non-reentrant checkpoints recompute at backward)"""
        self.state['lora'] = 'a'
        tail = r['gt_answer'] + '<|im_end|>'; aid = self.tok(tail, add_special_tokens=False).input_ids; n = len(aid)
        b, grid, _ = self.batch_a(r, tail); HV = self.visual(b, grid); dl = self.fuse(HV, g, flags)
        assert b['input_ids'][0, -n:].tolist() == aid, 'answer target is not the batch suffix'
        Hp = (HV.float() + dl if dl is not None else HV.float()).to(HV.dtype).reshape(-1, HV.shape[-1])
        self._patch(Hp); self.lm.model.rope_deltas = None
        try:
            out = self.lm(**b, use_cache=False, logits_to_keep=n + 1)
        finally:
            self._unpatch(); self.lm.model.rope_deltas = None
        return F.cross_entropy(out.logits[0, :n].float(), torch.tensor(aid, device=self.G.dev))

    @torch.no_grad()
    def answer(self, r, g, flags, max_new=256):
        self.state['lora'] = 'a'
        b, grid, _ = self.batch_a(r); HV = self.visual(b, grid); dl = self.fuse(HV, g, flags)
        Hp = (HV.float() + dl if dl is not None else HV.float()).to(HV.dtype).reshape(-1, HV.shape[-1])
        self._patch(Hp); self.lm.model.rope_deltas = None; res = []
        try:
            out = self.lm(**b, use_cache=True); past = out.past_key_values
            for _ in range(max_new):
                nxt = out.logits[:, -1].argmax(-1)
                if int(nxt) in self.eos:
                    break
                res.append(int(nxt)); out = self.lm(input_ids=nxt[:, None], past_key_values=past, use_cache=True); past = out.past_key_values
        finally:
            self._unpatch(); self.lm.model.rope_deltas = None
        return self.tok.decode(res, skip_special_tokens=True).strip(), len(res)

    # ------------------------------------------------------------------------------------ external API
    @torch.no_grad()
    def infer(self, video_path, question, flags=None):
        """Video + Question only. Pass G (LoRA_G) then Pass A (LoRA_A); no GT, no external graph."""
        fps, _ = video_info(video_path)
        r = dict(video_path=video_path, question=question, fps=fps)
        g = self.ground(r); ans, n = self.answer(r, g, flags or {})
        return dict(answer=ans, n_answer_tokens=n,
                    events=[dict(id=e['id'], start=e['start'], end=e['end'], description=e['description'],
                                 interactions=[dict(time=round(x['time'], 3), tuples=[{k: ([round(v, 1) for v in q[k]] if k in ROLES else round(q[k], 3)) for k in q} for q in x['tuples']]) for x in e['instants']]) for e in g['events']],
                    relations=[dict(src=g['events'][int(k.split(',')[0])]['id'], dst=g['events'][int(k.split(',')[1])]['id'], before=round(p[0], 3), causes=round(p[1], 3), enables=round(p[2], 3)) for k, p in g['rel'].items()])
