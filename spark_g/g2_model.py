"""SPARK-G v2 grounder (predecessor of the g2b pointer grounder; g2b_model reuses its LM pass, proposals and event representations):
question-blind proposal (boundary) head on the
video-token states -> candidate runs of 1-3 segments (N_max 24, rank = mean endpoint boundary probability) -> question-conditioned candidate
encoder (2 layers, d 512, cross-attention to ALL question-token states, self-attention among candidates) -> unary relevance p_i and pair
dependency r_ij (chronological pairs) -> exact selection F(I) -> event blocks with forced candidate timestamps (description generated) ->
f_S (g1 ActionSetHead, unchanged) and f_R (stage_g rel head, unchanged) on the selected intervals.
Also a position/duration-only unary baseline head (time features only, no backbone input).
This module never reads GT or candidate-GT files (inputs: video states, question states, candidate intervals). Training-only label code is in g2_data.py.
Fresh run: G1(None, cfg) = fresh LoRA + fresh heads on base Qwen3.5-2B; PropSel created after it (g1 head init unchanged)."""
import itertools, math, os, sys
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g1_model as GM, stage_g as SG
ROLES = SG.ROLES
PDEF = dict(d=512, n_layers=2, n_heads=8, n_max=48, run_max=3, k_max=4, thr_b=.5, tau_E=.5, tau_R=.5, lam=1., nms=.5)
NTF, NGEO = 13, 10


def mlp(a, b, c):
    return nn.Sequential(nn.LayerNorm(a), nn.Linear(a, b), nn.GELU(), nn.Linear(b, c))


def tiou(a, b):
    i = max(0., min(a[1], b[1]) - max(a[0], b[0])); u = max(a[1], b[1]) - min(a[0], b[0]); return i / u if u > 0 else 0.


def time_feats(C, T):
    """C [(s, e)] -> (N, 13) start/end/duration/centre features normalised by the clip length T"""
    out = []
    for s, e in C:
        c = (s + e) / 2 / T; d = e - s
        out.append([s / T, e / T, d / T, d / 10., T / 60., c, 1 - e / T, math.log1p(d)] + [f(2 * math.pi * k * c) for k in (1, 2) for f in (math.sin, math.cos)] + [1.])
    return torch.tensor(out, dtype=torch.float32)


def pair_geo(C, T, ii, jj):
    """chronological pairs (i before j): gap masked to 0 when they overlap (+ overlap flag), durations, overlap length, tIoU, onset distance"""
    out = []
    for i, j in zip(ii, jj):
        a, b = C[i], C[j]; ov = max(0., min(a[1], b[1]) - max(a[0], b[0])); gap = b[0] - a[1]; o = float(ov > 0)
        out.append([0. if o else gap / T, 0. if o else math.log1p(max(gap, 0.)), o, ov / T, (a[1] - a[0]) / T, (b[1] - b[0]) / T, tiou(a, b), (b[0] - a[0]) / T, math.log1p(a[1] - a[0]), math.log1p(b[1] - b[0])])
    return torch.tensor(out, dtype=torch.float32).reshape(len(out), NGEO)


def patch_index(C, ts):
    """candidate -> temporal patches whose time lies in [s, e] (nearest patch if none); same rule as stage_g.event_reps"""
    out = []
    for s, e in C:
        idx = [k for k, t in enumerate(ts) if s - 1e-6 <= t <= e + 1e-6]
        out.append(idx or [int(np.argmin([abs(t - (s + e) / 2) for t in ts]))])
    return out


def pool_matrix(C, ts, dev):
    """(3N, t) averaging matrix: early / mid / late thirds of each candidate's patches (np.array_split; an empty third -> whole candidate)"""
    N, t = len(C), len(ts); M = torch.zeros(3 * N, t)
    for n, idx in enumerate(patch_index(C, ts)):
        parts = np.array_split(np.asarray(idx), 3)
        for k, pt in enumerate(parts):
            pt = pt if len(pt) else np.asarray(idx); M[3 * n + k, pt] = 1. / len(pt)
    return M.to(dev)


class Layer(nn.Module):
    """pre-LN: cross-attention (candidates -> question tokens), self-attention among candidates (bidirectional), FFN"""
    def __init__(s, d, nh):
        super().__init__(); s.n1 = nn.LayerNorm(d); s.ca = nn.MultiheadAttention(d, nh, batch_first=True); s.n2 = nn.LayerNorm(d); s.sa = nn.MultiheadAttention(d, nh, batch_first=True)
        s.n3 = nn.LayerNorm(d); s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(s, x, q):
        h = s.n1(x); x = x + s.ca(h[None], q[None], q[None], need_weights=False)[0][0]
        h = s.n2(x); x = x + s.sa(h[None], h[None], h[None], need_weights=False)[0][0]
        return x + s.ff(s.n3(x))


class PropSel(nn.Module):
    def __init__(s, D, cfg=None):
        super().__init__(); c = s.cfg = dict(PDEF, **(cfg or {})); d = c['d']
        s.b_in = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 256)); s.b_c1 = nn.Conv1d(256, 256, 5, padding=2); s.b_c2 = nn.Conv1d(256, 256, 5, padding=2); s.b_out = nn.Linear(256, 1)   # proposal head (question-blind)
        s.vp = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d)); s.qp = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))
        s.cin = nn.Linear(3 * d, d); s.tenc = mlp(NTF, d, d); s.layers = nn.ModuleList([Layer(d, c['n_heads']) for _ in range(c['n_layers'])]); s.nz = nn.LayerNorm(d)
        s.unary = mlp(d, d, 1)
        s.pair = mlp(9 * d + NGEO, d, 1)        # [early/mid/late of i (3d), of j (3d), z_i, z_j, z_i * z_j, geometry]
        s.pos = mlp(NTF, 64, 1)                 # position / duration-only unary baseline (time features only)

    def boundary(s, Vp):
        """Vp (t, D) per-patch spatial mean of the video-token states -> boundary logits (t)"""
        h = s.b_in(Vp.float()).T[None]; h = h + F.gelu(s.b_c1(h)); h = h + F.gelu(s.b_c2(h)); return s.b_out(h[0].T).squeeze(-1)

    def forward(s, Vp, Q, ts, C, T):
        """Vp (t, D), Q (n_q, D) question-token states, ts patch times, C chronological candidates [(s, e)], clip length T ->
        dict(p (N) unary logits, pos (N) baseline logits, pairs [(i, j)] chronological, r (n_pairs) pair logits)"""
        dev = Vp.device; N = len(C); d = s.cfg['d']
        v = s.vp(Vp.float()); E = (pool_matrix(C, ts, dev) @ v).reshape(N, 3 * d)
        tf = time_feats(C, T).to(dev); x = s.cin(E) + s.tenc(tf); q = s.qp(Q.float())
        for L in s.layers: x = L(x, q)
        z = s.nz(x); out = dict(p=s.unary(z).squeeze(-1), pos=s.pos(tf).squeeze(-1))
        pr = [(i, j) for i in range(N) for j in range(i + 1, N)]; out['pairs'] = pr
        if pr:
            ii, jj = [a for a, _ in pr], [b for _, b in pr]
            g = pair_geo(C, T, ii, jj).to(dev)
            out['r'] = s.pair(torch.cat([E[ii], E[jj], z[ii], z[jj], z[ii] * z[jj], g], -1)).squeeze(-1)
        else: out['r'] = torch.zeros(0, device=dev)
        return out


# ------------------------------------------------------------------------------------------------ proposals (inference and phase-2/3 training)
def segs_from_bounds(bt, T):
    b = [0.] + sorted(x for x in bt if 0 < x < T) + [T]; return [(b[i], b[i + 1]) for i in range(len(b) - 1) if b[i + 1] > b[i]]


def runs(segs, kmax=3):
    """every run of 1..kmax adjacent segments -> [(s, e, first seg, last seg)]"""
    return [(segs[a][0], segs[a + k - 1][1], a, a + k - 1) for a in range(len(segs)) for k in range(1, kmax + 1) if a + k - 1 < len(segs)]


def peaks(pr, thr):
    return [i for i in range(len(pr)) if pr[i] >= thr and (i == 0 or pr[i] >= pr[i - 1]) and (i == len(pr) - 1 or pr[i] > pr[i + 1])]


def propose(prob, ts, T, cfg):
    """prob (t) boundary probabilities -> chronological candidates [(s, e)] + info. Boundaries = peaks >= thr_b at their patch times;
    runs of 1..run_max segments; rank score = mean(start-boundary prob, end-boundary prob), clip start / end count .5;
    ties -> shorter, then earlier; cap n_max. Times rounded to .1 s (the event-block timestamp format)."""
    pk = peaks(prob, cfg['thr_b']); bp = {}
    for k in pk:
        t = round(float(ts[k]), 1)
        if 0 < t < T: bp[t] = max(bp.get(t, 0.), float(prob[k]))
    return cands_from_bounds(bp, T, cfg)


def cands_from_bounds(bp, T, cfg):
    """bp {boundary time (.1 s): probability} -> ranked (as propose), capped chronological candidates (shared by propose and the teacher diagnostic)"""
    T = round(T, 1); sg = segs_from_bounds(list(bp), T); R = runs(sg, cfg['run_max'])
    sc = lambda x: (.5 if x <= 0 or x >= T else bp.get(x, .5))
    R = sorted(R, key=lambda r: (-(sc(r[0]) + sc(r[1])) / 2, r[1] - r[0], r[0]))
    keep = R[:cfg['n_max']]; C = sorted({(round(r[0], 1), round(r[1], 1)) for r in keep})
    return C, dict(n_bounds=len(bp), n_segs=len(sg), n_runs=len(R), capped=len(R) - len(keep))


# ------------------------------------------------------------------------------------------------ selection F(I)
def F_value(I, p, rho, tau_E, tau_R, lam):
    """F(I) = sum_i (p_i - tau_E) + lam sum_i max_{j in I, j != i} max(0, rho(i, j) - tau_R); max over an empty set = 0"""
    f = sum(p[i] - tau_E for i in I)
    for i in I:
        f += lam * max([max(0., rho[min(i, j)][max(i, j)] - tau_R) for j in I if j != i] or [0.])
    return f


_COMB = {}


def combos(N, k):
    if (N, k) not in _COMB: _COMB[N, k] = np.array(list(itertools.combinations(range(N), k)), dtype=np.int32).reshape(-1, k)
    return _COMB[N, k]


def select(C, p, rho, k_max=4, tau_E=.5, tau_R=.5, lam=1., nms=.5):
    """exact argmax_I F(I), 1 <= |I| <= k_max, pairwise tIoU < nms, vectorised over all subsets (C(48, 4) = 194,580 at N_max 48).
    rho (N, N): pair probability for i < j (upper triangle; lower ignored). Ties: larger F (1e-9), then fewer events, then lexicographically
    earlier. -> (sorted list of indices, F, info)"""
    N = len(C); p = np.asarray(p, dtype=np.float64); ok = np.ones((N, N), dtype=bool)
    for i in range(N):
        for j in range(i + 1, N): ok[i, j] = ok[j, i] = tiou(C[i], C[j]) < nms
    R = np.triu(np.asarray(rho, dtype=np.float64), 1); R = R + R.T; Bm = np.maximum(0., R - tau_R); np.fill_diagonal(Bm, 0.)
    A = p - tau_E; best = (None, -np.inf); nset = 0
    for k in range(1, min(k_max, N) + 1):
        I = combos(N, k); m = np.ones(len(I), dtype=bool)
        for x in range(k):
            for y in range(x + 1, k): m &= ok[I[:, x], I[:, y]]
        I = I[m]; nset += len(I)
        if not len(I): continue
        f = A[I].sum(1)
        if k > 1:
            bon = np.zeros(len(I))
            for x in range(k): bon += np.max(np.stack([Bm[I[:, x], I[:, y]] for y in range(k) if y != x], 1), 1)
            f = f + lam * bon
        j = int(np.argmax(f))
        if f[j] > best[1] + 1e-9: best = (I[j].tolist(), float(f[j]))
    Ib = best[0] or []
    return Ib, best[1], dict(n_sets=nset, forced_nonempty=bool(best[1] < 0), all_below=bool(all(x < tau_E for x in p)), forced_singleton=bool(len(Ib) == 1 and all(x < tau_E for x in p)))


def select_brute(C, p, rho, k_max=4, tau_E=.5, tau_R=.5, lam=1., nms=.5):
    """reference: all subsets by itertools, explicit constraint check (unit test only)"""
    best = (None, -1e18)
    for k in range(1, k_max + 1):
        for I in itertools.combinations(range(len(C)), k):
            if any(tiou(C[a], C[b]) >= nms for a, b in itertools.combinations(I, 2)): continue
            f = F_value(I, p, rho, tau_E, tau_R, lam)
            if best[0] is None or f > best[1] + 1e-9: best = (list(I), f)
    return best


# ------------------------------------------------------------------------------------------------ LM pass
def ev_text(blocks):
    return '<evidence>\n' + ''.join('  <event id="{}">\n    <start>{}</start>\n    <end>{}</end>\n    <description>{}</description>\n  </event>\n'.format(
        b['id'], b['start'], b['end'], b['description']) for b in blocks) + '</evidence>'


def lm_pass(G, r, blocks, ce=True, w_blk=None):
    """stage_g.forward_seq with (i) all question-token states returned, (ii) CE only on the description tokens (+ '</description>') of each
    block, weighted per block (w_blk; auxiliary GT-interval blocks .3): timestamps / tags are forced at inference, not learned.
    blocks = [] -> prompt only (video + question), no target. Video / question states do not depend on the blocks (causal LM)."""
    if not blocks:
        b, n_t, meta = G.encode(r, '', with_target=False); tgt = ''
    else:
        tgt = ev_text(blocks); b, n_t, meta = G.encode(r, tgt, with_target=True)
    ids = b['input_ids'][0]; L = len(ids)
    out = G.lm(**b, output_hidden_states=True, use_cache=False, logits_to_keep=(n_t + 1) if (ce and blocks) else 1)
    H = out.hidden_states[-1][0]; G.lm.model.rope_deltas = None
    t, Hg, Wg = [int(x) for x in b['video_grid_thw'][0]]; h, w = Hg // 2, Wg // 2
    vpos = (ids == G.vid).nonzero().flatten(); V = H[vpos].reshape(t, h, w, -1); base = L - n_t
    qpos = torch.arange(int(vpos[-1]) + 1, base - 5, device=ids.device); Q = H[qpos]
    fi = meta['frames_indices']; ts = [((fi[2 * k] + fi[min(2 * k + 1, len(fi) - 1)]) / 2) / r.get('fps', 4.0) for k in range(t)]
    res = dict(V=V, Q=Q, hq=Q.mean(0), ts=ts, t=t, h=h, w=w, T=float(meta.get('duration') or (ts[-1] + .25)), ce=None, ev_states=[], n_desc_tok=0)
    if blocks:
        enc = G.P.tokenizer(tgt, add_special_tokens=False, return_offsets_mapping=True); om = enc['offset_mapping']; wt = torch.zeros(n_t, device=G.dev); pos = 0
        for k, bl in enumerate(blocks):
            c0 = tgt.index('<description>' + bl['description'], pos) + len('<description>'); c1 = c0 + len(bl['description']); c2 = c1 + len('</description>'); pos = c2
            toks = [i for i, (a_, z_) in enumerate(om) if a_ < c1 and z_ > c0]
            res['ev_states'].append(H[base + torch.tensor(toks, device=ids.device)].mean(0))
            for i, (a_, z_) in enumerate(om):
                if a_ < c2 and z_ > c0 and i < n_t: wt[i] = (w_blk[k] if w_blk else 1.)
        if ce:
            lg = out.logits[0, :n_t].float(); l = F.cross_entropy(lg, ids[L - n_t:], reduction='none')
            res['ce'] = (l * wt).sum() / (wt > 0).sum().clamp_min(1); res['n_desc_tok'] = int((wt > 0).sum())
    return res


def event_reps_on(G, p, blocks):
    """stage_g.event_reps on the block intervals (f_S / f_R pool over the candidate intervals)"""
    return G.event_reps(dict(p, events=blocks))


class G2(nn.Module):
    """G1 (fresh LoRA, f_S ActionSetHead, aux, f_R) + PropSel"""
    def __init__(self, cfg=None, pcfg=None, dev='cuda'):
        super().__init__()
        self.g1 = GM.G1(None, cfg, dev=dev); self.G, self.H = self.g1.G, self.g1.H; self.dev = dev
        torch.manual_seed(8765); self.PS = PropSel(self.G.D, pcfg).to(dev)

    def load_ckpt(self, path):
        S = torch.load(path, map_location='cpu'); self.H.load_state_dict(S['head']); self.PS.load_state_dict(S['ps']); named = dict(self.G.named_parameters())
        with torch.no_grad():
            for n, v in S['grounder'].items(): named[n].data.copy_(v.to(named[n].device, named[n].dtype))
        return S
