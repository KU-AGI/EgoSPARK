"""SPARK-G (g2b) TRAINING-ONLY labels (never imported by inference).
build:  python g2b_data.py build <pkl> <out json>   -> {src: 'units', cands: {qid: {video, dur, bt}}}  (merged-unit boundaries =
        unit starts after the first; pkl = list of {q, video, dur, units: [(start, end), ...]}). spark_g/data/freeze.py writes the
        same candidate file (cand_units.json) directly from the pipeline output.
Pointer targets: a feasible one-to-one assignment GT event -> candidate under the inference constraints (distinct candidates, pairwise
candidate tIoU < nms, at most k_max, every pair tIoU >= .3), maximising (number assigned, sum tIoU): exact search when small, otherwise
Hungarian on tIoU + greedy repair. Target order = GT temporal order (start, end). GT events lost to coverage (no candidate >= .3),
duplicate suppression (covered but not assignable under the constraints) and k_max are counted separately. No covered GT -> no pointer loss.
Soft label: at step t, allowed set A_t from the TEACHER history; S_t = {c in A_t: tIoU(c, g_t) >= .5}, weight tIoU^gamma (gamma 2)
normalised over S_t; S_t empty (assigned pair in [.3, .5)) -> one-hot on the assigned candidate, step weight low_w (.5). label=best ->
one-hot on the assigned candidate (same step weights). END target after the last target when fewer than k_max were assigned.
Teacher candidates: perturbed unit boundaries (g2_data.perturb) ranked by the model's pass-1 boundary probability at each boundary (no GT in
the ranking) and capped at N_max (g2_model.cands_from_bounds; run_max 2). Boundary target: Gaussian (sigma 1 patch = .5 s) around unit
boundaries, max over boundaries."""
import itertools, json, math, os, pickle, random, sys
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g2_model as M2, g2_data as D2
from g2_model import tiou
COV, GOOD = .3, .5


def build(pkl, out):
    R = {}
    for d in pickle.load(open(pkl, 'rb')):
        R[d['q']] = dict(video=d['video'], dur=float(d['dur']), bt=sorted(float(a) for a, b in d['units'][1:] if 0 < a < d['dur']))
    with open(out, 'x') as f: json.dump(dict(src='units', cands=R), f)
    print('built units', len(R), 'mean boundaries %.2f' % np.mean([len(x['bt']) for x in R.values()]))


def teacher(bt, T, rng, bprob, ts, cfg, pert=True):
    """perturbed unit boundaries -> {boundary: pass-1 boundary prob at the nearest patch} -> ranked, capped chronological candidates"""
    T = round(T, 1); b = D2.perturb(bt, T, rng) if pert else sorted({round(x, 1) for x in bt if 0 < round(x, 1) < T})
    tsa = np.asarray(ts); bp = {}
    for x in b:
        x = round(x, 1)
        if 0 < x < T: bp[x] = float(bprob[int(np.argmin(np.abs(tsa - x)))]) if bprob is not None else rng.random()
    return M2.cands_from_bounds(bp, T, cfg)


def _ok(C, sel, nms):
    return all(tiou(C[a], C[b]) < nms for a, b in itertools.combinations(sel, 2))


def assign(C, ev, k_max=4, nms=.5, exact_limit=200000):
    """-> (dict gt -> cand, info{lost_cov, lost_dup, lost_kmax, exact}) maximising (n assigned, sum tIoU) under the inference constraints"""
    if not C or not ev: return {}, dict(lost_cov=len(ev), lost_dup=0, lost_kmax=0, exact=True)
    M = np.array([[tiou(c, e) for e in ev] for c in C]); opts = [[i for i in np.argsort(-M[:, j]) if M[i, j] >= COV] for j in range(len(ev))]
    cov = [j for j in range(len(ev)) if opts[j]]; lost_cov = len(ev) - len(cov)
    space = 1
    for j in cov: space *= len(opts[j]) + 1
    best = [(-1, -1.), {}]
    if space <= exact_limit:
        def rec(k, cur, used):
            if k == len(cov):
                sc = (len(cur), sum(M[i, j] for j, i in cur.items()))
                if sc > best[0]: best[0], best[1] = sc, dict(cur)
                return
            if len(cur) + (len(cov) - k) < best[0][0] and best[0][0] >= 0: return   # cannot reach the best count
            j = cov[k]
            if len(cur) < k_max:
                for i in opts[j]:
                    if i in used or any(tiou(C[i], C[u]) >= nms for u in used): continue
                    cur[j] = i; used.add(i); rec(k + 1, cur, used); used.discard(i); del cur[j]
            rec(k + 1, cur, used)
        rec(0, {}, set()); A = best[1]; exact = True
    else:
        W = np.where(M >= COV, 1. + M, 0.); ro, co = linear_sum_assignment(-W); A = {}
        for i, j in sorted(zip(ro, co), key=lambda x: -M[x[0], x[1]]):
            if M[i, j] < COV or len(A) >= k_max: continue
            if all(tiou(C[i], C[u]) < nms for u in A.values()): A[int(j)] = int(i)
        for j in cov:   # repair: unassigned covered GT -> best remaining feasible candidate
            if j in A or len(A) >= k_max: continue
            for i in opts[j]:
                if i not in A.values() and all(tiou(C[i], C[u]) < nms for u in A.values()): A[j] = int(i); break
        exact = False
    # lost to k_max vs duplicate suppression: re-solve without the k_max limit (count only)
    n_nok = len(A)
    if len(A) >= k_max and len(cov) > len(A):
        n_nok = len(assign(C, ev, k_max=10 ** 6, nms=nms, exact_limit=exact_limit)[0]) if k_max < 10 ** 6 else len(A)
    lost_kmax = max(0, n_nok - len(A)); lost_dup = len(cov) - len(A) - lost_kmax
    return {int(j): int(i) for j, i in A.items()}, dict(lost_cov=lost_cov, lost_dup=lost_dup, lost_kmax=lost_kmax, exact=exact)


def pointer_targets(C, ev, A, label='soft', gamma=2., low_w=.5, k_max=4, nms=.5):
    """-> list of steps [(hist, target dict {cand index or 'END': weight}, step weight)], teacher sequence (candidate indices)"""
    import g2b_model as GB
    order = sorted(A, key=lambda j: (ev[j][0], ev[j][1], j)); seq = [A[j] for j in order]; TM = GB.tiou_mat(C); steps = []
    for t_, j in enumerate(order):
        hist = seq[:t_]; m, _, _ = GB.allowed(C, hist, k_max, nms, TM); i = A[j]; assert m[i], 'assigned candidate masked by teacher history'
        g = ev[j]; S = [c for c in range(len(C)) if m[c] and tiou(C[c], g) >= GOOD]
        if tiou(C[i], g) < GOOD: steps.append((hist, {i: 1.}, low_w))
        elif label == 'best': steps.append((hist, {i: 1.}, 1.))
        else:
            w = np.array([tiou(C[c], g) ** gamma for c in S]); w = w / w.sum(); steps.append((hist, {c: float(x) for c, x in zip(S, w)}, 1.))
    if seq and len(seq) < k_max:
        m, _, stop = GB.allowed(C, seq, k_max, nms, TM)
        if not stop: steps.append((list(seq), {'END': 1.}, 1.))
    return steps, seq


def blocks_for(C, gt_events, A, phase1, aux_w=.3):
    """assigned GT event -> block on the CANDIDATE interval (timestamps teacher-forced); other GT events -> GT interval (weight 1 in
    phase 1, aux_w later). Block order = interval start (then end); ids E1..; 'gt' = GT index, 'kind', 'w'."""
    B = []
    for j, e in enumerate(gt_events):
        if j in A: s, t = C[A[j]]; B.append(dict(start=s, end=t, description=e['description'], gt=j, kind='cand', w=1.))
        else: B.append(dict(start=round(e['start'], 1), end=round(e['end'], 1), description=e['description'], gt=j, kind='gt_warm' if phase1 else 'gt_aux', w=1. if phase1 else aux_w))
    B.sort(key=lambda b: (b['start'], b['end'], b['gt']))
    for k, b in enumerate(B): b['id'] = 'E%d' % (k + 1)
    return B


def boundary_soft(bt, ts, sigma=.5):
    t = np.asarray(ts, dtype=np.float64); y = np.zeros(len(t))
    for b in bt: y = np.maximum(y, np.exp(-(t - b) ** 2 / (2 * sigma ** 2)))
    return y.astype(np.float32)


def quality_targets(C, ev):
    return [max([tiou(c, e) for e in ev] or [0.]) for c in C]


def bnd_match(pred, gt, tol):
    """one-to-one greedy matching of boundary times within tol -> (tp, n_pred, n_gt)"""
    used = set(); tp = 0
    for p in sorted(pred):
        best = None
        for k, g in enumerate(gt):
            if k in used or abs(p - g) > tol: continue
            if best is None or abs(p - g) < abs(p - gt[best]): best = k
        if best is not None: used.add(best); tp += 1
    return tp, len(pred), len(gt)


if __name__ == '__main__':
    if sys.argv[1] == 'build': build(sys.argv[2], sys.argv[3])


def step_ce(a, e, m, end_ok, tgt):
    """pointer CE at one step: a (N) candidate logits, e END logit, m (N) allowed mask, tgt {index or 'END': weight} (sums to 1, allowed only)"""
    import torch, torch.nn.functional as F
    dev = a.device; N = a.shape[0]; lg = torch.cat([a.float(), e.float().reshape(1)])
    mk = torch.cat([torch.as_tensor(m, device=dev), torch.tensor([bool(end_ok)], device=dev)])
    lp = F.log_softmax(lg.masked_fill(~mk, -float('inf')), -1); y = torch.zeros(N + 1, device=dev)
    for k, v in tgt.items(): y[N if k == 'END' else k] = v
    assert bool(mk[y > 0].all()), 'target on a masked entry'
    return -(y[y > 0] * lp[y > 0]).sum()


# ------------------------------------------------------------------------------------------------ set pointer target (--ptr_target set)
def event_label(C, g, i, m, label='soft', gamma=2., low_w=.5):
    """per-event soft label at one step (as pointer_targets): allowed candidates with tIoU >= GOOD to g weighted tIoU^gamma (normalised);
    assigned candidate i below GOOD -> one-hot on i with weight low_w; label best -> one-hot on i. -> ({cand: weight}, step weight)"""
    if tiou(C[i], g) < GOOD: return {i: 1.}, low_w
    if label == 'best': return {i: 1.}, 1.
    S = [c for c in range(len(C)) if m[c] and tiou(C[c], g) >= GOOD]; w = np.array([tiou(C[c], g) ** gamma for c in S]); w = w / w.sum()
    return {c: float(x) for c, x in zip(S, w)}, 1.


def pointer_targets_set(C, ev, A, choose, label='soft', gamma=2., low_w=.5, k_max=4, nms=.5):
    """order-free targets. At step t the target is the SET of assigned GT events not yet selected (one soft label per event, the same
    per-event label as the ordered target); choose(t, hist, [(gt index, label dict)]) -> position in that list of the event the teacher feeds
    next (training: the model's argmax event among the remaining targets); its ASSIGNED candidate is fed back (the assignment is pairwise
    feasible, so the remaining assigned candidates stay allowed). END is the target only when no assigned event remains (and < k_max).
    -> steps [(hist, [label dict per remaining event] | {'END': 1.}, step weight)], teacher sequence. Step weight = 1 unless every remaining
    event has the low (assigned tIoU < GOOD) label -> low_w. With one assigned event this equals pointer_targets."""
    import g2b_model as GB
    TM = GB.tiou_mat(C); rem = sorted(A, key=lambda j: (ev[j][0], ev[j][1], j)); seq = []; steps = []
    while rem:
        m, _, _ = GB.allowed(C, seq, k_max, nms, TM); labs = []
        for j in rem:
            assert m[A[j]], 'assigned candidate masked by teacher history'
            labs.append((j,) + event_label(C, ev[j], A[j], m, label, gamma, low_w))
        w = 1. if any(x[2] >= 1. for x in labs) else low_w
        steps.append((list(seq), [x[1] for x in labs], w)); k = choose(len(steps) - 1, list(seq), [(x[0], x[1]) for x in labs])
        j = rem.pop(k); seq.append(A[j])
    if seq and len(seq) < k_max:
        m, _, stop = GB.allowed(C, seq, k_max, nms, TM)
        if not stop: steps.append((list(seq), {'END': 1.}, 1.))
    return steps, seq


def set_step_ce(a, e, m, end_ok, tgts):
    """set pointer loss at one step: -log sum_k exp(sum_c q_k(c) log p_c) over the remaining events' soft labels q_k (= -log sum_k p_k with
    p_k the soft-label probability of event k; one event -> exactly step_ce). tgts: list of {cand: weight} or {'END': 1.}"""
    import torch, torch.nn.functional as F
    if isinstance(tgts, dict): return step_ce(a, e, m, end_ok, tgts)
    dev = a.device; N = a.shape[0]; lg = torch.cat([a.float(), e.float().reshape(1)])
    mk = torch.cat([torch.as_tensor(m, device=dev), torch.tensor([bool(end_ok)], device=dev)])
    lp = F.log_softmax(lg.masked_fill(~mk, -float('inf')), -1); per = []
    for tgt in tgts:
        idx = torch.tensor([N if k == 'END' else k for k in tgt], device=dev); w = torch.tensor(list(tgt.values()), device=dev, dtype=torch.float32)
        assert bool(mk[idx].all()), 'target on a masked entry'
        per.append((w * lp[idx]).sum())
    return -torch.logsumexp(torch.stack(per), 0)


def rel_class_weights(items, mode='pilot'):
    """f_R class weights [before, causes, enables]: pilot = [1, 3, 1]; freq = 1 / sqrt(freq_c) over all GT event pairs (a < b in id order)
    of the training items, normalised so that before = 1 -> (weights, counts)"""
    n = [0, 0, 0]
    for it in items:
        for y in it['rel'].values():
            if y >= 0: n[y] += 1
    if mode == 'pilot': return [1., 3., 1.], n
    f = [x / max(sum(n), 1) for x in n]; w = [1. / math.sqrt(max(x, 1e-9)) for x in f]; return [round(x / w[0], 4) for x in w], n
