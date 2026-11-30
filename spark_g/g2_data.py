"""SPARK-G v2 TRAINING-ONLY data / labels (never imported by g2_infer.py). Candidate-GT segmentations are training candidates and targets only.
build:  python g2_data.py build <qids json> <gt dir> <src gebd|units> <out json>   -> {qid: {video, dur, bt: [boundary s]}}
  gebd  = <train_gt_root>/gebd/{video}_long.json heads.head_x4.boundary_time
  units = merged caption units <train_gt_root>/caption_merge/units/{video}_units.json, boundaries = unit starts after the first
  (train_gt_root: key of configs/paths.yaml, the training split's pipeline output root)
Labels:
  identity of candidate i = argmax_j tIoU(c_i, e_j) (ties: earlier GT start, then shorter GT event); relevant y_i = max tIoU >= .5
  blocks: 1:1 Hungarian candidates <-> GT events at tIoU >= .5; matched GT event -> block with the CANDIDATE interval; unmatched -> GT interval
          (phase 1: weight 1; later: auxiliary weight .3, logged)
  pairs: chronological (i < j); positive = relevant, distinct identities that are the two endpoints of a GT causes/enables pair; same
         identity -> excluded (counted); hard negative = both relevant, distinct, no dependency (w 1); easy = rest, subsampled to
         max(8, 4 (pos + hard)) with weight 1 / sampling rate
  boundary: positive = patch containing a candidate-GT boundary ([ts - .25, ts + .25)), +-1 neighbours masked, others negative"""
import json, math, os, random, sys
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))  # repo root
from egospark_paths import path  # noqa: E402
from g2_model import tiou, segs_from_bounds, runs
PERT = dict(jitter_p=.5, jitter_sd=.5, merge_p=.1, split_p=.1, split_min=2., add_lam=1., drop_p=.1, min_gap=.3)


def load_bounds(video, src):
    PIPE = path('train_gt_root')
    if src == 'gebd':
        g = json.load(open(f'{PIPE}/gebd/{video}_long.json')); return float(g['duration']), [float(x) for x in g['heads']['head_x4']['boundary_time']]
    if src == 'units':
        U = json.load(open(f'{PIPE}/caption_merge/units/{video}_units.json'))['units']; g = json.load(open(f'{PIPE}/gebd/{video}_long.json'))
        return float(g['duration']), [float(u['start_sec']) for u in U[1:]]
    raise KeyError(src)


def build(qids, gt_dir, src, out):
    R = {}
    for q in json.load(open(qids)):
        v = json.load(open(os.path.join(gt_dir, q + '.json')))['video']; dur, bt = load_bounds(v, src); R[q] = dict(video=v, dur=dur, bt=sorted(x for x in bt if 0 < x < dur))
    with open(out, 'x') as f: json.dump(dict(src=src, cands=R), f)
    print('built', src, len(R), 'mean boundaries %.2f' % np.mean([len(x['bt']) for x in R.values()]))


def perturb(bt, T, rng, P=PERT):
    """teacher boundaries -> jitter / merge (drop a boundary) / split (insert inside a long segment) / spurious adds"""
    b = []
    for x in bt:
        if rng.random() < P['merge_p']: continue
        if rng.random() < P['jitter_p']: x = x + rng.gauss(0, P['jitter_sd'])
        if 0 < x < T: b.append(x)
    for s, e in segs_from_bounds(b, T):
        if e - s >= P['split_min'] and rng.random() < P['split_p']: b.append(rng.uniform(s + .25, e - .25))
    n_add = np.random.default_rng(rng.randrange(1 << 30)).poisson(P['add_lam'])
    b += [rng.uniform(0, T) for _ in range(n_add)]
    b = sorted(round(x, 1) for x in b if 0 < x < T); o = []
    for x in b:
        if not o or x - o[-1] >= P['min_gap']: o.append(x)
    return o


def teacher_cands(bt, T, rng, n_max=48, run_max=3, pert=True, P=PERT):
    """teacher candidates (rounded to .1 s): perturbed boundaries -> runs -> random drop -> random cap at n_max (no model score exists
    before the forward; a GT-aware cap would leak) -> chronological"""
    T = round(T, 1); b = perturb(bt, T, rng, P) if pert else sorted({round(x, 1) for x in bt if 0 < round(x, 1) < T})
    R = [(round(s, 1), round(e, 1)) for s, e, _, _ in runs(segs_from_bounds(b, T), run_max)]
    if pert: R = [c for c in R if rng.random() >= P['drop_p']] or R[:1]
    n_all = len(set(R)); R = list(set(R)); rng.shuffle(R); R = sorted(R[:n_max])
    return R, dict(n_bounds=len(b), capped=n_all - len(R))


def identities(C, ev):
    """-> identity (GT index per candidate, -1 if no overlap), max tIoU per candidate"""
    ident, mx = [], []
    for c in C:
        best = (-1, 0.)
        for j in sorted(range(len(ev)), key=lambda j: (ev[j][0], ev[j][1] - ev[j][0])):   # tie: earlier start, then shorter GT
            v = tiou(c, ev[j])
            if v > best[1] + 1e-12: best = (j, v)
        ident.append(best[0]); mx.append(best[1])
    return ident, mx


def hungarian(C, ev, thr=.5):
    """1:1 candidates <-> GT events maximising the number of pairs >= thr (tie-break tIoU) -> {gt j: cand i}"""
    if not C or not ev: return {}
    M = np.array([[tiou(c, e) for e in ev] for c in C]); W = (M >= thr) * (1. + M); ro, co = linear_sum_assignment(-W)
    return {int(j): int(i) for i, j in zip(ro, co) if M[i, j] >= thr}


def deps(rel, ids):
    """rel {(id_a, id_b): 0/1/2} -> set of frozenset({index a, index b}) with causes / enables"""
    ix = {e: k for k, e in enumerate(ids)}; return {frozenset((ix[a], ix[b])) for (a, b), y in rel.items() if y > 0 and a in ix and b in ix}


def labels(C, ev, rel, ids, rng, thr=.5):
    ident, mx = identities(C, ev); y = [int(m >= thr) for m in mx]; D = deps(rel, ids); pos, hard, easy = [], [], []; same = 0
    for i in range(len(C)):
        for j in range(i + 1, len(C)):
            if y[i] and y[j]:
                if ident[i] == ident[j]: same += 1; continue
                (pos if frozenset((ident[i], ident[j])) in D else hard).append((i, j))
            else: easy.append((i, j))
    n_keep = min(len(easy), max(8, 4 * (len(pos) + len(hard)))); w_e = len(easy) / max(n_keep, 1); ek = rng.sample(easy, n_keep)
    P = [(i, j, 1., 1.) for i, j in pos] + [(i, j, 0., 1.) for i, j in hard] + [(i, j, 0., w_e) for i, j in ek]
    return dict(ident=ident, maxiou=mx, y=y, pairs=P, n_pos=len(pos), n_hard=len(hard), n_easy=len(easy), n_same=same, has_dep=bool(D))


def blocks_for(C, gt_events, phase1, aux_w=.3, thr=.5):
    """GT event j matched (Hungarian >= .5) -> block on the candidate interval, else GT interval (phase 1 weight 1, later aux_w).
    Block order = interval start (then end); ids renumbered E1..; each block keeps 'gt' (GT index) and 'kind'."""
    ev = [(e['start'], e['end']) for e in gt_events]; a = hungarian(C, ev, thr); B = []
    for j, e in enumerate(gt_events):
        if j in a: s, t = C[a[j]]; B.append(dict(start=s, end=t, description=e['description'], gt=j, kind='cand', w=1.))
        else: B.append(dict(start=round(e['start'], 1), end=round(e['end'], 1), description=e['description'], gt=j, kind='gt_warm' if phase1 else 'gt_aux', w=1. if phase1 else aux_w))
    B.sort(key=lambda b: (b['start'], b['end'], b['gt']))
    for k, b in enumerate(B): b['id'] = 'E%d' % (k + 1)
    return B


def boundary_targets(bt, ts):
    """-> y (t) 1 positive / 0 negative, m (t) mask (0 at the +-1 neighbours of positives that are not positives)"""
    t = len(ts); y = np.zeros(t, dtype=np.float32)
    for k, x in enumerate(ts):
        if any(x - .25 <= b < x + .25 for b in bt): y[k] = 1
    m = np.ones(t, dtype=np.float32)
    for k in np.nonzero(y)[0]:
        for n in (k - 1, k + 1):
            if 0 <= n < t and not y[n]: m[n] = 0
    return y, m


def restrict_actions(e, idx):
    """GT event e with its interactions restricted to the tokens inside the block's pooling interval (idx); interactions entirely
    outside are masked. -> event dict or None (had interactions, none inside)"""
    S = set(idx); acts = []
    for x in e['actions']:
        tk = [k for k in x['tokens'] if k in S]; bx = {k: v for k, v in x['boxes'].items() if int(k) in S}
        if tk or bx: acts.append(dict(x, tokens=tk, boxes=bx))
    if e['actions'] and not acts: return None
    return dict(e, actions=acts)


if __name__ == '__main__':
    if sys.argv[1] == 'build': build(*sys.argv[2:6])
