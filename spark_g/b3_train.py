"""B3 set-prediction heads on cached hidden states of a frozen fine-tuned backbone (feature cache from a separate extraction step,
not part of this release). In SPARK-G only SetHead (arm 'b', K = 2) is used (stage_g.GModel.b3). One script, three arms:
  a      B3-A role-wise multi-query: q_{r,k} = q_r(h_Q) + s_{r,k}, K_r slots per role (default hand 2 / tool 1 / target 2 =
         t*-only coverage .996 / .989 / .998), per-role objectness MLP, per-role Hungarian matching.
  b      B3-B interaction slots: q_{r,k} = q_r(h_Q) + s_k shared over roles, K slots (default 4 = tuple coverage .998);
         interaction objectness + tool presence MLPs on [u_hand; u_target; u_tool] of the slot; tuple-level Hungarian.
  cont   continued-training control: arm a with K = (1, 1, 1) (same code / supervision / steps; isolates multi-query from the
         new instance-level supervision and the extra optimisation).
Shared with B2 (init = B2 best: head sv / sq_roles / role_e / role_b + readout): heatmap z = v'.q/sqrt(d) + b_r, readout input
u = [softmax_p(z)-pooled v'; soft-argmax centre; q]; the B2 per-role readout MLP is shared by all slots of a role. New: slot
embeddings (N(0, .02)), objectness / presence MLPs (LN -> 128 -> 1). Backbone / LLM / merger: only cached hidden states.
GT (t*-only): at a cached patch k, the GT interactions whose representative patch is k; tuple = {role: (track id,
box)}; role instances = distinct track ids of the role among those interactions (instance box = the interaction's box at k).
Losses (mean over matched units; empty -> 0, no NaN):
  patch : per matched slot, area-balanced BCE of its logits z vs its instance's coverage mask (pos / neg halves weighted
          equally); other instances of the same role at k = ignore (no union mask for every query)
  box   : 5 L1 + 2 (1 - GIoU) on matched slots (tool box only for GT tool)
  obj   : BCE matched = 1 / unmatched = 0 (arm a: per role; arm b: per slot), pos_weight = sqrt(#unmatched / #matched) on fit
  pres  : arm b only, BCE tool presence of matched slots, pos_weight sqrt(n_neg / n_pos)
  matching cost: box cost (5 L1 + 2 (1 - GIoU)) [+ tool box if GT tool] - log p_obj [+ BCE(tool pres)] (arm b sums hand +
          target (+ tool)); scipy Hungarian.
Weights: lambda_box = 1; lambda_patch, lambda_obj (, lambda_pres) = round(|g_box| / |g_term|) on the trainable head + slot
parameters at init (first 64 fit patches), clipped to [1, 100], logged (B2's patch weight is not reused).
Training: AdamW lr 2e-4, wd 1e-4, batch 64 patches (grid buckets), <= 20 epochs, early stop (patience 4) on dev role-instance
F1@.3 macro (objectness >= .5; greedy dedupe IoU > .7). Split = B2's fit / dev (b1_qrec map, seed 0). Seeds via --seed.
Monitoring per epoch: slot utilisation (share of matched units per slot), duplicate rate (kept boxes of a role with IoU > .7),
assignment churn on a fixed dev subset, mean matched IoU, patch-logit saturation (share |z| > 10).
  python b3_train.py <out> --arm a|b|cont --cache <feature cache> --labels <ftaux> --qrec <json> --cfg <config yaml (aux section)> --aux <aux.pt> --b2 <best.pt>
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # spark_g/ (b1_train)
from b1_train import ROLES, Readout, giou  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))   # repo root (src/ package)
from src.models.fulltrace_aux import FullTraceAux, coverage, pos2d  # noqa: E402


def mlp(din):
    return nn.Sequential(nn.LayerNorm(din), nn.Linear(din, 128), nn.GELU(), nn.Linear(128, 1))


class SetHead(nn.Module):
    """slots + objectness on top of the B2 head / readout"""

    def __init__(self, head, ro, arm, K):
        super().__init__()
        self.head, self.ro, self.arm, self.K = head, ro, arm, K
        d = head.d
        if arm in ('a', 'cont'):
            self.slots = nn.ParameterList([nn.Parameter(torch.randn(K[r], d) * .02) for r in range(3)])
            self.obj = nn.ModuleList([mlp(2 * d + 2) for _ in range(3)])
        else:
            self.slots = nn.Parameter(torch.randn(K, d) * .02)
            self.obj = mlp(3 * (2 * d + 2))
            self.pres = mlp(3 * (2 * d + 2))

    def forward(self, V, hq, h, w):
        """-> dict role -> (z (K_r, P), boxes (K_r, 4) in [0, 1], u (K_r, 514)); obj logits; [pres logits]"""
        dev = V.device
        v = self.head.sv(V.reshape(h * w, -1)) + pos2d(h, w, self.head.d, dev)
        qr = self.head.role_queries(hq)
        yy, xx = torch.meshgrid((torch.arange(h, device=dev) + .5) / h, (torch.arange(w, device=dev) + .5) / w, indexing='ij')
        out = {}
        for ri in range(3):
            s = self.slots[ri] if self.arm in ('a', 'cont') else self.slots
            q = qr[ri][None] + s                                                   # (K, d)
            z = q @ v.T / math.sqrt(self.head.d) + self.head.role_b[ri]          # (K, P)
            al = z.softmax(-1)
            c = torch.stack([(al * xx.flatten()).sum(-1), (al * yy.flatten()).sum(-1)], -1)
            u = torch.cat([al @ v, c, q], -1)
            b = self.ro(u, torch.full((len(q),), ri, device=dev, dtype=torch.long))
            out[ROLES[ri]] = (z, b, u)
        if self.arm in ('a', 'cont'):
            obj = {r: self.obj[ri](out[r][2]).squeeze(-1) for ri, r in enumerate(ROLES)}
            return out, obj, None
        U = torch.cat([out[r][2] for r in ROLES], -1)
        return out, self.obj(U).squeeze(-1), self.pres(U).squeeze(-1)


def box_cost(pb, gb):
    """pb (K, 4), gb (G, 4) in [0, 1] -> (K, G) 5 L1 (mean) + 2 (1 - GIoU)"""
    K, G = len(pb), len(gb)
    a = pb[:, None].expand(K, G, 4).reshape(-1, 4)
    b = gb[None].expand(K, G, 4).reshape(-1, 4)
    g, _ = giou(a, b)
    return (5 * (a - b).abs().mean(-1) + 2 * (1 - g)).reshape(K, G)


def balanced_bce(z, m, ign):
    pos = m >= .5
    neg = (m < .5) & ~ign
    l = F.binary_cross_entropy_with_logits(z, pos.float(), reduction='none')
    lp = l[pos].mean() if pos.any() else z.sum() * 0
    ln = l[neg].mean() if neg.any() else z.sum() * 0
    return .5 * (lp + ln)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--arm', required=True, choices=['a', 'b', 'cont'])
    for k in ('cache', 'labels', 'qrec', 'cfg', 'aux', 'b2'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--Kr', default='2,1,2', help='arm a: slots for hand,tool,target')
    ap.add_argument('--K', type=int, default=4, help='arm b: interaction slots')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--patience', type=int, default=4)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--gt', default='tstar', choices=['tstar', 'active'], help='option: training GT at patch k = interactions '
                    'whose t* is k (default, original) or every ACTIVE interaction at k (k inside its qualifying-frame interval; box = '
                    'track box at the first qualifying frame of k, t* interactions keep their t* box); B3-A instances = unique tracks')
    ap.add_argument('--tracks_dir', default='', help='aux labels dir with the event tracks, for --gt active')
    ap.add_argument('--dev_gt', default='train', choices=['train', 'tstar'], help="option: dev selection metric against the training "
                    "GT (default) or the t*-only GT (common selection rule with the t*-trained models)")
    ap.add_argument('--save_all', action='store_true', help='option: also save every epoch checkpoint (ep<N>.pt)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dev = 'cuda'
    qrec = json.load(open(a.qrec))
    cfg = yaml.safe_load(open(a.cfg))['aux']
    head = FullTraceAux(cfg, 2048)
    head.load_state_dict(torch.load(a.aux, map_location='cpu'), strict=True)
    ck = torch.load(a.b2, map_location='cpu')
    head.load_state_dict(ck['head'], strict=True)
    head.on['temporal'] = False
    ro = Readout()
    ro.load_state_dict(ck['readout'])
    K = [1, 1, 1] if a.arm == 'cont' else [int(x) for x in a.Kr.split(',')] if a.arm == 'a' else a.K
    net = SetHead(head, ro, a.arm, K).to(dev)
    for n, p in net.named_parameters():
        p.requires_grad_(not n.startswith('head.') or n.split('.')[1] in ('sv', 'sq_roles', 'role_e', 'role_b'))
    params = [p for p in net.parameters() if p.requires_grad]
    log = dict(arm=a.arm, K=K, seed=a.seed, gt=a.gt, dev_gt=a.dev_gt, trainable_params=sum(p.numel() for p in params),
               new_params=sum(p.numel() for n, p in net.named_parameters() if not n.startswith(('head.', 'ro.'))),
               queries=sum(K) if isinstance(K, list) else 3 * K)
    # ---------------- data: patches + t*-only GT tuples / instances
    files = sorted(glob.glob(os.path.join(a.cache, 'smoke.pt' if a.smoke else 'train_*.pt')))
    P = []
    trk_cache = {}

    act_cache = {}

    def tracks(q):
        if q not in trk_cache:
            lab = json.load(open(os.path.join(a.labels, q + '.json')))
            trk_cache[q] = {(g['event'], g['iid'], r): v['track_id'] for g in lab['gt_interactions'] for r, v in g['roles'].items()}
            if a.gt == 'active':      # per interaction: {patch: {role: (track, box)}} over its qualifying frames (first frame per patch)
                tl = json.load(open(os.path.join(a.tracks_dir, q + '.json')))
                tb = {}
                for ev in tl['events']:
                    for t in ev['tracks']:
                        tb[(ev['id'], t['track_id'])] = t['boxes'] if isinstance(t['boxes'], dict) else eval(t['boxes'])
                f2k = {}
                for k_, tk in enumerate(lab['tokens']):
                    f2k[tk[0]] = k_
                    f2k[tk[1]] = k_
                A = {}
                for g in lab['gt_interactions']:
                    act = {}
                    for fr in sorted(g.get('segment_frames', [])):
                        k_ = f2k.get(fr)
                        if k_ is None or k_ in act:
                            continue
                        bx = {r: (v['track_id'], tb.get((g['event'], v['track_id']), {}).get(str(fr))) for r, v in g['roles'].items()}
                        if all(b is not None for _, b in bx.values()):
                            act[k_] = bx
                    if g['token'] not in act:
                        act[g['token']] = {}
                    act[g['token']] = {r: (v['track_id'], v['box']) for r, v in g['roles'].items()}   # t* patch: the t* box
                    A[(g['event'], g['iid'])] = act
                act_cache[q] = A
        return trk_cache[q]
    for f in files:
        c = torch.load(f, map_location='cpu', weights_only=False)
        tup = {}
        for t in c['targets']:
            tid = tracks(t['q'])[(t['event'], t['iid'], t['role'])]
            tup.setdefault((t['q'], t['k']), {}).setdefault((t['event'], t['iid']), {})[t['role']] = (tid, t['box'])
        def inst_of(T):
            inst = {r: {} for r in ROLES}
            for tt in T:
                for r, (tid, b) in tt.items():
                    inst[r].setdefault(tid, b)
            return {r: list(v.values()) for r, v in inst.items()}
        for x in c['feats']:
            Tt = list(tup.get((x['q'], x['k']), {}).values())
            if a.gt == 'active':
                tracks(x['q'])
                T = [v[x['k']] for v in act_cache[x['q']].values() if x['k'] in v]
            else:
                T = Tt
            P.append(dict(q=x['q'], k=x['k'], h=x['h'], w=x['w'], V=x['V'], hq=x['hq'], rec=qrec[x['q']], tuples=T,
                          inst=inst_of(T), inst_dev=inst_of(Tt) if a.dev_gt == 'tstar' else inst_of(T)))
        print('loaded', f, len(P), flush=True)
        del c
    recs = sorted({p['rec'] for p in P})
    rnd = random.Random(0)
    rnd.shuffle(recs)
    dev_recs = set(recs[:max(1, len(recs) // 10)]) if not a.smoke else set(recs[:1])
    for p in P:
        p['split'] = 'dev' if p['rec'] in dev_recs else 'fit'
    fit = [i for i, p in enumerate(P) if p['split'] == 'fit']
    dvl = [i for i, p in enumerate(P) if p['split'] == 'dev']
    n_unit = lambda ids: (sum(len(P[i]['inst'][r]) for i in ids for r in ROLES) if a.arm != 'b' else sum(len(P[i]['tuples']) for i in ids))
    n_slot = len(fit) * (sum(K) if isinstance(K, list) else K)
    obj_pw = math.sqrt(max(n_slot - n_unit(fit), 1) / max(n_unit(fit), 1))
    ntool = sum('tool' in t for i in fit for t in P[i]['tuples'])
    ntup = sum(len(P[i]['tuples']) for i in fit)
    pres_pw = math.sqrt(max(ntup - ntool, 1) / max(ntool, 1))
    log['data'] = dict(fit_patches=len(fit), dev_patches=len(dvl), fit_units=n_unit(fit), obj_pos_weight=round(obj_pw, 3),
                       pres_pos_weight=round(pres_pw, 3),
                       overflow_units_fit=sum(max(0, len(P[i]['inst'][r]) - K[ri]) for i in fit for ri, r in enumerate(ROLES)) if a.arm != 'b'
                       else sum(max(0, len(P[i]['tuples']) - K) for i in fit))
    print(json.dumps(log), flush=True)

    def losses(i, stats=None):
        p = P[i]
        V = p['V'].to(dev).float()
        out, obj, pres = net(V, p['hq'].to(dev).float(), p['h'], p['w'])
        L = dict(patch=[], box=[], obj=[], pres=[])
        cov = lambda bs: coverage([list(b) for b in bs], p['h'], p['w'], device=dev).flatten() if bs else torch.zeros(p['h'] * p['w'], device=dev)
        if a.arm in ('a', 'cont'):
            for ri, r in enumerate(ROLES):
                z, pb, _ = out[r]
                G = p['inst'][r]
                tgt = torch.zeros(len(pb), device=dev)
                if G:
                    gb = torch.tensor(G, dtype=torch.float, device=dev) / 1000
                    C = box_cost(pb, gb) - F.logsigmoid(obj[r])[:, None]
                    rows, cols = linear_sum_assignment(C.detach().cpu().numpy())
                    for s_, g_ in zip(rows, cols):
                        tgt[s_] = 1
                        g, _ = giou(pb[s_][None], gb[g_][None])
                        L['box'].append(5 * (pb[s_] - gb[g_]).abs().mean() + 2 * (1 - g[0]))
                        others = [G[j] for j in range(len(G)) if j != g_]
                        L['patch'].append(balanced_bce(z[s_], cov([G[g_]]), cov(others) >= .5))
                        if stats is not None:
                            stats['slot'][(ri, int(s_))] = stats['slot'].get((ri, int(s_)), 0) + 1
                L['obj'].append(F.binary_cross_entropy_with_logits(obj[r], tgt, pos_weight=torch.tensor(obj_pw, device=dev)))
        else:
            T = p['tuples']
            tgt = torch.zeros(K, device=dev)
            if T:
                C = torch.zeros(K, len(T), device=dev)
                for ri, r in enumerate(ROLES):
                    pb = out[r][1]
                    for j, tt in enumerate(T):
                        if r in tt:
                            C[:, j] += box_cost(pb, torch.tensor([tt[r][1]], dtype=torch.float, device=dev) / 1000)[:, 0]
                ytool = torch.tensor([float('tool' in tt) for tt in T], device=dev)
                C += F.binary_cross_entropy_with_logits(pres[:, None].expand(K, len(T)), ytool[None].expand(K, len(T)), reduction='none')
                C -= F.logsigmoid(obj)[:, None]
                rows, cols = linear_sum_assignment(C.detach().cpu().numpy())
                for s_, j in zip(rows, cols):
                    tgt[s_] = 1
                    tt = T[j]
                    for ri, r in enumerate(ROLES):
                        if r not in tt:
                            continue
                        z, pb, _ = out[r]
                        gb = torch.tensor(tt[r][1], dtype=torch.float, device=dev) / 1000
                        g, _ = giou(pb[s_][None], gb[None])
                        L['box'].append(5 * (pb[s_] - gb).abs().mean() + 2 * (1 - g[0]))
                        others = [x[r][1] for x in T if r in x and x[r][0] != tt[r][0]]
                        L['patch'].append(balanced_bce(z[s_], cov([tt[r][1]]), cov(others) >= .5))
                    L['pres'].append(F.binary_cross_entropy_with_logits(pres[s_], ytool[j], pos_weight=torch.tensor(pres_pw, device=dev)))
                    if stats is not None:
                        stats['slot'][(0, int(s_))] = stats['slot'].get((0, int(s_)), 0) + 1
            L['obj'].append(F.binary_cross_entropy_with_logits(obj, tgt, pos_weight=torch.tensor(obj_pw, device=dev)))
        zero = torch.zeros((), device=dev)
        return {k: (torch.stack(v).mean() if v else zero) for k, v in L.items()}, out, obj, pres

    def batch_loss(ids, lam):
        acc = {k: [] for k in ('patch', 'box', 'obj', 'pres')}
        for i in ids:
            l, *_ = losses(i)
            for k in acc:
                acc[k].append(l[k])
        m = {k: torch.stack(v).mean() for k, v in acc.items()}
        return sum(lam[k] * m[k] for k in m), m

    # ---------------- loss weights from init gradient norms (trainable head + slots)
    hp = [p for n, p in net.named_parameters() if p.requires_grad and (n.startswith('head.') or n.startswith('slots'))]
    _, m0 = batch_loss(fit[:64], dict(patch=1, box=1, obj=1, pres=1))
    nrm = lambda t: float(torch.sqrt(sum((g ** 2).sum() for g in torch.autograd.grad(t, hp, retain_graph=True, allow_unused=True) if g is not None))) if t.requires_grad else 0.
    gn = {k: nrm(v) for k, v in m0.items()}
    lam = dict(box=1.)
    for k in ('patch', 'obj', 'pres'):
        lam[k] = float(min(100, max(1, round(gn['box'] / gn[k])))) if gn[k] > 0 else (0. if k == 'pres' and a.arm != 'b' else 1.)
    log['init_grad_norm'] = {k: round(v, 5) for k, v in gn.items()}
    log['init_losses'] = {k: round(float(v), 4) for k, v in m0.items()}
    log['lambda'] = lam
    print('lambda', lam, 'grad', log['init_grad_norm'], flush=True)

    # ---------------- dev metric: role-instance F1@.3 macro (objectness >= .5, greedy dedupe IoU > .7)
    def kept(i, out, obj, pres):
        """-> {role: list of boxes (0-1)} kept at objectness .5 (arm b: slot objectness; tool also needs presence .5)"""
        res = {}
        for ri, r in enumerate(ROLES):
            pb = out[r][1]
            if a.arm in ('a', 'cont'):
                sc = obj[r].sigmoid()
            else:
                sc = obj.sigmoid() * (pres.sigmoid() if r == 'tool' else 1)
            order = sc.argsort(descending=True).tolist()
            ks = []
            for s_ in order:
                if sc[s_] < .5:
                    break
                if all(float(giou(pb[s_][None], pb[t][None])[1][0]) <= .7 for t in ks):
                    ks.append(s_)
            res[r] = [pb[s_] for s_ in ks]
        return res

    fixed_dev = dvl[:200]
    prev_assign = {}

    def evaluate(ids):
        net.eval()
        tp = {r: 0 for r in ROLES}
        npred = {r: 0 for r in ROLES}
        ngt = {r: 0 for r in ROLES}
        dup, nk, ious, churn, sat = 0, 0, [], 0, []
        stats = dict(slot={})
        with torch.no_grad():
            for i in ids:
                l, out, obj, pres = losses(i, stats)
                kp = kept(i, out, obj, pres)
                for r in ROLES:
                    G = P[i]['inst_dev'][r]
                    pr = kp[r]
                    npred[r] += len(pr)
                    ngt[r] += len(G)
                    if G and pr:
                        gb = torch.tensor(G, dtype=torch.float, device=dev) / 1000
                        I = torch.stack([giou(pb[None].expand(len(gb), 4), gb)[1] for pb in pr])
                        rows, cols = linear_sum_assignment(-(I * (I >= .3)).cpu().numpy())
                        hit = [float(I[x, y]) for x, y in zip(rows, cols) if I[x, y] >= .3]
                        tp[r] += len(hit)
                        ious += hit
                for r in ROLES:
                    z = out[r][0]
                    sat.append(float((z.abs() > 10).float().mean()))
                    pb = out[r][1]
                    for s1 in range(len(pb)):
                        for s2 in range(s1 + 1, len(pb)):
                            nk += 1
                            dup += float(giou(pb[s1][None], pb[s2][None])[1][0]) > .7
        f1 = {}
        for r in ROLES:
            Pp, Rr = tp[r] / max(npred[r], 1), tp[r] / max(ngt[r], 1)
            f1[r] = round(2 * Pp * Rr / max(Pp + Rr, 1e-9), 4)
        tot = sum(stats['slot'].values())
        return dict(role_instance_F1_30=f1, macro=round(sum(f1.values()) / 3, 4),
                    P={r: round(tp[r] / max(npred[r], 1), 4) for r in ROLES}, R={r: round(tp[r] / max(ngt[r], 1), 4) for r in ROLES},
                    mean_matched_IoU=round(sum(ious) / max(len(ious), 1), 4), slot_pair_dup_rate=round(dup / max(nk, 1), 4),
                    slot_utilisation={'{}:{}'.format(*k): round(v / max(tot, 1), 3) for k, v in sorted(stats['slot'].items())},
                    patch_logit_saturation=round(sum(sat) / max(len(sat), 1), 4))

    log['dev_at_init'] = evaluate(dvl)
    print('dev at init', log['dev_at_init'], flush=True)
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=1e-4)
    buckets = {}
    for i in fit:
        buckets.setdefault((P[i]['h'], P[i]['w']), []).append(i)
    best, best_ep, bad, curves, steps = -1, -1, 0, [], 0
    t1 = time.time()
    torch.cuda.reset_peak_memory_stats()
    for ep in range(a.epochs if not a.smoke else 3):
        net.train()
        batches = []
        for ids in buckets.values():
            ids = ids[:]
            random.shuffle(ids)
            batches += [ids[i:i + 64] for i in range(0, len(ids), 64)]
        random.shuffle(batches)
        tl = {k: [] for k in ('patch', 'box', 'obj', 'pres')}
        for b in batches:
            loss, m = batch_loss(b, lam)
            opt.zero_grad()
            loss.backward()
            opt.step()
            steps += 1
            for k in tl:
                tl[k].append(float(m[k]))
        rep = evaluate(dvl)
        curves.append(dict(ep=ep, steps=steps, fit={k: round(sum(v) / len(v), 4) for k, v in tl.items()}, dev=rep,
                           elapsed_s=round(time.time() - t1, 1)))
        print(json.dumps(curves[-1]), flush=True)
        if a.save_all:
            torch.save(dict(net={k: v for k, v in net.state_dict().items()}, steps=steps, arm=a.arm, K=K, ep=ep), os.path.join(a.out, 'ep{}.pt'.format(ep)))
        if rep['macro'] > best:
            best, best_ep, bad = rep['macro'], ep, 0
            torch.save(dict(net={k: v for k, v in net.state_dict().items()}, steps=steps, arm=a.arm, K=K), os.path.join(a.out, 'best.pt'))
        else:
            bad += 1
            if bad >= a.patience:
                break
    log.update(curves=curves, best_epoch=best_ep, best_dev_macro=best, train_s=round(time.time() - t1, 1), total_steps=steps,
               peak_gpu_mem_MB=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1))
    json.dump(log, open(os.path.join(a.out, 'log.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in log.items() if k != 'curves'}, indent=1))


if __name__ == '__main__':
    main()
