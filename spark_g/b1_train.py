"""B1: role-conditioned bbox readout on the cached spatial features of a FROZEN fine-tuned backbone (FullTraceAux spatial head).
Only the readout is trained (the backbone is not loaded here; features are fixed tensors from a feature cache that is produced by a
separate extraction step, not part of this release). In SPARK-G only Readout and giou are used (stage_g, b3_train).
Readout input (per oracle-time patch k, role r), from the cached spatial head:
  alpha_p = softmax_p(z_{k,p,r})  (role logits)        h_sp = sum_p alpha_p v'_{k,p}   (256; v' = sv(V) + pos2d)
  c = sum_p alpha_p (x_p, y_p)  (patch centres, 0-1)       q_r  (256, role query)
  u = [h_sp ; c ; q_r]  (514)
f_box,r: per-role MLP  LayerNorm(514) -> Linear(514, 256) -> GELU -> Linear(256, 4) -> sigmoid -> (cx, cy, w, h) in 0-1
  -> xyxy = clip(cx -+ w/2, cy -+ h/2) to [0, 1]  (always valid: x1 < x2 since 0 < cx < 1 and w > 0)
Loss: lambda_1 * L1(xyxy) + lambda_g * (1 - GIoU)  (fixed 5 / 2, DETR convention; initial scales reported).
Targets: the GT box of that interaction's role at the patch; training uses SINGLE-INSTANCE units only (n distinct GT tracks
of the role among the interactions valid at the patch == 1); tool-absent interactions have no
tool unit (no presence prediction). Split: train questions -> 90 % fit / 10 % dev by RECORDING (seed 0); epoch selected on
dev mean-over-roles mIoU; the validation cache (val.pt) is only predicted (never used for any choice).
Modes: --overfit N (sanity: N single units, no dropout / wd, many steps) or full. Also: positional probe (ridge v' -> patch
centre, with and without pos2d), predictions for every validation / dev unit (single and multi), curves, timing / memory.
  python b1_train.py <out dir> --cache <dir> --labels <ftaux dir> --qrec <json> [--overfit 64]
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

ROLES = ('hand', 'tool', 'target')
TAUS = (.3, .4, .5, .6, .7, .8, .9)


def components(mask):
    h, w = len(mask), len(mask[0])
    seen = [[False] * w for _ in range(h)]
    comps = []
    for y in range(h):
        for x in range(w):
            if mask[y][x] and not seen[y][x]:
                st, cells = [(y, x)], []
                seen[y][x] = True
                while st:
                    a, b = st.pop()
                    cells.append((a, b))
                    for c, d in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                        if 0 <= c < h and 0 <= d < w and mask[c][d] and not seen[c][d]:
                            seen[c][d] = True
                            st.append((c, d))
                comps.append(cells)
    return comps


def s0_decode(M, thr):
    """heatmap decoding baseline: cells >= thr -> 4-connected component with the highest mass -> cell bbox (0-1000)"""
    h, w = len(M), len(M[0])
    comps = components([[M[y][x] >= thr for x in range(w)] for y in range(h)])
    if not comps:
        return None
    best = max(comps, key=lambda cs: sum(M[a][b] for a, b in cs))
    ys, xs = [a for a, _ in best], [b for _, b in best]
    return [round(min(xs) / w * 1000), round(min(ys) / h * 1000), round((max(xs) + 1) / w * 1000), round((max(ys) + 1) / h * 1000)]


def s0_all(z, h, w):
    M = z.float().sigmoid().reshape(h, w).tolist()
    mx = max(max(r) for r in M)
    out = {}
    for t in TAUS:
        out['thr_cc@{}'.format(t)] = s0_decode(M, t)
        out['rel_cc@{}'.format(t)] = s0_decode(M, t * mx)
    return out


def n_inst_map(a):
    trk = {(g['event'], g['iid']): {r: v['track_id'] for r, v in g['roles'].items()} for g in a['gt_interactions']}
    sv = {s['token']: s for s in a['supervised_valid']}
    out = {}
    for g in a['gt_interactions']:
        s = sv.get(g['token'])
        ints = [tuple(x) for x in s['interactions']] if s else [(g['event'], g['iid'])]
        if (g['event'], g['iid']) not in ints:
            ints.append((g['event'], g['iid']))
        for r in g['roles']:
            out[(g['event'], g['iid'], r)] = (len({trk[x][r] for x in ints if x in trk and r in trk[x]}), len(ints))
    return out


def pos2d(h, w, d):
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
    k = torch.arange(d // 4)
    f = 1.0 / (10000 ** (k / max(d // 4, 1)))
    py, px = (y.flatten()[:, None] / max(h, 1)) * 100 * f, (x.flatten()[:, None] / max(w, 1)) * 100 * f
    return torch.cat([py.sin(), py.cos(), px.sin(), px.cos()], -1)


def giou(a, b):   # xyxy (N, 4)
    ix = (torch.min(a[:, 2], b[:, 2]) - torch.max(a[:, 0], b[:, 0])).clamp(min=0)
    iy = (torch.min(a[:, 3], b[:, 3]) - torch.max(a[:, 1], b[:, 1])).clamp(min=0)
    inter = ix * iy
    ua = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    iou = inter / ua.clamp(min=1e-9)
    cw = torch.max(a[:, 2], b[:, 2]) - torch.min(a[:, 0], b[:, 0])
    ch = torch.max(a[:, 3], b[:, 3]) - torch.min(a[:, 1], b[:, 1])
    C = (cw * ch).clamp(min=1e-9)
    return iou - (C - ua) / C, iou


class Readout(nn.Module):
    def __init__(self, din=514, d=256):
        super().__init__()
        self.f = nn.ModuleList([nn.Sequential(nn.LayerNorm(din), nn.Linear(din, d), nn.GELU(), nn.Linear(d, 4)) for _ in ROLES])

    def forward(self, u, r):
        o = torch.zeros(len(u), 4, device=u.device)
        for i in range(3):
            m = r == i
            if m.any():
                o[m] = self.f[i](u[m])
        s = o.sigmoid()
        cx, cy, w, h = s.unbind(-1)
        return torch.stack([(cx - w / 2).clamp(0, 1), (cy - h / 2).clamp(0, 1), (cx + w / 2).clamp(0, 1), (cy + h / 2).clamp(0, 1)], -1)


def build(cache_files, labels, qrec, ctrl=''):
    U, R, B, meta, Z = [], [], [], [], []
    feats_v = []
    for f in cache_files:
        c = torch.load(f, map_location='cpu', weights_only=False)
        F = {(x['q'], x['k']): x for x in c['feats']}
        ninst = {}
        for t in c['targets']:
            if t['q'] not in ninst:
                ninst[t['q']] = n_inst_map(json.load(open(os.path.join(labels, t['q'] + '.json'))))
            x = F[(t['q'], t['k'])]
            ri = ROLES.index(t['role'])
            z = x['z'][ri].float()
            al = z.softmax(0)
            v = x['v'].float()
            h, w = x['h'], x['w']
            yy, xx = torch.meshgrid((torch.arange(h) + .5) / h, (torch.arange(w) + .5) / w, indexing='ij')
            c_ = torch.stack([(al * xx.flatten()).sum(), (al * yy.flatten()).sum()])
            U.append(x['qr'][ri].float() if ctrl == 'qonly' else torch.cat([al @ v, c_, x['qr'][ri].float()]))
            R.append(ri)
            B.append(torch.tensor(t['box'], dtype=torch.float) / 1000)
            n, m = ninst[t['q']][(t['event'], t['iid'], t['role'])]
            meta.append(dict(q=t['q'], k=t['k'], event=t['event'], iid=t['iid'], role=t['role'], n_inst=n, n_int=m,
                             rec=qrec[t['q']], h=h, w=w, map_max=float(z.sigmoid().max()), c=c_.tolist(),
                             softmax_max=round(float(al.max()), 4), eff_patches=round(float(torch.exp(-(al * al.clamp_min(1e-12).log()).sum())), 2),
                             logit_std=round(float(z.std()), 3)))
            Z.append(x['z'][ri])
        for x in c['feats'][:200]:
            feats_v.append((x['v'].float(), x['h'], x['w']))
        print('loaded', f, len(U), flush=True)
    return torch.stack(U), torch.tensor(R), torch.stack(B), meta, feats_v, Z


def pos_probe(fv):
    """ridge from patch features to normalized patch centre (x, y): v' (with pos2d) and v' - pos2d (MLP part only)"""
    res = {}
    for name in ('v_prime', 'v_prime_minus_pos2d'):
        X, Y = [], []
        for v, h, w in fv:
            if name != 'v_prime':
                v = v - pos2d(h, w, v.shape[1])
            yy, xx = torch.meshgrid((torch.arange(h) + .5) / h, (torch.arange(w) + .5) / w, indexing='ij')
            X.append(v); Y.append(torch.stack([xx.flatten(), yy.flatten()], -1))
        X, Y = torch.cat(X), torch.cat(Y)
        n = len(X); idx = torch.randperm(n, generator=torch.Generator().manual_seed(0)); tr, te = idx[:int(.8 * n)], idx[int(.8 * n):]
        Xa = torch.cat([X, torch.ones(n, 1)], 1)
        W = torch.linalg.solve(Xa[tr].T @ Xa[tr] + 1e-1 * torch.eye(Xa.shape[1]), Xa[tr].T @ Y[tr])
        P = Xa[te] @ W
        r2 = 1 - ((P - Y[te]) ** 2).sum(0) / ((Y[te] - Y[te].mean(0)) ** 2).sum(0)
        res[name] = dict(R2_x=round(float(r2[0]), 4), R2_y=round(float(r2[1]), 4), n_patches=n)
    return res


def evaluate(model, U, R, B, dev):
    model.eval()
    with torch.no_grad():
        P = torch.cat([model(U[i:i + 4096].to(dev), R[i:i + 4096].to(dev)).cpu() for i in range(0, len(U), 4096)])
    _, iou = giou(P, B)
    return P, iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--cache', required=True)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--qrec', required=True)
    ap.add_argument('--overfit', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--patience', type=int, default=10)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--l1', type=float, default=5.)
    ap.add_argument('--lg', type=float, default=2.)
    ap.add_argument('--ctrl', default='', help="'' = B1 readout; 'qonly' = control: u = q_r only (no spatial feature), same MLP")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0); random.seed(0)
    qrec = json.load(open(a.qrec))
    t0 = time.time()
    tr_files = sorted(glob.glob(os.path.join(a.cache, 'train_*.pt')))
    if a.overfit:
        tr_files = tr_files[:1] if tr_files else [os.path.join(a.cache, 'smoke.pt')]
    U, R, B, M, fv, Z = build(tr_files, a.labels, qrec, a.ctrl)
    log = dict(feature=('CONTROL u = q_r (256)' if a.ctrl == 'qonly' else 'u = [softmax_p(z_r)-pooled v\' (256); pooled patch centre (2); q_r (256)] = 514'),
               build_s=round(time.time() - t0, 1))
    log['positional_probe'] = pos_probe(fv)
    din = U.shape[1]
    model = Readout(din).to(dev)
    log['trainable_params'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log['optimizer_params'] = [n for n, p in model.named_parameters() if p.requires_grad]
    single = torch.tensor([m['n_inst'] == 1 for m in M])
    log['softmax_pool_diag_train'] = {r: dict(n=sum(m['role'] == r for m in M),
                                              med_eff_patches=sorted(m['eff_patches'] for m in M if m['role'] == r)[sum(m['role'] == r for m in M) // 2],
                                              med_softmax_max=sorted(m['softmax_max'] for m in M if m['role'] == r)[sum(m['role'] == r for m in M) // 2],
                                              med_logit_std=sorted(m['logit_std'] for m in M if m['role'] == r)[sum(m['role'] == r for m in M) // 2])
                                      for r in ROLES if any(m['role'] == r for m in M)}
    log['unique_targets_single'] = len({(m['q'], m['k'], m['role']) for m in M if m['n_inst'] == 1})
    if a.overfit:
        idx = torch.nonzero(single).flatten()[:a.overfit]
        fit, devi = idx, idx
        model = Readout(din).to(dev)
        for mdl in model.modules():
            if isinstance(mdl, nn.Dropout):
                mdl.p = 0
        wd = 0.
    else:
        recs = sorted({m['rec'] for m in M}); rnd = random.Random(0); rnd.shuffle(recs)
        dev_recs = set(recs[:max(1, len(recs) // 10)])
        isdev = torch.tensor([m['rec'] in dev_recs for m in M])
        fit = torch.nonzero(single & ~isdev).flatten(); devi = torch.nonzero(single & isdev).flatten()
        wd = 1e-4
        log['split'] = dict(fit_units=len(fit), dev_units=len(devi), dev_recordings=len(dev_recs), train_recordings=len(recs),
                            all_train_units=len(M), single_units=int(single.sum()))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=wd)
    with torch.no_grad():
        P0 = model(U[fit[:4096]].to(dev), R[fit[:4096]].to(dev)).cpu()
        g0, _ = giou(P0, B[fit[:4096]])
        log['init_loss_scale'] = dict(L1=round(float((P0 - B[fit[:4096]]).abs().mean()), 4), one_minus_GIoU=round(float((1 - g0).mean()), 4))
    curves, best, best_ep, bad = [], -1, -1, 0
    steps = 0
    E = 2000 if a.overfit else a.epochs
    bs = min(256, len(fit))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    grad_norms = []
    for ep in range(E):
        model.train()
        perm = fit[torch.randperm(len(fit))]
        tl = []
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            P = model(U[b].to(dev), R[b].to(dev)); T = B[b].to(dev)
            g, _ = giou(P, T)
            loss = a.l1 * (P - T).abs().mean() + a.lg * (1 - g).mean()
            opt.zero_grad(); loss.backward()
            if steps % 50 == 0:
                grad_norms.append(round(float(torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters() if p.grad is not None))), 4))
            opt.step(); steps += 1; tl.append(float(loss))
        if a.overfit and ep % 100 and ep != E - 1:
            continue
        _, iou_f = evaluate(model, U[fit], R[fit], B[fit], dev)
        _, iou_d = evaluate(model, U[devi], R[devi], B[devi], dev)
        rd = [float(iou_d[R[devi] == i].mean()) for i in range(3) if (R[devi] == i).any()]
        score = sum(rd) / len(rd)
        curves.append(dict(ep=ep, train_loss=round(sum(tl) / len(tl), 4), fit_mIoU=round(float(iou_f.mean()), 4), dev_mIoU_roles=round(score, 4),
                           dev_mIoU_by_role={ROLES[i]: round(float(iou_d[R[devi] == i].mean()), 4) for i in range(3) if (R[devi] == i).any()}))
        print(curves[-1], flush=True)
        if a.overfit:
            continue
        if score > best:
            best, best_ep, bad = score, ep, 0
            torch.save(model.state_dict(), os.path.join(a.out, 'readout_best.pt'))
        else:
            bad += 1
            if bad >= a.patience:
                break
    log['train_s'] = round(time.time() - t1, 1)
    log['peak_gpu_mem_MB'] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if torch.cuda.is_available() else None
    log['grad_norms_every50'] = grad_norms[:40]
    log['curves'] = curves
    if a.overfit:
        P, iou = evaluate(model, U[fit], R[fit], B[fit], dev)
        log['overfit'] = {'n': len(fit), 'final_mIoU': round(float(iou.mean()), 4), 'frac_iou>=.9': round(float((iou >= .9).float().mean()), 4),
                          'invalid_boxes': int(((P[:, 2] <= P[:, 0]) | (P[:, 3] <= P[:, 1])).sum()),
                          'roles_in_set': {ROLES[i]: int((R[fit] == i).sum()) for i in range(3)}}
        json.dump(log, open(os.path.join(a.out, 'log.json'), 'w'), indent=1)
        print(json.dumps({k: v for k, v in log.items() if k != 'curves'}, indent=1))
        return
    log['best_epoch'], log['best_dev_mIoU_roles'] = best_ep, round(best, 4)
    model.load_state_dict(torch.load(os.path.join(a.out, 'readout_best.pt')))
    # predictions: dev (all units) and validation (all units; single / multi flagged)
    preds = {}
    Pd, iou_d = evaluate(model, U, R, B, dev)
    isdev_all = [m['rec'] in dev_recs for m in M]
    if not a.ctrl:   # heatmap-decoding baseline (s0_all) from the same cached maps for the dev units
        for i, m in enumerate(M):
            if isdev_all[i]:
                m['s0'] = s0_all(Z[i], m['h'], m['w'])
    preds['dev'] = [dict(m, gt=(B[i] * 1000).round().tolist(), pred=(Pd[i] * 1000).round().tolist(), iou=round(float(iou_d[i]), 4))
                    for i, m in enumerate(M) if isdev_all[i]]
    Uv, Rv, Bv, Mv, _, Zv = build([os.path.join(a.cache, 'val.pt')], a.labels, qrec, a.ctrl)
    if not a.ctrl:
        for i, m in enumerate(Mv):
            m['s0'] = s0_all(Zv[i], m['h'], m['w'])
    Pv, iou_v = evaluate(model, Uv, Rv, Bv, dev)
    preds['val'] = [dict(m, gt=(Bv[i] * 1000).round().tolist(), pred=(Pv[i] * 1000).round().tolist(), iou=round(float(iou_v[i]), 4))
                       for i, m in enumerate(Mv)]
    log['invalid_boxes_val'] = int(((Pv[:, 2] <= Pv[:, 0]) | (Pv[:, 3] <= Pv[:, 1])).sum())
    json.dump(preds, open(os.path.join(a.out, 'preds.json'), 'w'))
    json.dump(log, open(os.path.join(a.out, 'log.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in log.items() if k != 'curves'}, indent=1))


if __name__ == '__main__':
    main()
