"""S1: interaction-timestamp proposal inside a GIVEN key event, on cached features of a frozen fine-tuned backbone (feature cache
from a separate extraction step, not part of this release). In SPARK-G only Head is used (stage_g.GModel.s1).
Supervision (what the labels provide): per GT interaction ONE representative timestamp t* (the temporal patch of the
contact-valid medoid; a box-overlap proxy over the model's INPUT frames, not verified physical contact) and its contact-valid
segment (qualifying input frames). Targets per event patch: positive = patch of a GT t*; ignore = other patches of that
interaction's contact segment (plausible but unlabelled contact, NOT treated as positive); negative = every other patch of the
event. Every t* is an input frame by construction, so the observable upper bound is 100 % (reported).
Model: x_t = [tv_t, vm_t, zmax_t, zmean_t, a_t, relpos_t, tq] (776) -> LN -> Linear(776, 256) -> GELU -> Linear(256, 1).
BCE with positive weight min(n_neg / n_pos, 10). Fit / dev = train recordings 90 / 10 (seed 0, as b1_train); the validation cache
(val.pt) is only predicted.
Decoding: score sigma(s_t) inside the event; greedy temporal NMS (radius 1 patch), keep score >= tau, at most Kmax; 0 proposals
allowed. tau, Kmax chosen on dev by F1 at tolerance +-1 patch. Also Recall@K (top-K after NMS, no threshold).
Matching: per event, maximum one-to-one matching of GT t* and proposals with |patch difference| <= delta (delta 0 / 1 / 2 patches;
1 patch ~ 0.5 s); localisation error = |time difference| of matched pairs.
Baselines on the same events: midpoint (1 proposal), uniform-K (K evenly spaced), backbone relevance logit a_t ranking, hand x target
heatmap (zmax_hand * zmax_target) ranking; ranking baselines decoded exactly as the model (NMS, dev-chosen tau / Kmax).
  python t1_s1.py <out dir> --cache <dir> --labels <ftaux dir> --data <fulltrace jsonl> --qrec <json>
"""
import argparse
import glob
import json
import os
import random
import re
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

DELTAS = (0, 1, 2)


def events_of(row):
    return [(m.group(1), float(m.group(2)), float(m.group(3))) for m in re.finditer(
        r'<event id="(E\d+)">\s*<start>([0-9.]+)</start>\s*<end>([0-9.]+)</end>', row['gt_evidence'])]


def build(cache_files, labels, rows, qrec, events_override=None):
    """-> list of event samples: dict(q, rec, event, start, end, idx (patch indices), X (n, 776), pos, ign, gt (list of
    (token, time, iid)), ts (patch times))"""
    out = []
    for f in cache_files:
        c = torch.load(f, map_location='cpu', weights_only=False)
        for it in c['items']:
            q = it['q']
            lab = json.load(open(os.path.join(labels, q + '.json')))
            ts = it['patch_ts']
            T = it['T']
            tok_of = {}
            for k, tk in enumerate(lab['tokens']):
                tok_of[tk[0]] = k
                tok_of[tk[1]] = k
            evs = events_override[q] if events_override is not None else events_of(rows[q])
            gts = lab.get('gt_interactions') or []
            for eid, s, e in evs:
                idx = [t for t in range(T) if s - 1e-6 <= ts[t] <= e + 1e-6]
                if not idx:
                    continue
                rel = torch.tensor([(ts[t] - s) / max(e - s, 1e-6) for t in idx])[:, None]
                X = torch.cat([it['tv'][idx].float(), it['vm'][idx].float(), it['zmax'][idx].float(), it['zmean'][idx].float(),
                               it['a'][idx][:, None].float(), rel, it['tq'].float()[None].expand(len(idx), -1)], 1)
                gt = [(g['token'], ts[g['token']], g['iid'], g) for g in gts if g['event'] == eid] if events_override is None else []
                pos = torch.zeros(len(idx))
                ign = torch.zeros(len(idx))
                pos_tok = {g[0] for g in gt}
                for g in gt:
                    for fr in g[3].get('segment_frames', []):
                        k = tok_of.get(fr)
                        if k is not None and k in idx and k not in pos_tok:
                            ign[idx.index(k)] = 1
                for k in pos_tok:
                    if k in idx:
                        pos[idx.index(k)] = 1
                out.append(dict(q=q, rec=qrec.get(q), event=eid, start=s, end=e, idx=idx, X=X, pos=pos, ign=ign,
                                gt=[(g[0], g[1], g[2]) for g in gt], ts=[ts[t] for t in idx],
                                a=it['a'][idx].float(), hz=(it['zmax'][idx, 0] * it['zmax'][idx, 2]).float()))
        print('loaded', f, len(out), flush=True)
    return out


class Head(nn.Module):
    def __init__(self, din=776, d=256):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, x):
        return self.f(x).squeeze(-1)


def decode(scores, tau, kmax, radius=1):
    """greedy temporal NMS over event positions; returns kept positions (in score order)"""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    kept = []
    for i in order:
        if len(kept) >= kmax or scores[i] < tau:
            break
        if all(abs(i - j) > radius for j in kept):
            kept.append(i)
    return kept


def match(gt_pos, pr_pos, delta):
    """maximum one-to-one matching |g - p| <= delta (augmenting paths); -> list of (g, p)"""
    adj = {g: [p for p in range(len(pr_pos)) if abs(gt_pos[g] - pr_pos[p]) <= delta] for g in range(len(gt_pos))}
    mp = {}

    def aug(g, seen):
        for p in sorted(adj[g], key=lambda p: abs(gt_pos[g] - pr_pos[p])):
            if p in seen:
                continue
            seen.add(p)
            if p not in mp or aug(mp[p], seen):
                mp[p] = g
                return True
        return False
    for g in range(len(gt_pos)):
        aug(g, set())
    return [(g, p) for p, g in mp.items()]


def evaluate(samples, props):
    """props[i] = list of predicted positions (indices into sample idx). -> metrics per delta"""
    res = {}
    for d in DELTAS:
        tp = fp = fn = 0
        err = []
        multi_cov = [0, 0]
        for s, pr in zip(samples, props):
            gpos = [s['idx'].index(g[0]) if g[0] in s['idx'] else None for g in s['gt']]
            gpos_ok = [p for p in gpos if p is not None]
            m = match(gpos_ok, pr, d)
            tp += len(m)
            fp += len(pr) - len(m)
            fn += len(s['gt']) - len(m)
            err += [abs(s['ts'][gpos_ok[g]] - s['ts'][pr[p]]) for g, p in m]
            if len(s['gt']) >= 2:
                multi_cov[0] += len(m)
                multi_cov[1] += len(s['gt'])
        P = tp / max(tp + fp, 1)
        R = tp / max(tp + fn, 1)
        res['d{}'.format(d)] = dict(P=round(P, 4), R=round(R, 4), F1=round(2 * P * R / max(P + R, 1e-9), 4), tp=tp, fp=fp, fn=fn,
                                    mean_abs_err_s=round(sum(err) / max(len(err), 1), 3),
                                    multi_interaction_event_recall=round(multi_cov[0] / max(multi_cov[1], 1), 4))
    res['proposals_per_event'] = round(sum(len(p) for p in props) / max(len(props), 1), 3)
    res['gt_per_event'] = round(sum(len(s['gt']) for s in samples) / max(len(samples), 1), 3)
    return res


def recall_at_k(samples, scores_list, ks=(1, 2, 3, 5)):
    out = {}
    for k in ks:
        props = [decode(sc, -1e9, k) for sc in scores_list]
        r = evaluate(samples, props)
        out['K{}'.format(k)] = {d: r[d]['R'] for d in ('d0', 'd1', 'd2')}
    return out


def choose(samples, scores_list):
    best = None
    for tau in [x / 20 for x in range(1, 20)]:
        for km in (1, 2, 3, 4, 5, 8):
            props = [decode(sc, tau, km) for sc in scores_list]
            f = evaluate(samples, props)['d1']['F1']
            if best is None or f > best[0]:
                best = (f, tau, km)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--cache', required=True)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--qrec', required=True)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--patience', type=int, default=8)
    ap.add_argument('--pred_events', default='', help='free-generation event predictions of the validation questions (preds_*.jsonl): S1 proposals inside the PREDICTED events')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    rows = {json.loads(l)['question_id']: json.loads(l) for l in open(a.data)}
    qrec = json.load(open(a.qrec))
    t0 = time.time()
    tr = build(sorted(glob.glob(os.path.join(a.cache, 'train_*.pt'))), a.labels, rows, qrec)
    va = build([os.path.join(a.cache, 'val.pt')], a.labels, rows, qrec)
    log = dict(build_s=round(time.time() - t0, 1))
    recs = sorted({s['rec'] for s in tr if s['gt']})
    rnd = random.Random(0)
    rnd.shuffle(recs)
    dev_recs = set(recs[:max(1, len(recs) // 10)])
    fit = [s for s in tr if s['rec'] not in dev_recs]
    dv = [s for s in tr if s['rec'] in dev_recs]

    def stats(S):
        n = len(S)
        g = [len(s['gt']) for s in S]
        same = sum(len(s['gt']) - len({x[0] for x in s['gt']}) for s in S)
        return dict(events=n, events_with_gt=sum(x > 0 for x in g), gt_interactions=sum(g), events_multi_gt=sum(x >= 2 for x in g),
                    gt_sharing_a_patch=same, patches_per_event=round(sum(len(s['idx']) for s in S) / max(n, 1), 2),
                    pos=int(sum(float(s['pos'].sum()) for s in S)), ign=int(sum(float(s['ign'].sum()) for s in S)),
                    gt_outside_event_patches=sum(1 for s in S for x in s['gt'] if x[0] not in s['idx']))
    log['data'] = dict(fit=stats(fit), dev=stats(dv), val=stats(va), dev_recordings=len(dev_recs), train_recordings=len(recs),
                       observable_upper_bound='100% (t* is an input frame by construction)')
    print(json.dumps(log['data'], indent=1), flush=True)
    model = Head().to(dev)
    log['trainable_params'] = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xf = torch.cat([s['X'] for s in fit])
    Yf = torch.cat([s['pos'] for s in fit])
    If = torch.cat([s['ign'] for s in fit])
    keep = If == 0
    Xf, Yf = Xf[keep], Yf[keep]
    pw = min(float((Yf == 0).sum() / Yf.sum().clamp(min=1)), 10.)
    log['fit_patches'], log['pos_weight'] = len(Yf), round(pw, 3)

    def scores(S):
        model.eval()
        with torch.no_grad():
            return [model(s['X'].to(dev)).sigmoid().cpu().tolist() for s in S]
    best, best_ep, bad, curves = -1, -1, 0, []
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Yf))
        tl = []
        for i in range(0, len(perm), 1024):
            b = perm[i:i + 1024]
            loss = F.binary_cross_entropy_with_logits(model(Xf[b].to(dev)), Yf[b].to(dev), pos_weight=torch.tensor(pw, device=dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl.append(float(loss))
        sd = scores(dv)
        r1 = recall_at_k(dv, sd, (1,))['K1']['d1']
        curves.append(dict(ep=ep, loss=round(sum(tl) / len(tl), 4), dev_R1_d1=r1))
        print(curves[-1], flush=True)
        if r1 > best:
            best, best_ep, bad = r1, ep, 0
            torch.save(model.state_dict(), os.path.join(a.out, 's1_best.pt'))
        else:
            bad += 1
            if bad >= a.patience:
                break
    log['curves'], log['best_epoch'] = curves, best_ep
    model.load_state_dict(torch.load(os.path.join(a.out, 's1_best.pt')))
    res = {}
    S_dev, S_val = scores(dv), scores(va)
    methods = {'S1': (S_dev, S_val),
               'J3_relevance': ([s['a'].sigmoid().tolist() for s in dv], [s['a'].sigmoid().tolist() for s in va]),
               'J3_hand_x_target': ([s['hz'].tolist() for s in dv], [s['hz'].tolist() for s in va])}
    for name, (sd, sv) in methods.items():
        f, tau, km = choose(dv, sd)
        props = [decode(sc, tau, km) for sc in sv]
        res[name] = dict(dev_F1_d1=round(f, 4), tau=tau, kmax=km, val=evaluate(va, props), val_recall_at_k=recall_at_k(va, sv),
                         dev=evaluate(dv, [decode(sc, tau, km) for sc in sd]))
        if name == 'S1':
            s1_props = props
    res['midpoint'] = dict(val=evaluate(va, [[min(range(len(s['idx'])), key=lambda i: abs(s['ts'][i] - (s['start'] + s['end']) / 2))] for s in va]))
    for k in (2, 3):
        res['uniform{}'.format(k)] = dict(val=evaluate(va, [sorted({round((j + .5) * len(s['idx']) / k - .5) for j in range(k)} & set(range(len(s['idx'])))) for s in va]))
    # recording-disjoint val subset (S1 and midpoint)
    train_recs = {qrec[q] for q in rows if q not in {s['q'] for s in va}}
    vd = [i for i, s in enumerate(va) if s['rec'] not in train_recs]
    res['S1_val_recording_disjoint'] = evaluate([va[i] for i in vd], [s1_props[i] for i in vd])
    res['midpoint_val_recording_disjoint'] = evaluate([va[i] for i in vd], [[min(range(len(va[i]['idx'])), key=lambda j: abs(va[i]['ts'][j] - (va[i]['start'] + va[i]['end']) / 2))] for i in vd])
    log['results'] = res
    props_out = {}
    for s, pr, sc in zip(va, s1_props, S_val):
        props_out.setdefault(s['q'], []).append(dict(event_id=s['event'], start=s['start'], end=s['end'],
                                                    proposals=[dict(time=s['ts'][p], patch=s['idx'][p], score=round(sc[p], 4)) for p in pr]))
    json.dump(props_out, open(os.path.join(a.out, 'proposals_val_gtevent.json'), 'w'), indent=1)
    if a.pred_events:   # end-to-end input: the same S1 model / tau / Kmax inside the predicted events (no GT used)
        P = {}
        for f in glob.glob(os.path.join(a.pred_events, 'preds_*.jsonl')):
            for l in open(f):
                r = json.loads(l)
                P[r['question_id']] = [(m.group(1), float(m.group(2)), float(m.group(3))) for m in re.finditer(
                    r'<event id="(E\d+)">\s*<start>([0-9.]+)</start>\s*<end>([0-9.]+)</end>', r['reply'])]
        vq = {s['q'] for s in va}
        vp = build([os.path.join(a.cache, 'val.pt')], a.labels, rows, qrec, events_override={q: P.get(q, []) for q in vq})
        tau, km = res['S1']['tau'], res['S1']['kmax']
        pe = {q: [] for q in vq}
        for s, sc in zip(vp, scores(vp)):
            pr = decode(sc, tau, km)
            pe[s['q']].append(dict(event_id=s['event'], start=s['start'], end=s['end'],
                                   proposals=[dict(time=s['ts'][p], patch=s['idx'][p], score=round(sc[p], 4)) for p in pr]))
        json.dump(pe, open(os.path.join(a.out, 'proposals_val_predevent.json'), 'w'), indent=1)
        log['pred_events'] = dict(questions=len(pe), events=sum(len(v) for v in pe.values()),
                                  proposals=sum(len(e['proposals']) for v in pe.values() for e in v))
        json.dump(log, open(os.path.join(a.out, 'log.json'), 'w'), indent=1)
    json.dump(log, open(os.path.join(a.out, 'log.json'), 'w'), indent=1)
    for k, v in res.items():
        print(k, json.dumps(v)[:600])


if __name__ == '__main__':
    main()
