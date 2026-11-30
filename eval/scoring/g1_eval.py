"""Three-level spatial (interaction) evaluation: pure matching code, used by g1_rescore_gemini.py and g1_rescore_native.py, plus a
model loop (evaluate) for a G1 grounder of spark_g/. One matching is shared by all levels.
pred action: {p, tokens, tau, entities: [{role, box}]}; GT action: {hand, tool, target, tokens, boxes {token: {track: box}}, status}. Predicted boxes are compared with the GT track box at the prediction's own token. No GT action id regroups predictions.
L1: Hungarian (IoU >= thr only, role and action ignored, geometry only) between predicted entities and GT member instances visible at tau; a track has as many instances as memberships, and matches once at most inside a predicted action. Unmatched predicted = FP, unmatched visible member = FN.
L2: a matched entity counts if (track, role) is an unused GT membership of the event.
L3: Hungarian pred action <-> GT action maximising common (track, role); tp = intersection sizes (association only); strict = non-empty exact set with no unmatched entity in that action. L3t / strict_t additionally require the prediction's token tau to be one of the matched GT action's interaction support tokens, exact token, no tolerance: the primary action result. Membership is the whole action; a member invisible at tau is excluded from FN and from FP of its role at that token. Temporal mask quality is reported separately. Invariant: L3tp <= L2tp <= L1tp."""
import collections, os, json, os, sys
from scipy.optimize import linear_sum_assignment
import numpy as np
ROLES = ('hand', 'tool', 'target')
def iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.
def members(x):
    return [(m, r) for r in ROLES for m in x[r]]
def visible(x, tau):
    b = x['boxes'].get(str(tau), {}); return [(m, r) for m, r in members(x) if m in b]
def best_visible(x):
    tk = x.get('tokens') or [int(k) for k in x['boxes']]
    return max((visible(x, k) for k in tk), key=len, default=[])
def score_event(P, A, thr=.3):
    """P pred actions, A GT actions of one matched event -> counters. Geometry only in L1 (no role tie-break). A track matches at most once inside a predicted action; total matches respect its memberships. GT denominators: members visible at the prediction's token for a matched action, at the action's best token for a missed one, so strict set is reachable."""
    c = collections.Counter(); E = [(k, e, a['tau']) for k, a in enumerate(P) for e in a['entities']]; inst = [(j, m, r) for j, x in enumerate(A) for m, r in members(x)]
    c['n_pred_ent'] = len(E); c['n_pred_act'] = len(P); c['n_gt_act'] = len(A); c['n_gt_act_timed'] = sum(bool(x.get('tokens')) for x in A); assign = {}
    if E and inst:
        S = np.zeros((len(E), len(inst)))
        for i, (k, e, tau) in enumerate(E):
            for n, (j, m, r) in enumerate(inst):
                b = A[j]['boxes'].get(str(tau), {}).get(m)
                if b is not None:
                    v = iou(e['box'], b); S[i, n] = v if v >= thr else 0
        ro, co = linear_sum_assignment(-S); seen = set()
        for i, n in sorted(zip(ro, co), key=lambda t: -S[t[0], t[1]]):
            i, n = int(i), int(n)
            if S[i, n] > 0:
                key = (E[i][0], inst[n][1])
                if key in seen: c['duplicate_in_action'] += 1; continue
                seen.add(key); assign[i] = inst[n]
    c['l1_tp'] = len(assign); cap = collections.Counter((m, r) for j, m, r in inst); used = collections.Counter(); ent = {}
    for i, (j, m, r) in assign.items():
        pr = E[i][1]['role']; roles_of = [r2 for _, m2, r2 in inst if m2 == m]; c[f'conf_{pr if pr in roles_of else r}_{pr}'] += 1; ent[i] = (m, pr)
        if used[(m, pr)] < cap[(m, pr)]: used[(m, pr)] += 1; c['l2_tp'] += 1
    Pset = [collections.Counter() for _ in P]; un = collections.Counter()
    for i, (k, e, tau) in enumerate(E):
        if i in ent: Pset[k][ent[i]] += 1
        else: un[k] += 1
    matched = {}; mem = [collections.Counter(members(x)) for x in A]
    if P and A:
        I = np.array([[sum((Pset[k] & mem[j]).values()) + (.5 if P[k]['tau'] in set(A[j].get('tokens') or []) else 0.) for j in range(len(A))] for k in range(len(P))], dtype=float) + 1e-6   # member overlap decides; the token only separates repeated actions with the same set
        ro, co = linear_sum_assignment(-I)
        for k, j in zip(ro, co):
            k, j = int(k), int(j); vis = collections.Counter(visible(A[j], P[k]['tau'])); inv = mem[j] - vis; n = sum((Pset[k] & mem[j]).values()); matched[j] = k; c['l3_tp'] += n; c['matched_act'] += 1; c['members_invisible_at_tau'] += sum(inv.values())
            unver = 0; byrole = collections.Counter(r for _, r in inv)     # invisible at tau: membership kept, the box cannot be checked: excluded from FN and, for as many entities of that role, from FP
            for i_, (k2, e_, _) in enumerate(E):
                if k2 == k and i_ not in ent and byrole[e_['role']] > 0: byrole[e_['role']] -= 1; unver += 1
            if os.environ.get('G1_GT_FIXED') == '1':   # option G1_GT_FIXED=1 (the paper's setting): model-independent #GT = participants visible at the interaction's best-covered token; no prediction-dependent exclusions
                c['n_gt_ent'] += len(best_visible(A[j]))
            else:
                c['unverifiable_pred'] += unver; c['n_gt_ent'] += sum(vis.values()); c['n_pred_ent'] -= unver
            exact = sum(vis.values()) > 0 and Pset[k] == vis and un[k] == unver and sum(byrole.values()) == 0; c['strict_tp'] += exact
            if P[k]['tau'] in set(A[j].get('tokens') or []): c['l3t_tp'] += n; c['strict_t_tp'] += exact; c['tau_in_gt_action'] += 1
    for j, x in enumerate(A):
        if j not in matched: c['n_gt_ent'] += len(best_visible(x))
    c['l3_tp'] = min(c['l3_tp'], c['l2_tp']); c['l3t_tp'] = min(c['l3t_tp'], c['l2_tp'])
    return c
def f1(tp, np_, ng):
    p = tp / np_ if np_ else 0.; r = tp / ng if ng else 0.; return round(2 * p * r / (p + r), 4) if p + r else 0.
def f1x(tp, np_, ng):   # aggregate F1 at 6 decimals (no double rounding before the 3-decimal tables)
    p = tp / np_ if np_ else 0.; r = tp / ng if ng else 0.; return round(2 * p * r / (p + r), 6) if p + r else 0.
def summary(c):
    d = dict(L1_F1=f1x(c['l1_tp'], c['n_pred_ent'], c['n_gt_ent']), L2_F1=f1x(c['l2_tp'], c['n_pred_ent'], c['n_gt_ent']), L3_F1=f1x(c['l3_tp'], c['n_pred_ent'], c['n_gt_ent']), L3t_F1=f1x(c['l3t_tp'], c['n_pred_ent'], c['n_gt_ent']),
             strict_set_F1=f1x(c['strict_tp'], c['n_pred_act'], c['n_gt_act']), strict_set_recall=round(c['strict_tp'] / max(c['n_gt_act'], 1), 6), strict_t_F1=f1x(c['strict_t_tp'], c['n_pred_act'], c['n_gt_act_timed']), strict_t_recall=round(c['strict_t_tp'] / max(c['n_gt_act_timed'], 1), 6), cond_role=round(c['l2_tp'] / c['l1_tp'], 6) if c['l1_tp'] else None, cond_assoc=round(c['l3_tp'] / c['l2_tp'], 6) if c['l2_tp'] else None, action_count_F1=f1x(c['matched_act'], c['n_pred_act'], c['n_gt_act']), tau_in_gt_action=round(c['tau_in_gt_action'] / max(c['matched_act'], 1), 6), counts={k: int(v) for k, v in c.items() if not k.startswith('conf_')}, role_confusion={k[5:]: int(v) for k, v in c.items() if k.startswith('conf_')})
    return d
def add_time(c, P, A):
    """action interval quality on matched-by-best-tIoU pairs, token grid"""
    for a in P:
        best = 0.
        for x in A:
            if x['tokens']:
                u = len(set(a['tokens']) | set(x['tokens'])); best = max(best, len(set(a['tokens']) & set(x['tokens'])) / max(u, 1))
        c['time_sum_x1000'] += int(best * 1000); c['time_n'] += 1; c['time_hit30'] += best >= .3
def evaluate(m, items, gt_event=True, pred_event=True, thrs=(.3, .5)):
    """G1 grounder m (spark_g/g1_model.py) on loaded items -> metrics dict; needs spark_g/ on sys.path (stage_g, ib_model)."""
    import stage_g as SG, ib_model as IM, torch
    G = m.G; G.eval(); m.H.eval(); res = {}; SUB = {n_: {t: collections.Counter() for t in thrs} for n_ in ('multi_action', 'shared_entity')}; GTOK = {t: collections.Counter() for t in thrs}; C = {t: collections.Counter() for t in thrs}; F = {t: collections.Counter() for t in thrs}; ry, rp, tious, ftp, fnp, fng = [], [], [], 0, 0, 0
    with torch.no_grad():
        for it in items:
            r, ev = it['r'], it['events']
            p = G.forward_seq(r, ev, ce=False); reps = G.event_reps(p)
            if gt_event:
                for i, e in enumerate(ev):
                    P = m.predict_event(p, reps, i, e)
                    for t in thrs:
                        C[t].update(score_event(P, e['actions'], t)); add_time(C[t], P, e['actions'])
                        if len(e['actions']) > 1: SUB['multi_action'][t].update(score_event(P, e['actions'], t))
                        mem_ = [m_ for x_ in e['actions'] for m_ in x_['hand'] + x_['tool'] + x_['target']]
                        if len(set(mem_)) < len(mem_): SUB['shared_entity'][t].update(score_event(P, e['actions'], t))
                    gtk = sorted({k_ for x_ in e['actions'] for k_ in x_['tokens']})
                    if gtk:
                        Pg = m.predict_event(p, reps, i, e, gt_tokens=gtk)
                        for t in thrs: GTOK[t].update(score_event(Pg, e['actions'], t))
                for (i, j), lg in G.rel_logits(p, reps):
                    y = it['rel'].get((ev[i]['id'], ev[j]['id']), -1)
                    if y >= 0: ry.append(y); rp.append(int(lg.argmax()))
            if pred_event:
                b, _, _ = G.encode(r, '', with_target=False); g = G.lm.generate(**b, max_new_tokens=400, do_sample=False, stop_strings=['</evidence>'], tokenizer=G.P.tokenizer); G.lm.model.rope_deltas = None
                pev, _ = IM.safe_parse_events(G.P.tokenizer.decode(g[0, b['input_ids'].shape[1]:], skip_special_tokens=True)); mp, used = {}, set()
                for v_, i_, j_ in sorted(((SG.tiou(a_, b_), i_, j_) for i_, a_ in enumerate(pev) for j_, b_ in enumerate(ev)), reverse=True):
                    if v_ >= .3 and i_ not in mp and j_ not in used: mp[i_] = j_; used.add(j_)
                tious.append(sum(SG.tiou(pev[i_], ev[j_]) for i_, j_ in mp.items()) / max(len(pev), len(ev), 1)); ftp += len(mp); fnp += len(pev); fng += len(ev); pf = G.forward_seq(r, pev, ce=False) if pev else None; rf = G.event_reps(pf) if pev else None
                for i_, e_ in enumerate(pev):
                    P = m.predict_event(pf, rf, i_, e_); A = ev[mp[i_]]['actions'] if i_ in mp else []
                    for t in thrs: F[t].update(score_event(P, A, t))
                for j_, e_ in enumerate(ev):
                    if j_ not in used:
                        for t in thrs: F[t].update(score_event([], e_['actions'], t))
    m.H.train()
    macro = []
    for c in range(3):
        tp = sum(1 for y, q in zip(ry, rp) if y == c == q); fp = sum(1 for y, q in zip(ry, rp) if y != c and q == c); fn = sum(1 for y, q in zip(ry, rp) if y == c and q != c)
        if tp + fp + fn: macro.append(2 * tp / (2 * tp + fp + fn))
    if gt_event: res['gt_event'] = {str(t): dict(summary(C[t]), action_time_mean_tIoU=round(C[t]['time_sum_x1000'] / 1000 / max(C[t]['time_n'], 1), 4), action_time_hit30=round(C[t]['time_hit30'] / max(C[t]['time_n'], 1), 4)) for t in thrs}; res['relation_macroF1'] = round(sum(macro) / max(len(macro), 1), 4); res['gt_event_gt_token'] = {str(t): summary(GTOK[t]) for t in thrs}; res['subsets'] = {n_: {str(t): summary(v[t]) for t in thrs} for n_, v in SUB.items()}
    if pred_event: res['pred_event'] = {str(t): summary(F[t]) for t in thrs}; res['free_event'] = dict(mTIoU=round(sum(tious) / max(len(tious), 1), 4), F1_30=f1(ftp, fnp, fng))
    res['n_questions'] = len(items); return res
