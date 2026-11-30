"""Scores saved free-run predictions in the common JSON output format of the MLLM baselines (eval/baselines/inference.py,
mllm_infer.py, proprietary/*.py), one JSON object per reply:
  evidence   [{id, start, end, description}]   key events, times in seconds
  grounding  [{event_id, interactions: [{id, t, boxes: [{role (hand / tool / target), track, box [x1, y1, x2, y2] in 0-1000}]}]}]
  relations  [{source, target, type (causes / enables)}]
  answer     free text, judged by eval/judge/judge.py
Spatial levels L1 / L2 / L3 with g1_eval.score_event.
Each predicted interaction is taken as one predicted action with the members the model wrote in it (its own grouping, no heuristic), tau = the input token nearest its t.
Note: the e2e prompt defined an interaction as one hand manipulating a target; multi-hand GT actions are not expressible in that prompt, so splits of them are reported apart (expressible subset: GT action with 1 hand, <= 1 tool, 1 target).
Events: Hungarian on temporal IoU, pairs with IoU >= .3; unmatched predicted events -> FP entities and actions, unmatched GT events -> FN.
Relations: GT pairs of kept events; pair covered when both endpoints are matched; confusion over before / causes / enables; end-to-end macro-F1
with a pair whose event is unmatched counted wrong for its GT class.
Inputs:
  runs       {name: [preds dir, judge dir, judge cond]} (--runs or $G1_RUNS, JSON; paths relative to --runs_root, default: as given).
             Replies: <preds dir>/preds_*.jsonl, one {question_id, reply} per line. Answer verdicts: rows with cond == judge cond of
             <judge dir>/judge/judge_gpt-oss-120b/verdicts.json ({"verdicts": [{qid, cond, correct}, ...]}); no file -> accuracy 0.
  GT         --hf_eval <eval.jsonl> (the primary path): GT, relations and the question set (the gold-labeled questions, or all
             with --all_questions) from the Hugging Face file, via hf_gt.py; relations = the released dependencies (= G1_RELSRC=label).
             Otherwise the per-question files below.
  questions  JSON list of the question ids to score (--questions; without --hf_eval: $G1_VAL, or eval_question_ids in configs/paths.yaml)
  GT files   <gt dir>/<question_id>.json (--gt_dir, $G1_GD, or eval_token_gt_dir): token-level GT {tokens, events: [{id, old_id, start,
             end, actions: [{hand, tool, target, tokens, boxes {token: {track: box}}}]}]}; a question without a GT file is skipped
  labels     per-question label json, template with {} for the question id (--labels, $G1_LABS, or <eval_labels_dir>/{}.json):
             {tokens, relations: [[old event id, type, old event id], ...]}
Options (environment variables; the paper's setting is G1_GT_FIXED=1 G1_REPAIR=1 G1_RELSRC=label G1_DIRECTED=1):
  G1_GT_FIXED=1    model-independent number of GT participants (g1_eval.score_event)
  G1_REPAIR=1      rule-based recovery of truncated / malformed JSON replies (json_repair.py)
  G1_RELSRC=label  GT relations from the label json (the human-verified relations); otherwise from the <relation> tags of the
                   'target' of --relation_rows (jsonl rows with question_id)
  G1_DIRECTED=1    a dependency edge must point from the earlier to the later matched GT event (a reversed edge is wrong)
  G1_SPLIT         name written to the output (default 'eval')
python g1_rescore_gemini.py <out json> --hf_eval eval.jsonl [--runs JSON] [--runs_root DIR] [--questions Q] [--all_questions]
python g1_rescore_gemini.py <out json> [--runs JSON] [--runs_root DIR] [--questions Q] [--gt_dir D] [--labels T]"""
import argparse, collections, json, os, re, sys
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))  # repo root
from egospark_paths import path
import g1_eval as GE
import hf_gt
HF = None   # --hf_eval: {question_id: eval.jsonl row}, the GT source instead of the per-question files
B = ''; GD = LAB = S2 = None; VAL = []; RUNS = {}   # set from the command line (see __main__)
DIRECTED = os.environ.get('G1_DIRECTED') == '1'   # edges must point from the earlier to the later matched GT event
REL = re.compile(r'<relation>(E\d+) (causes|enables) (E\d+)</relation>')
def tiou(a, b):
    i = max(0., min(a[1], b[1]) - max(a[0], b[0])); u = max(a[1], b[1]) - min(a[0], b[0]); return i / u if u > 0 else 0.
def gt_rel(q, g):
    if os.environ.get('G1_RELSRC') == 'label':
        lab = {(a, b): 1 if t == 'causes' else 2 for a, t, b in json.load(open(LAB.format(q))).get('relations') or [] if t in ('causes', 'enables')}
        old = {e['old_id']: e['id'] for e in g['events']}; ids = [e['id'] for e in g['events']]; inv = {v: k for k, v in old.items()}
        return {(i, j): lab.get((inv[ids[i]], inv[ids[j]]), 0) for i in range(len(ids)) for j in range(i + 1, len(ids))}
    s2 = None
    for l in open(S2):
        if q in l:
            r = json.loads(l)
            if r['question_id'] == q: s2 = r; break
    lab = {(a, b): 1 if t == 'causes' else 2 for a, t, b in REL.findall(s2['target'])} if s2 else {}
    old = {e['old_id']: e['id'] for e in g['events']}; ids = [e['id'] for e in g['events']]; inv = {v: k for k, v in old.items()}
    return {(i, j): lab.get((inv[ids[i]], inv[ids[j]]), 0) for i in range(len(ids)) for j in range(i + 1, len(ids))}
def parse(reply):
    if os.environ.get('G1_REPAIR') == '1':   # option: rule-based recovery of truncated / malformed JSON
        import json_repair; return json_repair.repair_parse(reply)
    m = re.search(r'\{.*\}', reply or '', re.S)
    try: return json.loads(m.group(0)) if m else None
    except Exception: return None
def main(out):
    G = {}; skipped = 0
    for q in VAL:
        if HF is not None:   # --hf_eval: token-level GT of the eval.jsonl row
            if q in HF: G[q] = hf_gt.token_gt(HF[q])
            else: skipped += 1
            continue
        p = GD + q + '.json'
        if os.path.exists(p): g = json.load(open(p)); g['pts'] = json.load(open(LAB.format(q)))['tokens']; G[q] = g
        else: skipped += 1
    pts = {q: [(t[2] + (t[3] if t[3] is not None else t[2])) / 2 for t in g['tokens']] for q, g in G.items()}; RL = {q: hf_gt.relations(HF[q]) if HF is not None else gt_rel(q, g) for q, g in G.items()}
    res = dict(gt_version='action_set_v3j_token', split=os.environ.get('G1_SPLIT', 'eval'), questions_kept=len(G), questions_removed_by_gt=skipped, iou_event_match=.3, tau='nearest input token to the predicted t', models={})
    for name, (pd, jd, cond) in RUNS.items():
        P = {}
        import glob
        for f_ in sorted(glob.glob(B + pd + '/preds_*.jsonl')):
            for l in open(f_):
                r = json.loads(l); P[r['question_id']] = parse(r.get('reply'))
        _vf = B + jd + '/judge/judge_gpt-oss-120b/verdicts.json'   # no judge file -> accuracy 0
        V = {v['qid']: str(v['correct']) == 'True' for v in json.load(open(_vf))['verdicts'] if v['cond'] == cond} if os.path.exists(_vf) else {}
        C = {t: collections.Counter() for t in (.3, .5)}; CC = {t: collections.Counter() for t in (.3, .5)}; SUB = {k: {t: collections.Counter() for t in (.3, .5)} for k in ('expressible_events', 'multi_hand_events', 'multi_action', 'shared_entity')}
        tm = []; tp_ = []; tg_ = []; et = collections.Counter(); ftp = fnp = fng = 0; rc = collections.Counter(); ry, rp = [], []; invalid = 0; per_q = {}
        for q, g in G.items():
            o = P.get(q); ok = V.get(q, False)
            if o is None: invalid += 1; o = {}
            pe = [e for e in (o.get('evidence') or []) if isinstance(e, dict) and isinstance(e.get('start'), (int, float)) and isinstance(e.get('end'), (int, float))]
            ge = g['events']; M_ = np.array([[tiou((a['start'], a['end']), (b['start'], b['end'])) for b in ge] for a in pe]) if pe and ge else np.zeros((len(pe), len(ge)))
            mt = {}
            if pe and ge:
                ro, co = linear_sum_assignment(-M_); s_ = sum(M_[i, j] for i, j in zip(ro, co) if M_[i, j] > 0); tm.append(s_ / max(len(pe), len(ge)))
                pi0 = {int(i): int(j) for i, j in zip(ro, co) if M_[i, j] > 0}
                inter = lambda a, b: max(0., min(a['end'], b['end']) - max(a['start'], b['start']))
                tp_.append(sum(inter(pe[i], ge[j]) / max(pe[i]['end'] - pe[i]['start'], 1e-6) for i, j in pi0.items()) / len(pe)); tg_.append(sum(inter(pe[i], ge[j]) / max(ge[j]['end'] - ge[j]['start'], 1e-6) for i, j in pi0.items()) / len(ge))
                mt = {int(i): int(j) for i, j in zip(ro, co) if M_[i, j] >= .3}
            else:
                tm.append(0.); tp_.append(0.) if pe else None; tg_.append(0.); pi0 = {}
            ftp += len(mt); fnp += len(pe); fng += len(ge)
            gi = {e.get('event_id'): e for e in (o.get('grounding') or []) if isinstance(e, dict)}; acts = []
            for i, e in enumerate(pe):
                A = []
                for it in (gi.get(e['id'], {}).get('interactions') or []):
                    if not isinstance(it, dict) or not isinstance(it.get('t'), (int, float)): continue
                    tau = min(range(len(pts[q])), key=lambda k: abs(pts[q][k] - it['t'])); ents = [dict(role=b['role'], box=b['box'], track=b.get('track')) for b in (it.get('boxes') or []) if isinstance(b, dict) and b.get('role') in GE.ROLES and isinstance(b.get('box'), list) and len(b['box']) == 4]
                    A.append(dict(tau=tau, tokens=[tau], entities=ents, id=it.get('id'), t=it['t']))
                acts.append(A)
            qc = collections.Counter()
            for t in (.3, .5):
                for i, A in enumerate(acts):
                    GA = ge[mt[i]]['actions'] if i in mt else []; s = GE.score_event(A, GA, t); C[t].update(s)
                    if ok: CC[t].update(s)
                    if t == .3: qc.update(s)
                    if i in mt:
                        ex = all(len(x['hand']) == 1 and len(x['tool']) <= 1 and len(x['target']) == 1 for x in GA); mh = any(len(x['hand']) > 1 for x in GA)
                        if ex: SUB['expressible_events'][t].update(s)
                        if mh: SUB['multi_hand_events'][t].update(s)
                        if len(GA) > 1: SUB['multi_action'][t].update(s)
                        mem = [m for x in GA for m in x['hand'] + x['tool'] + x['target']]
                        if len(set(mem)) < len(mem): SUB['shared_entity'][t].update(s)
                matched = set(mt.values())
                for j, e in enumerate(ge):
                    if j not in matched:
                        s = GE.score_event([], e['actions'], t); C[t].update(s)
                        if ok: CC[t].update(s)
                        if t == .3: qc.update(s)
            per_q[q] = dict(correct=ok, l1=qc['l1_tp'], l2=qc['l2_tp'], l3=qc['l3_tp'], l3t=qc['l3t_tp'], n_pred_ent=qc['n_pred_ent'], n_gt_ent=qc['n_gt_ent'], events_matched=len(mt), n_pred_events=len(pe), n_gt_events=len(ge))
            inv0 = {j: i for i, j in pi0.items()}; ped0 = {}
            for r_ in (o.get('relations') or []):
                if isinstance(r_, dict) and r_.get('type') in ('causes', 'enables'): ped0[(r_.get('source'), r_.get('target'))] = r_['type']
            gte = {(i, j): y for (i, j), y in RL[q].items() if y > 0}; pid = {e['id']: i for i, e in enumerate(pe)}
            hit = 0
            for (a, b), ty in ped0.items():
                if a in pid and b in pid and pid[a] in mt and pid[b] in mt:   # Edge F1 endpoints through the tIoU >= .3 event matching
                    i, j = (mt[pid[a]], mt[pid[b]]) if DIRECTED else sorted((mt[pid[a]], mt[pid[b]]))   # G1_DIRECTED=1 -> a reversed edge is not a TP
                    if gte.get((i, j)) == (1 if ty == 'causes' else 2): hit += 1
            et['tp'] += hit; et['np'] += len(ped0); et['ng'] += len(gte)
            mtq = float(tm[-1]); l3f = GE.f1(qc['l3t_tp'], qc['n_pred_ent'], qc['n_gt_ent']) if qc['n_gt_ent'] or qc['n_pred_ent'] else 0.
            per_q[q].update(mTIoU=round(mtq, 4), l3t_f1=l3f, T=bool(mtq >= .3), S=bool(l3f >= .3))
            inv = {j: i for i, j in mt.items()}; ped = {}
            for r_ in (o.get('relations') or []):
                if isinstance(r_, dict) and r_.get('type') in ('causes', 'enables'): ped[(r_.get('source'), r_.get('target'))] = 1 if r_['type'] == 'causes' else 2
            for (i, j), y in RL[q].items():
                if i in inv and j in inv:
                    a, b = pe[inv[i]]['id'], pe[inv[j]]['id']; yp = (ped.get((a, b), -1 if (b, a) in ped else 0) if DIRECTED else ped.get((a, b), ped.get((b, a), 0))); rc[(y, yp)] += 1; rc['covered'] += 1   # directed -> reversed edge = error
                else: yp = -1   # a pair with an unmatched event is counted wrong for its GT class (never a correct before)
                rc['pairs'] += 1; ry.append(y); rp.append(yp)
            # D = dependency grounding of the question, parallel to T and S: typed dependency-edge F1 >= .3 between the predicted
            # causes/enables edges (endpoints mapped through the same tIoU >= .3 event matching as T; an edge with an unmatched endpoint is a
            # false positive) and the GT causes/enables edges; a question without GT dependent edges is D when no dependent edge is predicted.
            _gd = {(i, j): y for (i, j), y in RL[q].items() if y > 0}; _pid = {e['id']: k for k, e in enumerate(pe)}; _tp = 0
            for (a_, b_), y_ in ped.items():
                if a_ in _pid and b_ in _pid and _pid[a_] in mt and _pid[b_] in mt and _gd.get((mt[_pid[a_]], mt[_pid[b_]]) if DIRECTED else tuple(sorted((mt[_pid[a_]], mt[_pid[b_]])))) == y_: _tp += 1
            _f = 2 * _tp / (len(ped) + len(_gd)) if (ped or _gd) else 1.
            per_q[q].update(D=bool(_f >= .3), dep_f1=round(_f, 4))
        macro = []
        for c in range(3):
            tp = sum(1 for y, p in zip(ry, rp) if y == c == p); fp = sum(1 for y, p in zip(ry, rp) if y != c and p == c); fn = sum(1 for y, p in zip(ry, rp) if y == c and p != c)
            if tp + fp + fn: macro.append(2 * tp / (2 * tp + fp + fn))
        cov_ = {k: v for k, v in rc.items() if isinstance(k, tuple)}
        rel = dict(pairs=rc['pairs'], covered=rc['covered'], macroF1_end_to_end=round(sum(macro) / max(len(macro), 1), 6), confusion_covered={'%d->%d' % k: v for k, v in sorted(cov_.items())},
                   covered_correct=sum(v for (y, p), v in cov_.items() if y == p), existence_errors=sum(v for (y, p), v in cov_.items() if (y == 0) != (p == 0)), type_errors=sum(v for (y, p), v in cov_.items() if y > 0 and p > 0 and y != p), gt_edges_covered=sum(v for (y, p), v in cov_.items() if y > 0))
        A_ = [per_q[q]['correct'] for q in G]; Tq = [per_q[q]['T'] for q in G]; Sq = [per_q[q]['S'] for q in G]; N_ = len(G)
        gcr = dict(GCR_T=round(sum(a and t for a, t in zip(A_, Tq)) / N_, 6), GCR_ST=round(sum(a and t and s_ for a, t, s_ in zip(A_, Tq, Sq)) / N_, 6)); gcr['SCR_T'] = round(sum(A_) / N_ - gcr['GCR_T'], 6); gcr['SCR_ST'] = round(sum(A_) / N_ - gcr['GCR_ST'], 6); Dq = [per_q[q]['D'] for q in G]; gcr['GCR_STD'] = round(sum(a and t and s_ and d_ for a, t, s_, d_ in zip(A_, Tq, Sq, Dq)) / N_, 6); gcr['SCR_STD'] = round(sum(A_) / N_ - gcr['GCR_STD'], 6); gcr['D_rate'] = round(sum(Dq) / N_, 6)
        gcr['counts'] = dict(correct=sum(A_), correct_T=sum(a and t for a, t in zip(A_, Tq)), correct_TS=sum(a and t and s_ for a, t, s_ in zip(A_, Tq, Sq)))
        res['models'][name] = dict(n_questions=len(G), gcr=gcr, edge=dict(F1=GE.f1x(et['tp'], et['np'], et['ng']), tp=et['tp'], pred=et['np'], gt=et['ng']), temporal_extra=dict(mTIoP=round(float(np.mean(tp_)) if tp_ else 0., 6), mTIoG=round(float(np.mean(tg_)), 6)), invalid_json=invalid, accuracy=round(sum(V.get(q, False) for q in G) / len(G), 6), n_correct=sum(V.get(q, False) for q in G), temporal=dict(mTIoU=round(float(np.mean(tm)), 6), F1_30=GE.f1x(ftp, fnp, fng), matched=ftp, pred=fnp, gt=fng),
                                   spatial={str(t): GE.summary(C[t]) for t in C}, spatial_correct_only={str(t): GE.summary(CC[t]) for t in CC}, subsets={k: {str(t): GE.summary(v[t]) for t in v} for k, v in SUB.items()}, relation=rel, per_question=per_q)
        print(name, res['models'][name]['accuracy'], res['models'][name]['temporal'], {k: res['models'][name]['spatial']['0.3'][k] for k in ('L1_F1', 'L2_F1', 'L3_F1', 'L3t_F1', 'cond_role', 'cond_assoc')}, {k: rel[k] for k in ('pairs', 'covered', 'existence_errors', 'type_errors', 'macroF1_end_to_end')}, flush=True)
    json.dump(res, open(out, 'x'), indent=1)
if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Score predictions in the common JSON output format (see the module docstring).')
    ap.add_argument('out', help='output json (must not exist)')
    ap.add_argument('--runs', default=None, help='JSON {name: [preds dir, judge dir, judge cond]} (default: $G1_RUNS)')
    ap.add_argument('--runs_root', default='', help='directory the run paths are relative to (default: paths as given)')
    ap.add_argument('--hf_eval', default=None, help='Hugging Face eval.jsonl: GT, relations and question set from it (no GT files needed)')
    ap.add_argument('--all_questions', action='store_true', help='with --hf_eval: score all questions of the file instead of the gold ones')
    ap.add_argument('--questions', default=None, help='JSON list of question ids (default: the gold questions of --hf_eval, else $G1_VAL, else eval_question_ids)')
    ap.add_argument('--gt_dir', default=None, help='per-question token-level GT dir (default: $G1_GD, else eval_token_gt_dir)')
    ap.add_argument('--labels', default=None, help='label json template with {} for the question id (default: $G1_LABS, else <eval_labels_dir>/{}.json)')
    ap.add_argument('--relation_rows', default=None, help='jsonl rows with <relation> tags, read only without G1_RELSRC=label (default: eval_relation_rows)')
    a = ap.parse_args()
    RUNS = json.loads(a.runs or os.environ.get('G1_RUNS') or '{}')
    if not RUNS: sys.exit('no runs: pass --runs or set G1_RUNS')
    B = os.path.join(a.runs_root, '') if a.runs_root else ''
    if a.hf_eval:   # GT from the released file: per-question files, labels and relation rows are not read
        HF = hf_gt.load(a.hf_eval)
        VAL = json.load(open(a.questions)) if a.questions else hf_gt.question_ids(HF, gold_only=not a.all_questions)
    else:
        VAL = json.load(open(a.questions or os.environ.get('G1_VAL') or path('eval_question_ids')))
        GD = os.path.join(a.gt_dir or os.environ.get('G1_GD') or path('eval_token_gt_dir'), '')
        LAB = a.labels or os.environ.get('G1_LABS') or path('eval_labels_dir', '{}.json')
        S2 = a.relation_rows or (None if os.environ.get('G1_RELSRC') == 'label' else path('eval_relation_rows'))
    main(a.out)
