"""Answering inference: a trained answering module answers the evaluation questions from the grounder's predicted evidence.
Arms: bn (the SPARK-G answering module: evidence bottleneck, LoRA_A from a bn_train.py checkpoint, --bn_arm full, sys bn), op1 / v
(one-pass format and its video-only control; they need op_model.py, which is not part of this release).
Inputs: --rows (the evaluation questions, jsonl or json list, e.g. <test_gt_root>/test_questions.json; stage_g.read_rows),
--qids (json list of ids, or records with question_id such as the Hugging Face eval.jsonl),
--pred (grounder predictions {qid: {evidence, actions, relations}}, g2b_infer.py --stage full output), --g1 (grounder checkpoint;
--g1_kind g2b for SPARK-G), --ckpt (answering-module checkpoint).
Conditions: pred (own predicted evidence; the paper setting), preddonor<k> (matched donor question's predicted evidence: other video,
nearest number of predicted events, then nearest total predicted duration, k-th candidate), noev (no evidence), oracle (ground-truth
evidence from --gt_dir / --labels; defaults: configs/paths.yaml keys eval_token_gt_dir, eval_labels_dir).
Independent shards (RANK / WORLD_SIZE env, one process per GPU); writes <out>/part_<cond>_<rank>.json; --merge joins them into
<out>/answers_<cond>.json (list of {q, pred, gt, cond, donor}).
python test_answer_eval.py <out> --arm bn --bn_arm full --ckpt c --g1 g --g1_kind g2b --rows r --pred p --qids q --conds pred
python test_answer_eval.py <out> --merge --conds pred"""
import argparse, json, os, sys, glob
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))  # repo root
from egospark_paths import path  # noqa: E402
RK, WS = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
EMPTY = dict(evidence=[], actions=[], relations=[])


def donor_index(Q, P, R):
    feat = {q: (len(P[q].get('evidence') or []), sum(max(float(e['end']) - float(e['start']), 0) for e in P[q].get('evidence') or [])) for q in Q}
    out = {}
    for q in Q:
        c = sorted((x for x in Q if R[x]['video'] != R[q]['video']), key=lambda x: (abs(feat[x][0] - feat[q][0]), abs(feat[x][1] - feat[q][1]), x))
        out[q] = c[:3]
    return out


def main(a):
    if a.merge:
        for c in a.conds:
            parts = sorted(glob.glob(os.path.join(a.out, 'part_%s_*.json' % c)))
            allr = [y for f in parts for y in json.load(open(f))]
            json.dump(allr, open(os.path.join(a.out, 'answers_%s.json' % c), 'x'), indent=0); print(c, len(allr), 'from', len(parts), 'parts')
        return
    os.makedirs(a.out, exist_ok=True)
    import stage_g as SG
    Q = sorted(SG.read_qids(a.qids)); R = {r['question_id']: r for r in SG.read_rows(a.rows, set(Q))}
    P = json.load(open(a.pred)); DN = donor_index(Q, P, R)
    C = torch.load(a.ckpt, map_location='cpu')
    if a.arm == 'bn':
        import bn_model as BM
        from bn_train import pred_S
        m = BM.BN(a.g1, arm=a.bn_arm, sys_prompt='bn', grounder_kind=a.g1_kind); named = dict(m.G.lm.named_parameters())
        with torch.no_grad():
            for n, v in C['lora'].items(): named[n].data.copy_(v.to(named[n].device, named[n].dtype))
        m.lm.eval()
        import ec_model as EM
        def gt_S(q):   # oracle condition: the ground-truth evidence of the question, in the same structure
            gt_dir = a.gt_dir or path('eval_token_gt_dir'); labels = a.labels or os.path.join(path('eval_labels_dir'), '{}.json')
            g = json.load(open(os.path.join(gt_dir, q + '.json'))); lab = json.load(open(labels.format(q)))
            ts = [(t[2] + (t[3] if t[3] is not None else t[2])) / 2 for t in lab['tokens']]; old = {e['old_id']: e['id'] for e in g['events']}
            rel = {(old[x], old[z]): (1 if y == 'causes' else 2) for x, y, z in lab.get('relations') or [] if y in ('causes', 'enables') and x in old and z in old}
            return EM.structure_from_gt(g['events'], rel, ts), [str(e.get('description', '')) for e in g['events']]
        def answer(r, pr):
            if pr == 'GT': S, d = gt_S(r['question_id'])
            else: S, d = pred_S(pr)
            m.set_input(r, S, d, 'oracle'); return m.answer(r, None, 'intact')[0]
    else:
        import op_model as OM
        op = OM.OP(a.g1); named = dict(op.lm.named_parameters())
        with torch.no_grad():
            for n, v in C['theta_a'].items(): named[n].data.copy_(v.to(named[n].device, named[n].dtype))
        op.lm.eval()
        def answer(r, pr): return op.answer(r, pr)
    for c in a.conds:
        res = []
        for q in Q[RK::WS]:
            r = R[q]
            if c == 'noev': pr = EMPTY
            elif c == 'oracle': pr = 'GT'
            elif c.startswith('preddonor'): pr = P[DN[q][int(c[9:])]]
            else: pr = P[q]
            try: ans = answer(r, pr)
            except Exception as ex: ans = ''; print('error', q, str(ex)[:200], flush=True)
            res.append(dict(q=q, pred=ans, gt=r['gt_answer'], cond=c, donor=DN[q][int(c[9:])] if c.startswith('preddonor') else None))
        json.dump(res, open(os.path.join(a.out, 'part_%s_%d.json' % (c, RK)), 'w')); print('done', c, RK, len(res), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--arm', choices=('bn', 'op1', 'v')); p.add_argument('--ckpt'); p.add_argument('--g1'); p.add_argument('--g1_kind', default='g1', choices=['g1', 'g2b'])
    p.add_argument('--rows'); p.add_argument('--pred'); p.add_argument('--qids'); p.add_argument('--conds', nargs='+', default=['pred']); p.add_argument('--merge', action='store_true'); p.add_argument('--bn_arm', default='full', choices=('full', 'nodep', 'nocrop', 'evonly'))   # evidence-component ablation arms (each with its own trained answering module)
    p.add_argument('--gt_dir', default=None, help='oracle condition: per-question GT evidence dir (default: paths key eval_token_gt_dir)')
    p.add_argument('--labels', default=None, help="oracle condition: label file pattern with '{}' for the question id (default: <eval_labels_dir>/{}.json)")
    main(p.parse_args())
