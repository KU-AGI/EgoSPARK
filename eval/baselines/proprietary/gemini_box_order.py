"""Decide Gemini's box coordinate order from its own outputs (no GT trick in the final scores: one global order for the run, chosen
by agreement with the annotated boxes near the predicted time, then applied to every box). Writes converted preds ([x_min, y_min, x_max, y_max]).
  python gemini_box_order.py <preds dir (preds_*.jsonl)> <new out dir> [<eval.jsonl>]
GT: the Hugging Face eval.jsonl when given (eval/scoring/hf_gt.py); otherwise the per-question files as for
eval/scoring/g1_rescore_gemini.py: $G1_GD (else eval_token_gt_dir) and $G1_LABS (else <eval_labels_dir>/{}.json)."""
import json, os, sys, glob
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')))  # repo root
from egospark_paths import path, REPO
src, dst = sys.argv[1:3]
HF = None
if len(sys.argv) > 3:   # GT from the Hugging Face eval.jsonl
    sys.path.insert(0, os.path.join(REPO, 'eval', 'scoring')); import hf_gt; HF = hf_gt.load(sys.argv[3])
else:
    GD = os.path.join(os.environ.get('G1_GD') or path('eval_token_gt_dir'), ''); LAB = os.environ.get('G1_LABS') or path('eval_labels_dir', '{}.json')
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - ix*iy
    return ix*iy/u if u > 0 else 0
sw = lambda b: [b[1], b[0], b[3], b[2]]
R = [json.loads(l) for f in sorted(glob.glob(src + '/preds_*.jsonl')) for l in open(f)]
st = {'xyxy': [], 'yxyx': []}; bad = 0; inval = {'xyxy': 0, 'yxyx': 0}
for r in R:
    try: o = json.loads(r['reply'])
    except Exception: bad += 1; continue
    q = r['question_id']
    if HF is not None:
        if q not in HF: continue
        g = hf_gt.token_gt(HF[q]); pts = g['tokens']   # the label's token grid, rebuilt from video.num_frames / fps / num_tokens
    else:
        if not os.path.exists(GD + q + '.json'): continue
        g = json.load(open(GD + q + '.json')); pts = json.load(open(LAB.format(q)))['tokens']
    pt = [(t[2] + (t[3] if t[3] is not None else t[2])) / 2 for t in pts]
    gtb = [(int(tok), b) for e in g['events'] for a in e['actions'] for tok, bx in a['boxes'].items() for b in bx.values()]
    for gi in o.get('grounding', []):
        for it in gi.get('interactions', []):
            if not isinstance(it.get('t'), (int, float)): continue
            tau = min(range(len(pt)), key=lambda k: abs(pt[k] - it['t'])); near = [gb for tk, gb in gtb if abs(tk - tau) <= 1]
            for b in it.get('boxes', []):
                bb = b.get('box')
                if not (isinstance(bb, list) and len(bb) == 4): continue
                for k, f in (('xyxy', lambda x: x), ('yxyx', sw)):
                    c = f(bb); inval[k] += not (c[0] <= c[2] and c[1] <= c[3])
                    st[k].append(max([iou(c, gb) for gb in near] or [0]))
summ = {k: dict(n=len(v), mean_best_iou=round(sum(v) / max(len(v), 1), 4), hit30=sum(x >= .3 for x in v), invalid_boxes=inval[k]) for k, v in st.items()}
order = max(summ, key=lambda k: summ[k]['hit30']); print(json.dumps(dict(replies=len(R), unparsable=bad, summary=summ, chosen=order)))
os.makedirs(dst, exist_ok=False)
with open(dst + '/preds_0.jsonl', 'w') as fo:
    for r in R:
        try: o = json.loads(r['reply'])
        except Exception: fo.write(json.dumps(r) + '\n'); continue
        if order == 'yxyx':
            for gi in o.get('grounding', []):
                for it in gi.get('interactions', []):
                    for b in it.get('boxes', []):
                        if isinstance(b.get('box'), list) and len(b['box']) == 4: b['box'] = sw(b['box'])
        r = dict(r, reply=json.dumps(o), box_order_converted_from=order); fo.write(json.dumps(r) + '\n')
json.dump(dict(summ, chosen=order), open(dst + '/box_order.json', 'w'), indent=1)
