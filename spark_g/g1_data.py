"""Training items: Stage G rows (stage_g.load_rows) + the per-question action-set GT (<gt_dir>/<qid>.json, version
action_set_v3j_token). Removed events are dropped, ids renumbered via old_id; only relation edges between remaining events stay, no transitive edge is made. Questions removed by the GT rule are skipped and counted."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_g as SG
def load_items(qids, gt_dir):
    keep = [q for q in qids if os.path.exists(os.path.join(gt_dir, q + '.json'))]; base = SG.load_rows(keep); out = []
    for q, it in zip(keep, base):
        g = json.load(open(os.path.join(gt_dir, q + '.json'))); old = {e['old_id']: e['id'] for e in g['events']}
        rel = {(old[a], old[b]): y for (a, b), y in it['rel'].items() if a in old and b in old}
        out.append(dict(r=it['r'], events=g['events'], rel=rel, lab=aux_label(it['lab'], g), n_removed_events=len(it['events']) - len(g['events'])))
    return out, len(qids) - len(keep)
def aux_label(lab, g):
    """FullTraceAux label of the new GT, for joint fine-tuning only: relevance from the kept intervals, patch supervision from the action members at their interaction tokens (weight 1/|tokens| per action)"""
    pts = lab['patch_ts']; sup = {}
    for e in g['events']:
        for x in e['actions']:
            for k in x['tokens']:
                s = sup.setdefault(k, dict(token=k, roles=dict(hand=[], tool=[], target=[]), interactions=[], weight=0., ignore={}, frames=[x['frames'][str(k)]]))
                s['weight'] += 1. / max(len(x['tokens']), 1)
                for r in ('hand', 'tool', 'target'):
                    for m in x[r]:
                        b = x['boxes'][str(k)].get(m)
                        if b is not None and b not in s['roles'][r]: s['roles'][r].append(b)
    return dict(lab, intervals=[[e['start'], e['end']] for e in g['events']], relevance=[int(any(e['start'] - 1e-6 <= t <= e['end'] + 1e-6 for e in g['events'])) for t in pts], supervised=[], supervised_valid=[sup[k] for k in sorted(sup)], gt_interactions=[])
