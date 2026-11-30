"""Ground truth of the scorers from the Hugging Face eval.jsonl (data_pipeline/release/build_hf_jsonl.py), so that
g1_rescore_gemini.py / g1_rescore_native.py (--hf_eval) and gemini_box_order.py run without the per-question GT files.

From a row, exactly as in the per-question token-level GT:
  token grid   the input tokens of the label: the 4 fps frame pairs of src.data.video.context_frames(video.num_frames,
               video.fps, 4.0) (a trailing single frame is a token of its own), the first video.num_tokens of them, each
               [frame_a, frame_b, time_a, time_b] with time = frame / fps (frame_b / time_b null for a single frame)
  events       grounding.events in their stored order (E1, E2, ...; chronological)
  actions      grounding.interactions of each event in order: members per role (participants), boxes {token: {track: box}}
               (each participant box sits at a frame of one token), support tokens recomputed from these boxes with the rule
               of the label builder (data_pipeline/stage4_interactions/g1_gt.py): a token supports the interaction when, at its
               box frame, a target box overlaps (positive intersection area) the box of a hand or tool of the interaction that
               is another track. The builder keeps, for such a token, the boxes of a frame where the overlap holds, so the
               recomputation is exact.
  relations    grounding.dependencies of type causes / enables in their stored direction (the human-verified relations of the
               gold questions, i.e. the scorers' G1_RELSRC=label source)

  rows = load('eval.jsonl')                 # {question_id: row}, file order
  ids = question_ids(rows)                  # the gold questions (meta_info.is_gold); question_ids(rows, gold_only=False): all
  g = token_gt(rows[q])                     # {question_id, fps, tokens, events: [{id, start, end, description, actions}]}
  rel = relations(rows[q])                  # {(i, j): 0 none / 1 causes / 2 enables} for event indices i < j
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))  # repo root
from src.data.video import context_frames  # noqa: E402

CONTEXT_FPS = 4.0   # the input rate of the label grid (and of the models)
ROLES = ('hand', 'tool', 'target')
REL = {'causes': 1, 'enables': 2}


def load(path):
    """{question_id: row} of an eval.jsonl, in file order"""
    rows = {}
    with open(path) as f:
        for l in f:
            if l.strip():
                r = json.loads(l)
                rows[r['question_id']] = r
    return rows


def question_ids(rows, gold_only=True):
    """question ids in file order: the gold-labeled questions (the paper's evaluation set) or all"""
    return [q for q, r in rows.items() if not gold_only or r['meta_info']['is_gold']]


def token_grid(video):
    """[[frame_a, frame_b, time_a, time_b], ...]: the first num_tokens frame pairs of the 4 fps context frames"""
    fps = video['fps']
    fr = context_frames(video['num_frames'], fps, CONTEXT_FPS)
    have = set(fr)
    grid = [[p, p + 1, p / fps, (p + 1) / fps] if p + 1 in have else [p, None, p / fps, None] for p in sorted({f // 2 * 2 for f in fr})]
    return grid[:video['num_tokens']]


def ov(a, b):
    """g1_gt.ov (copied: importing g1_gt reads its pipeline config): the two boxes intersect with a positive area"""
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])) > 0


def token_gt(row):
    """the scorers' per-question token-level GT of one eval.jsonl row"""
    grid = token_grid(row['video'])
    tok_of = {int(f): k for k, t in enumerate(grid) for f in t[:2] if f is not None}
    acts = {e['event_id']: [] for e in row['grounding']['events']}
    for it in row['grounding']['interactions']:
        a = dict(text=it['description'], hand=[], tool=[], target=[], tokens=[], boxes={}, frames={})
        at = collections.defaultdict(dict)                  # box frame -> {track: box}
        for p in it['participants']:
            a[p['role']].append(p['track_id'])
            for b in p['boxes']:
                f = int(b['frame'])
                k = tok_of[f]
                a['boxes'].setdefault(k, {})[p['track_id']] = list(b['bbox'])
                a['frames'][k] = f
                at[f][p['track_id']] = list(b['bbox'])
        ht = a['hand'] + a['tool']
        a['tokens'] = sorted({tok_of[f] for f, bx in at.items()
                              if any(x in bx and y in bx and ov(bx[x], bx[y]) for x in a['target'] for y in ht if y != x)})
        a['boxes'] = {str(k): a['boxes'][k] for k in sorted(a['boxes'])}
        a['frames'] = {str(k): a['frames'][k] for k in sorted(a['frames'])}
        acts[it['event_id']].append(a)
    events = [dict(id=e['event_id'], start=e['start'], end=e['end'], description=e['description'], actions=acts[e['event_id']])
              for e in row['grounding']['events']]
    return dict(question_id=row['question_id'], fps=row['video']['fps'], tokens=grid, events=events)


def relations(row):
    """{(i, j): 0 / 1 causes / 2 enables} over event index pairs i < j: a causes / enables dependency from event i to event j"""
    ids = [e['event_id'] for e in row['grounding']['events']]
    dep = {(d['source'], d['target']): REL[d['type']] for d in row['grounding']['dependencies'] if d['type'] in REL}
    return {(i, j): dep.get((ids[i], ids[j]), 0) for i in range(len(ids)) for j in range(i + 1, len(ids))}
