"""Which neighbouring segments are one action split over several segments? An LLM judge
(Qwen3.6-27B on the vLLM servers, text only, thinking off, temperature 0) reads the
captions of two consecutive segments and labels the pair.

Two input sources (--source):
  final   (default) the captions of the caption-first run (<final_dir>/<video>_final.json; human-verified
          for the evaluation split, default <test_gt_root>/segment_captions/final): every two consecutive
          segments of every video. A pair where either caption is the no-interaction
          sentence is labelled none without a request.
  causal  the earlier behaviour: every two consecutive Relevant Events of a question with
          >= 2 of them in the question causal graphs (<causal_dir>/<video>_qa_causal_graph.json,
          default: config key qa_causal_graph_dir). The judge first lists each caption's action units, [action, object] pairs
(one base verb per manipulation, the object's track ID; merely holding an object while
doing something else is not a unit, and is dropped here too), then compares the two unit
sets U_A, U_B (a caption with no unit, no interaction described, gives none):

  same_action  U_A == U_B
  contains     one is a proper subset of the other (same actions on fewer objects, or the
               same objects with fewer actions); "container" is the caption with more
  overlap      they share a unit but neither contains the other (a boundary through an
               action: A ends with what B starts with, each with units of its own)
  none         no unit shared (different actions on the same object, the same action on
               different objects, successive steps toward a common goal)

The label used (--label_source) is by default the one the extracted units imply
(rule_label), computed here; the judge's own label is kept next to it, with whether the
two agree. Captions are given with their track IDs.

Only adjacent pairs (gap <= --adjacent_tol; the segments share their boundary) are judged
and may be merged; --include_separated judges the others too (a same_action pair far apart
is an action done twice, not a split), never merging them.

A segment pair shared by several questions of a video is judged once. Replies are cached
(--cache, keyed on model, prompt and both captions); an unusable reply is retried, then
recorded as a judge error. --repair_json (default off): a reply whose JSON does not parse is
first bracket-repaired (repair_json) and kept when the repaired object passes the same checks
(units_a / units_b, label, container); such a result records parse_note 'repaired'.

Output (--json):
  final:  default <final_dir>/../../caption_merge/caption_merge.json. settings, summary, pairs
          (one per consecutive segment pair: captions, label, container, units, reason),
          videos (per video: segments, pair labels, merge groups = chains of segments whose
          pairs carry a label in --merge_labels, with each group's interval and captions).
  causal: default <work_dir>/caption_merge_causal/caption_merge.json. summary also by GT
          relation and question type; questions instead of videos.

Usage:
    python caption_merge_judge.py                                   # all videos, all servers
    python caption_merge_judge.py --videos V1 V2 --json /path/to/x.json   # some videos
    python caption_merge_judge.py --final_dir F --json M.json --base_urls http://localhost:8004/v1   # as run_train_gt.py
    python caption_merge_judge.py --dry_run                         # count the pairs, print one request
    python caption_merge_judge.py --source causal                   # the earlier GT-event pairs
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys
import threading
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))  # repo root
from egospark_paths import path as config_path, REPO  # noqa: E402
sys.path.insert(0, os.path.join(REPO, 'data_pipeline', 'inference'))
from utils import extract_json  # noqa: E402
sys.path.insert(0, os.path.join(REPO, 'data_pipeline', 'stage3_key_events'))
from openai_compat import post_chat, server_up  # noqa: E402  (--model gpt-...: the OpenAI API)

from common import dump_json  # noqa: E402  (data_pipeline/inference/common.py)

NO_INTERACTION = 'No hand-object interaction is observable in this segment.'
LABELS = ('same_action', 'contains', 'overlap', 'none')

CAPTION_MERGE_SYSTEM_PROMPT = """You are an expert annotator of egocentric video actions.

You receive the captions of two consecutive segments, A and B, from the same egocentric video, in chronological order. Decide how the actions of the two segments relate, so that segments split from one action can be found.

Track IDs: hands and objects in the captions may carry track IDs in parentheses right after their name, such as "the hand (H_001)" or "the metal spoon (O_006)". The same ID in A and B is the same physical hand or object; different IDs are different entities, even when the names are similar. An object without an ID is identified by its name.

Step 1. List the action units of each caption.
- An action unit is one [action, object] pair: an action the hands perform and the object it is applied to.
- Action: one base verb per manipulation, such as reach, grasp, pick_up, lift, place, open, close, pour, rinse, scrub, cut, stir, wipe, push, turn_on. Use the same verb for the same manipulation in A and B, whatever the wording ("pulls the door open" and "opens the door" are both open; "pushes the door closed" and "closes the door" are both close). Different manipulations get different verbs (rinse and scrub are different).
- Object: the track ID of the object the action is applied to, or a short name when it has no ID. An action applied to several objects gives one unit per object ("rinse the bowl (O_007) and the spoon (O_006)" gives [rinse, O_007] and [rinse, O_006]). Places, containers the action happens in, and tools are not the object (in "scrub the spoon (O_006) inside the bowl (O_007)" the object is O_006).
- Do not list merely holding, steadying, or supporting an object while another action is done; list holding only when it is the only thing the caption describes.
- List the units of each caption in the order they happen.

Step 2. Compare the two unit sets, U_A and U_B. Two units are the same when both the action and the object are the same.
- "same_action": U_A and U_B are equal.
- "contains": one set is a proper subset of the other: every unit of one caption is also in the other, which has more. This covers the same actions on fewer objects (A rinses the spoon, B rinses the bowl and the spoon) and the same objects with fewer actions (A grasps the handle, B grasps the handle and opens the door). Set "container" to the caption with the larger set: "A" or "B".
- "overlap": U_A and U_B share at least one unit, but neither contains the other: each caption also has units of its own. This is a boundary cutting through an action, usually the last unit of A being the first unit of B.
- "none": U_A and U_B share no unit. This includes different actions on the same object (open and then close a door), the same action on different objects, and different successive steps toward a common goal.

Examples (illustrative, not from the data):

A: The left hand (H_001) grasps the drawer handle (O_004) and pulls the drawer (O_004) open.
B: The left hand (H_001) pulls the drawer (O_004) open until it stops.
{"units_a": [["grasp", "O_004"], ["open", "O_004"]], "units_b": [["open", "O_004"]], "reason": "B's only unit, opening the drawer, is also in A.", "label": "contains", "container": "A"}

A: The right hand (H_002) stirs the soup in the pot (O_001) with a wooden spoon (O_003).
B: The left hand (H_001) holds the pot (O_001) while the right hand (H_002) keeps stirring the soup in the pot (O_001).
{"units_a": [["stir", "O_001"]], "units_b": [["stir", "O_001"]], "reason": "Both are stirring the soup in the same pot; holding the pot is not a unit.", "label": "same_action", "container": null}

A: The hands (H_001, H_002) rinse the cup (O_009) under the faucet.
B: The hands (H_001, H_002) rinse the cup (O_009) and the plate (O_010) under the faucet.
{"units_a": [["rinse", "O_009"]], "units_b": [["rinse", "O_009"], ["rinse", "O_010"]], "reason": "Rinsing the cup is in both; B also rinses the plate.", "label": "contains", "container": "B"}

A: The right hand (H_002) reaches for the cabinet handle (O_010) and grasps it.
B: The right hand (H_002) grasps the cabinet handle (O_010) and pulls the cabinet door (O_010) open.
{"units_a": [["reach", "O_010"], ["grasp", "O_010"]], "units_b": [["grasp", "O_010"], ["open", "O_010"]], "reason": "Grasping the handle ends A and starts B; each also has a unit of its own.", "label": "overlap", "container": null}

A: The right hand (H_002) closes the cupboard door (O_002).
B: The right hand (H_002) takes a plate (O_005) out of the cupboard while the left hand (H_001) closes the cupboard door (O_002).
{"units_a": [["close", "O_002"]], "units_b": [["take_out", "O_005"], ["close", "O_002"]], "reason": "Closing the cupboard door is in both; B also takes out the plate.", "label": "contains", "container": "B"}

A: The left hand (H_001) holds the bowl (O_007) while the right hand (H_002) rinses the spoon (O_006).
B: The left hand (H_001) holds the bowl (O_007) while the right hand (H_002) scrubs the spoon (O_006).
{"units_a": [["rinse", "O_006"]], "units_b": [["scrub", "O_006"]], "reason": "Rinsing and scrubbing the spoon are different actions; holding the bowl is not a unit.", "label": "none", "container": null}

A: The left hand (H_001) opens the fridge door (O_007).
B: The left hand (H_001) closes the fridge door (O_007).
{"units_a": [["open", "O_007"]], "units_b": [["close", "O_007"]], "reason": "Opening and closing the same door share no unit.", "label": "none", "container": null}

A: The right hand (H_002) picks up the kettle (O_003).
B: The right hand (H_002) pours water from the kettle (O_003) into the mug (O_011).
{"units_a": [["pick_up", "O_003"]], "units_b": [["pour", "O_003"]], "reason": "Picking up and pouring are different actions, so no unit is shared.", "label": "none", "container": null}

Return ONLY one valid JSON object with exactly five keys, in this order: "units_a" and "units_b" (lists of [action, object] pairs, in order), "reason" (one short sentence), "label" ("same_action", "contains", "overlap" or "none"), and "container" ("A" or "B" when the label is "contains", otherwise null).
Do not include additional keys, Markdown formatting, or any text outside the JSON object."""

PROMPT_TAG = hashlib.sha1(CAPTION_MERGE_SYSTEM_PROMPT.encode()).hexdigest()[:12]


def user_message(a, b):
    return 'A: {}\nB: {}'.format(a, b)


def units_of(value):
    """[[action, object], ...] -> list of normalised (action, object) tuples, or None"""
    if not isinstance(value, list):
        return None
    out = []
    for u in value:
        if not (isinstance(u, (list, tuple)) and len(u) == 2):
            return None
        a, o = (re.sub(r'\s+', '_', str(x).strip().lower()) for x in u)
        if not a or not o:
            return None
        out.append((a, o.upper() if re.fullmatch(r'[ho]_\d+', o) else o))
    return out


PASSIVE = {'hold', 'steady', 'support', 'rest', 'keep', 'keep_holding', 'stand', 'idle'}


def active(units):
    """the units without passive holding / resting, unless that is all the caption has"""
    act = [u for u in units if u[0] not in PASSIVE]
    return act if act else list(units)


def rule_label(ua, ub):
    """the label the unit sets imply -> (label, container). A caption with no unit (no
    interaction described) relates to nothing: none."""
    a, b = set(active(ua)), set(active(ub))
    if not a or not b:
        return 'none', None
    if a == b:
        return 'same_action', None
    if a < b:
        return 'contains', 'B'
    if b < a:
        return 'contains', 'A'
    return ('overlap', None) if a & b else ('none', None)


def repair_json(text):
    """-> dict or None. Bracket repair of a reply that does not parse (--repair_json): a key
    ("name":) met inside a list closes the open lists first ('"units_a": [["clean", "floor"],
    "units_b": ...' -> '..."floor"]], "units_b": ...'), a closer of the wrong kind closes the
    lists before it, and a cut-off reply gets its open string and brackets closed. Nothing
    is invented: a key the reply never wrote stays missing and parse_reply rejects it."""
    body = re.sub(r'<think>.*?</think>', '', text or '', flags=re.S)
    start = body.find('{')
    if start < 0:
        return None
    s, out, stack, in_str, esc, j = body[start:], '', [], False, False, 0
    while j < len(s):
        c = s[j]
        if in_str:
            out += c
            if esc:
                esc = False
            elif c == '\\':
                esc = True
            elif c == '"':
                in_str = False
            j += 1
            continue
        if c == '"':
            key = re.match(r'"(?:[^"\\]|\\.)*"\s*:', s[j:])
            if key and stack and stack[-1] == '[':
                out = out.rstrip()
                comma = out.endswith(',')
                out = out.rstrip(',')
                while stack and stack[-1] == '[':
                    out += ']'
                    stack.pop()
                out += ', ' if comma else ''
            in_str = True
            out += c
        elif c in '{[':
            stack.append(c)
            out += c
        elif c in '}]':
            want = '{' if c == '}' else '['
            while stack and stack[-1] != want and stack[-1] == '[':
                out += ']'
                stack.pop()
            if stack and stack[-1] == want:
                stack.pop()
                out += c
            if not stack:
                break
        else:
            out += c
        j += 1
    if in_str:
        out += '"'
    out = out.rstrip().rstrip(',')
    out += ''.join('}' if b == '{' else ']' for b in reversed(stack))
    try:
        obj = json.loads(out)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def parse_reply(text, repair=False):
    """-> (result, None) or (None, why). result: the judge's label and units, and the label
    the units imply by rule_label. repair (--repair_json): when the JSON does not parse, try
    repair_json; the repaired object goes through the same checks."""
    obj, note = extract_json(text)
    repaired = False
    if obj is None and repair:
        obj = repair_json(text)
        repaired = obj is not None
    if obj is None:
        return None, note
    ua, ub = units_of(obj.get('units_a')), units_of(obj.get('units_b'))
    if ua is None or ub is None:
        return None, 'units_a / units_b not a list of [action, object] pairs'
    label = str(obj.get('label', '')).strip().lower()
    if label not in LABELS:
        return None, 'label {!r}'.format(obj.get('label'))
    container = obj.get('container')
    container = str(container).strip().upper() if container not in (None, '', 'null') else None
    if label == 'contains' and container not in ('A', 'B'):
        return None, 'contains without container A / B ({!r})'.format(obj.get('container'))
    rule, rule_container = rule_label(ua, ub)
    result = {'judge_label': label, 'judge_container': container if label == 'contains' else None,
              'units_a': [list(u) for u in ua], 'units_b': [list(u) for u in ub],
              'rule_label': rule, 'rule_container': rule_container,
              'reason': str(obj.get('reason', ''))}
    if repaired:
        result['parse_note'] = 'repaired'
    return result, None


def collect(args):
    """-> (pairs keyed by (video, seg_a, seg_b), questions). Consecutive Relevant Events of
    every question with >= 2 of them, chronological."""
    pairs, questions = OrderedDict(), OrderedDict()
    for path in sorted(glob.glob(os.path.join(args.causal_dir, '*_qa_causal_graph.json'))):
        with open(path) as f:
            graph = json.load(f)
        for qa in graph['results']:
            ev = sorted(qa.get('relevant_events') or [], key=lambda e: (e['start_sec'], e['end_sec']))
            if len(ev) < 2:
                continue
            rel = {(d['source'], d['target']): d['relation'] for d in qa.get('direct_event_dependencies') or []}
            qpairs = []
            for a, b in zip(ev, ev[1:]):
                key = (graph['video'], a['segment_id'], b['segment_id'])
                gap = round(b['start_sec'] - a['end_sec'], 3)
                if gap > args.adjacent_tol and not args.include_separated:
                    qpairs.append(None)                # not judged, never merged
                    continue
                relation = rel.get((a['segment_number'], b['segment_number'])) or \
                    rel.get((b['segment_number'], a['segment_number']))
                p = pairs.setdefault(key, OrderedDict([
                    ('video', graph['video']), ('segments', [a['segment_id'], b['segment_id']]),
                    ('intervals_sec', [[a['start_sec'], a['end_sec']], [b['start_sec'], b['end_sec']]]),
                    ('gap_sec', gap), ('adjacent', gap <= args.adjacent_tol),
                    ('caption_a', a['caption']), ('caption_b', b['caption']), ('questions', [])]))
                p['questions'].append({'question_id': qa['question_id'], 'type': qa['type'], 'relation': relation})
                qpairs.append(key)
            questions[qa['question_id']] = {'type': qa['type'], 'video': graph['video'],
                                            'events': [e['segment_id'] for e in ev], 'pairs': qpairs}
    return pairs, questions


def collect_final(args):
    """-> (pairs keyed by (video, seg_a, seg_b), videos). Every two consecutive segments of a
    video, from the verified captions."""
    pairs, videos = OrderedDict(), OrderedDict()
    paths = sorted(glob.glob(os.path.join(args.final_dir, '*_final.json')))
    if args.videos:
        paths = [p for p in paths if os.path.basename(p)[:-len('_final.json')] in set(args.videos)]
    for path in paths:
        with open(path) as f:
            d = json.load(f)
        segs = sorted(d['segments'], key=lambda s: (s['start_sec'], s['end_sec']))
        vpairs = []
        for a, b in zip(segs, segs[1:]):
            key = (d['video'], a['segment_id'], b['segment_id'])
            gap = round(b['start_sec'] - a['end_sec'], 3)
            if gap > args.adjacent_tol and not args.include_separated:
                vpairs.append(None)
                continue
            pairs[key] = OrderedDict([
                ('video', d['video']), ('segments', [a['segment_id'], b['segment_id']]),
                ('intervals_sec', [[a['start_sec'], a['end_sec']], [b['start_sec'], b['end_sec']]]),
                ('gap_sec', gap), ('adjacent', gap <= args.adjacent_tol),
                ('caption_a', a['caption']), ('caption_b', b['caption']),
                ('roles_a', a.get('roles')), ('roles_b', b.get('roles'))])
            vpairs.append(key)
        videos[d['video']] = {'segments': segs, 'events': [s['segment_id'] for s in segs], 'pairs': vpairs}
    return pairs, videos


def no_interaction(pair):
    return any(c.strip() == NO_INTERACTION for c in (pair['caption_a'], pair['caption_b']))


class Cache:
    def __init__(self, path):
        self.path, self.lock, self.data = path, threading.Lock(), {}
        if path and os.path.isfile(path):
            with open(path) as f:
                for line in f:
                    if line.strip():
                        e = json.loads(line)
                        self.data[e['key']] = e['result']

    def get(self, key):
        return self.data.get(key)

    def put(self, key, result):
        with self.lock:
            self.data[key] = result
            if self.path:
                with open(self.path, 'a') as f:
                    f.write(json.dumps({'key': key, 'result': result}, ensure_ascii=False) + '\n')


def judge(pair, url, args):
    payload = {'model': args.model,
               'messages': [{'role': 'system', 'content': CAPTION_MERGE_SYSTEM_PROMPT},
                            {'role': 'user', 'content': user_message(pair['caption_a'], pair['caption_b'])}],
               'temperature': args.temperature, 'max_completion_tokens': args.max_tokens, 'seed': args.seed,
               'chat_template_kwargs': {'enable_thinking': False}}
    why = None
    for _ in range(args.retries + 1):
        body = post_chat(url, payload, retries=2, timeout=args.timeout)
        raw = body['choices'][0]['message']['content']
        result, why = parse_reply(raw, args.repair_json)
        if result:
            return dict(result, raw=raw, error=None)
    return {'judge_label': None, 'raw': raw, 'error': why}


def merge_groups(events, labels, adjacent):
    """chains of consecutive events joined by merge-labelled adjacent pairs"""
    groups = [[events[0]]]
    for k, ev in enumerate(events[1:]):
        if labels[k] and adjacent[k]:
            groups[-1].append(ev)
        else:
            groups.append([ev])
    return groups


def summarise(pairs, questions, merge_labels):
    rows = [p for p in pairs.values() if p.get('label')]

    def count(sub):
        c = Counter(p['label'] for p in sub)
        return OrderedDict([('n', len(sub))] + [(l, c[l]) for l in LABELS])
    by_rel = OrderedDict()
    for rel in ('causes', 'enables', None):
        sub = [p for p in rows if any(q['relation'] == rel for q in p['questions'])]
        by_rel[str(rel)] = count(sub)
    by_type = OrderedDict((t, count([p for p in rows if any(t in q['type'] for q in p['questions'])]))
                          for t in sorted({t for p in rows for q in p['questions'] for t in q['type']}))
    merged_q = [q for q in questions.values() if any(len(g) > 1 for g in q.get('merge_groups', []))]
    return OrderedDict([
        ('segment_pairs', len(pairs)), ('judged', len(rows)),
        ('judge_errors', sum(1 for p in pairs.values() if p.get('error'))),
        ('label_source', LABEL_SOURCE[0]),
        ('judge_rule_agreement', sum(bool(p.get('agree')) for p in rows)),
        ('judge_label_counts', dict(Counter(p['judge_label'] for p in rows))),
        ('rule_label_counts', dict(Counter(p['rule_label'] for p in rows))),
        ('all', count(rows)), ('adjacent', count([p for p in rows if p['adjacent']])),
        ('separated', count([p for p in rows if not p['adjacent']])),
        ('by_gt_relation', by_rel), ('by_question_type', by_type),
        ('merge_labels', list(merge_labels)),
        ('questions_with_a_merge', len(merged_q)), ('questions', len(questions)),
        ('events_before_merge', sum(len(q['events']) for q in questions.values())),
        ('events_after_merge', sum(len(q.get('merge_groups', q['events'])) for q in questions.values()))])


def summarise_final(pairs, videos, merge_labels):
    rows = [p for p in pairs.values() if p.get('label')]

    def count(sub):
        c = Counter(p['label'] for p in sub)
        return OrderedDict([('n', len(sub))] + [(l, c[l]) for l in LABELS])
    judged = [p for p in rows if not p.get('skipped')]
    return OrderedDict([
        ('videos', len(videos)), ('segment_pairs', len(pairs)), ('labelled', len(rows)),
        ('skipped_no_interaction', sum(1 for p in rows if p.get('skipped'))),
        ('judge_errors', sum(1 for p in pairs.values() if p.get('error'))),
        ('label_source', LABEL_SOURCE[0]),
        ('judge_rule_agreement', '{}/{}'.format(sum(bool(p.get('agree')) for p in judged), len(judged))),
        ('judge_label_counts', dict(Counter(p['judge_label'] for p in judged))),
        ('rule_label_counts', dict(Counter(p['rule_label'] for p in judged))),
        ('all', count(rows)), ('judged_only', count(judged)),
        ('merge_labels', list(merge_labels)),
        ('videos_with_a_merge', sum(1 for v in videos.values() if any(len(g['segments']) > 1 for g in v.get('merge_groups', [])))),
        ('segments_before_merge', sum(len(v['events']) for v in videos.values())),
        ('segments_after_merge', sum(len(v.get('merge_groups', v['events'])) for v in videos.values()))])


LABEL_SOURCE = ['rule']


def main(args):
    LABEL_SOURCE[0] = args.label_source
    if args.source == 'final':
        args.final_dir = args.final_dir or config_path('test_gt_root', 'segment_captions', 'final')
    else:
        args.causal_dir = args.causal_dir or config_path('qa_causal_graph_dir')
    final = args.source == 'final'
    if final:
        pairs, questions = collect_final(args)
        keys = list(pairs)[:args.limit] if args.limit else list(pairs)
        print('{} videos, {} consecutive segment pairs ({}), {} with a no-interaction caption (labelled none, not judged), judging {}'.format(
            len(questions), len(pairs), 'adjacent and separated' if args.include_separated
            else 'adjacent only, gap <= {} s'.format(args.adjacent_tol),
            sum(no_interaction(pairs[k]) for k in keys), sum(not no_interaction(pairs[k]) for k in keys)))
    else:
        pairs, questions = collect(args)
        keys = list(pairs)[:args.limit] if args.limit else list(pairs)
        n_all = sum(len(q['pairs']) for q in questions.values())
        print('{} questions with >= 2 events, {} consecutive pairs; {} distinct segment pairs to judge ({}), judging {}'.format(
            len(questions), n_all, len(pairs), 'adjacent and separated' if args.include_separated
            else 'adjacent only, gap <= {} s'.format(args.adjacent_tol), len(keys)))
    if args.dry_run:
        p = pairs[next((k for k in keys if not (final and no_interaction(pairs[k]))), keys[0])]
        print(json.dumps({'model': args.model, 'messages': [
            {'role': 'system', 'content': CAPTION_MERGE_SYSTEM_PROMPT},
            {'role': 'user', 'content': user_message(p['caption_a'], p['caption_b'])}]}, indent=2, ensure_ascii=False))
        return
    live = [u for u in args.base_urls if server_up(u, args.model)]
    if not live:
        sys.exit('no server up serving {} among {}'.format(args.model, args.base_urls))
    out_path = args.json or (os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(args.final_dir))),
                                          'caption_merge', 'caption_merge.json')   # <run>/caption_merge, next to <run>/segment_captions
                             if final else config_path('work_dir', 'caption_merge_causal', 'caption_merge.json'))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cache = Cache(args.cache or os.path.join(os.path.dirname(os.path.abspath(out_path)), 'caption_merge_cache.jsonl'))

    def run(i, key):
        p = pairs[key]
        if final and no_interaction(p):
            return key, {'judge_label': 'none', 'judge_container': None, 'rule_label': 'none', 'rule_container': None,
                         'units_a': [], 'units_b': [], 'reason': 'a caption describes no interaction',
                         'raw': None, 'error': None, 'skipped': True}, False
        ck = hashlib.sha1(json.dumps([args.model, PROMPT_TAG, p['caption_a'], p['caption_b']]).encode()).hexdigest()
        hit = cache.get(ck)
        if hit:
            return key, hit, True
        try:
            result = judge(p, live[i % len(live)], args)
        except Exception as e:                        # request failed after its retries
            return key, {'judge_label': None, 'raw': None, 'error': str(e)[:300]}, False
        if result['judge_label']:
            cache.put(ck, result)
        return key, result, False

    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run, i, k) for i, k in enumerate(keys)]
        for n, fut in enumerate(as_completed(futures), 1):
            key, result, cached = fut.result()
            ok = bool(result.get('judge_label'))
            if ok and not result.get('skipped'):       # re-derive from the units: rule changes need no new call
                result['rule_label'], result['rule_container'] = rule_label(
                    [tuple(u) for u in result['units_a']], [tuple(u) for u in result['units_b']])
            src = args.label_source
            pairs[key].update(
                label=result['{}_label'.format(src)] if ok else None,
                container=result['{}_container'.format(src)] if ok else None,
                **{k: result.get(k) for k in ('judge_label', 'judge_container', 'rule_label', 'rule_container',
                                              'units_a', 'units_b', 'reason')},
                agree=ok and (result['judge_label'], result['judge_container']) ==
                (result['rule_label'], result['rule_container']),
                error=result['error'], cached=cached, raw=result['raw'], skipped=bool(result.get('skipped')))
            if n % 20 == 0 or n == len(keys):
                print('  judged {}/{}'.format(n, len(keys)), flush=True)

    merge_labels = set(args.merge_labels)
    if final:
        return finish_final(args, pairs, questions, merge_labels, out_path)
    for q in questions.values():
        ps = [pairs[k] if k else None for k in q['pairs']]
        q['pair_labels'] = [p.get('label') if p else 'not_adjacent' for p in ps]
        if all(p is None or p.get('label') for p in ps):
            q['merge_groups'] = merge_groups(q['events'], [bool(p) and p['label'] in merge_labels for p in ps],
                                             [bool(p) and p['adjacent'] for p in ps])
        q['pairs'] = ['|'.join(k) if k else None for k in q['pairs']]
    summary = summarise(pairs, questions, args.merge_labels)
    for k in ('all', 'adjacent', 'separated'):
        print('{:<10} {}'.format(k, dict(summary[k])))
    print('by GT relation', {k: dict(v) for k, v in summary['by_gt_relation'].items()})
    print('labels from {}; judge label vs rule label agree on {}/{} | judge {} | rule {}'.format(
        args.label_source, summary['judge_rule_agreement'], summary['judged'], summary['judge_label_counts'],
        summary['rule_label_counts']))
    print('questions with a merge {}/{} | events {} -> {}'.format(
        summary['questions_with_a_merge'], summary['questions'], summary['events_before_merge'],
        summary['events_after_merge']))
    out_pairs = [dict(p, key='|'.join(k)) for k, p in pairs.items() if 'label' in p]
    dump_json(out_path, OrderedDict([('settings', vars(args)), ('system_prompt', CAPTION_MERGE_SYSTEM_PROMPT),
                                     ('summary', summary), ('pairs', out_pairs),
                                     ('questions', OrderedDict((str(q), v) for q, v in questions.items()))]))
    print('-> ' + out_path)


def finish_final(args, pairs, videos, merge_labels, out_path):
    for v in videos.values():
        ps = [pairs[k] if k else None for k in v['pairs']]
        v['pair_labels'] = [p.get('label') if p else 'not_adjacent' for p in ps]
        segs = {s['segment_id']: s for s in v['segments']}
        if all(p is None or p.get('label') for p in ps):
            groups = merge_groups(v['events'], [bool(p) and p['label'] in merge_labels for p in ps],
                                  [bool(p) and p['adjacent'] for p in ps])
            v['merge_groups'] = [OrderedDict([
                ('segments', g), ('start_sec', segs[g[0]]['start_sec']), ('end_sec', segs[g[-1]]['end_sec']),
                ('captions', [segs[x]['caption'] for x in g])]) for g in groups]
        v['pairs'] = ['|'.join(k) if k else None for k in v['pairs']]
        del v['segments']
    summary = summarise_final(pairs, videos, args.merge_labels)
    for k in ('all', 'judged_only'):
        print('{:<12} {}'.format(k, dict(summary[k])))
    print('labels from {}; judge vs rule agree {} | judge {} | rule {}'.format(
        args.label_source, summary['judge_rule_agreement'], summary['judge_label_counts'], summary['rule_label_counts']))
    print('videos with a merge {}/{} | segments {} -> {} | judge errors {}'.format(
        summary['videos_with_a_merge'], summary['videos'], summary['segments_before_merge'],
        summary['segments_after_merge'], summary['judge_errors']))
    out_pairs = [dict(p, key='|'.join(k)) for k, p in pairs.items() if 'label' in p]
    dump_json(out_path, OrderedDict([('settings', vars(args)), ('system_prompt', CAPTION_MERGE_SYSTEM_PROMPT),
                                     ('summary', summary), ('pairs', out_pairs), ('videos', videos)]))
    print('-> ' + out_path)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', default='final', choices=['final', 'causal'],
                   help='final: consecutive segments of the verified captions (default); causal: GT event pairs')
    p.add_argument('--final_dir', default=None,
                   help='--source final: <video>_final.json files (default: <test_gt_root>/segment_captions/final)')
    p.add_argument('--videos', nargs='+', default=[], help='--source final: only these videos')
    p.add_argument('--causal_dir', default=None, help='--source causal (default: config key qa_causal_graph_dir)')
    p.add_argument('--base_urls', nargs='+', default=['http://localhost:{}/v1'.format(x) for x in (8004, 8005, 8045, 8010)])
    p.add_argument('--model', default='Qwen/Qwen3.6-27B')
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max_tokens', type=int, default=512)
    p.add_argument('--retries', type=int, default=2, help='re-asks after an unusable reply')
    p.add_argument('--repair_json', action='store_true',
                   help='bracket-repair a reply whose JSON does not parse; kept only if it passes the usual checks')
    p.add_argument('--timeout', type=float, default=120.)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--adjacent_tol', type=float, default=0.07, help='s: pairs this close may be merged')
    p.add_argument('--merge_labels', nargs='+', default=['same_action', 'contains', 'overlap'])
    p.add_argument('--label_source', default='rule', choices=['rule', 'judge'],
                   help='rule: the label the extracted unit sets imply (default); judge: the label the judge gave')
    p.add_argument('--include_separated', action='store_true',
                   help='also judge pairs farther apart than --adjacent_tol (never merged)')
    p.add_argument('--limit', type=int, default=0, help='judge only the first N segment pairs')
    p.add_argument('--cache', default='', help='default: caption_merge_cache.jsonl next to --json')
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--json', default='')
    main(p.parse_args())
