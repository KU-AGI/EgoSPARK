"""Key units of each question: the merged units whose events are the causal evidence the
ground-truth answer rests on. They are the ground truth of the temporal evaluation (did the
model answer from the true causal trigger?), and the hand / tool / target tracks of a key unit
are its spatial ground truth.

Input per question (by default <causal_dir>/<video>_qa_causal_graph.json, one question
per video; or --questions_file): the whole video (--context_fps, every frame pair with its "<t seconds>"
timestamp), the question, its ground-truth answer (not its type: the prompt's guidelines go by
the question's meaning), and the merged units of the
video (<units_dir>/<video>_units.json from build_merged_units.py; ids K01.. with interval and
caption). Qwen3.6-27B (thinking off, Qwen non-thinking sampling) selects with
KEY_UNIT_SYSTEM_PROMPT once per --seeds; a unit is a key unit when at least 2 of 3 seeds
select it (a majority of the seeds; --num_seeds 1: the units the one reply selects).

Flags (for review):
  seed_disagreement   some unit selected by only some seeds
  empty               no key unit
  idle_selected       a key unit whose caption describes no hand-object interaction
  parse_error         a seed's reply could not be used
  plausibility_evidence  a key unit's evidence is stated as plausibility ("typically", "likely",
                      "intention", ...): a correlated cue rather than a causal-path node?

Output: <out_dir>/raw/<qid>_s<seed>.json (replies) and
        <out_dir>/auto/<qid>_key_units.json (key units with interval, merged segments,
        caption, hand / tool / target roles, votes, each seed's evidence statement).
Defaults: --units_dir <test_gt_root>/caption_merge/units, --out_dir <test_gt_root>/key_units,
--causal_dir: config key qa_causal_graph_dir.

Train set (--questions_file): questions from a list of {question_id, question, answer, type,
video, video_path} (data_pipeline/questions/prepare_train_videos.py writes train_questions.json),
units from --units_dir, output to --out_dir. --captions auto (the train captions are not verified)
swaps the prompt's sentence on verified captions for one on automatic captions. key_unit_prompt() is
KEY_UNIT_SYSTEM_PROMPT unchanged with the default --captions verified.

Saved replies (raw/) are reused unless --force: after a prompt change, write to a new --out_dir.

Usage:
    python select_key_units.py --questions_file Q.json --units_dir U --out_dir K --captions auto   # train
    python select_key_units.py                              # all questions, all servers
    python select_key_units.py --questions 38340 16414      # some questions
    python select_key_units.py --dry_run                    # print one request's text
"""
import argparse
import glob
import json
import os
import re
import sys
import threading
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import zip_longest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))  # repo root
from egospark_paths import path as config_path, REPO  # noqa: E402
sys.path.insert(0, os.path.join(REPO, 'data_pipeline', 'inference'))
sys.path.insert(0, HERE)                                # openai_compat.py next to this file
from utils import build_video, chat_payload, context_evidence_frames, extract_json, video_info  # noqa: E402
from openai_compat import post_chat, server_up  # noqa: E402  (--model gpt-...: the OpenAI API, video as images)

IDLE_TEXT = re.compile(r'no (visible )?(specific )?(hand[- ]object )?interaction', re.I)
PLAUSIBILITY = re.compile(r'\b(typically|usually|likely|suggest(s|ing)?|indicat(es|ing) the intention|intention|support(s|ing) the prediction)\b', re.I)

KEY_UNIT_SYSTEM_PROMPT = """You are an expert annotator selecting causal evidence for question answering on egocentric videos.

# 1. Task

Select the key units: a compact set of observed hand-object interaction events that jointly justify the ground-truth answer. These units will serve as temporal grounding references, and their participating hands and objects as spatial grounding references. Identify the actual interactions and state changes the answer depends on; generic scene context, familiar routines, or question wording alone are insufficient.

# 2. Input

- The video. Every frame carries its time in seconds.
- The question and its ground-truth answer.
- The units: consecutive segments covering the whole video, each with an ID (K01, K02, ...), a time interval in seconds, and a caption. Captions identify hands and objects with track IDs, such as "the right hand (H_002)" or "the white mug (O_003)".

The video comes first. Use it to understand events, ordering, and results. The captions were verified against the video and provide fine-grained hand-object details that may be difficult to see in sampled frames. Use them to identify the interacting entities and actions, without inventing events or connections absent from the supplied evidence.

# 3. Procedure

Step 1. Identify the required facts.
Read the question and answer, resolving the relevant objects, event occurrences, and temporal references. Determine which video-specific facts must be established to justify the answer. Separate observed facts from assumptions introduced by the question and from general knowledge. Record only the required observed facts in answer_facts.

Step 2. Find the units that establish those facts.
Inspect the video and captions in chronological order. Apply the following guidelines according to the question's meaning; several may apply:
- Why or how something happened: find the interactions producing the relevant change and any intermediate events or results needed to explain it.
- Whether an action is possible or an object is ready: find interactions establishing, revealing, or changing the required conditions or obstacles.
- How an object's state changed: find the relevant manipulations and the before/after states needed to establish that change.
- What happens next: find ongoing or preparatory interactions and their states that specifically support the expected continuation. Do not use events beyond the supplied video.
- What would happen if an action or condition were absent or different: establish the actual situation and the conditions determining what would change or remain unchanged. Do not assume that the hypothetical event or outcome is observed, or that both endpoints must be selected.
- What to do to achieve a goal, or why an action serves a goal: find interactions revealing the current state, unmet requirements, or concrete progress toward the goal. Do not infer a goal from a familiar object alone.
- What went wrong: find interactions or state transitions demonstrating a violated requirement, failed effect, or incorrect ordering. An omitted step requires adequate evidence across the relevant interval; a missing observation alone does not establish omission.

Step 3. Connect the evidence to the answer.
For each candidate, identify what the interaction establishes and how that fact contributes to the answer. When linking events, specify the state change or condition through which one produces, enables, or prevents another. Check that repeated actions concern the correct occurrence. The explanation may involve multiple conditions or branches; do not force a single linear chain or invent intermediate events.

Step 4. Check and reduce the set.
Apply the rules below. Add eligible units needed to cover missing facts, and remove units with no distinct contribution. Check the resulting set as a whole, then return the selected units in chronological order.

# 4. Rules

- Interaction requirement: never select a unit with no hand-object interaction, including idle hands or hand motion without contact. Contact alone is insufficient: the interaction or its directly observable state/effect must establish a required fact. Non-interaction units may help interpret the video but cannot enter key_units.
- Relevance: each selected unit must contribute to the question-specific causal explanation, conditions, or necessary identification/comparison. Temporal proximity, a shared object, or membership in the same activity alone does not qualify.
- Sufficiency: the selected units, together with the question and ordinary physical/procedural knowledge, should justify the answer without missing required video-specific facts. Predictions and hypothetical outcomes require grounded support, not direct observation or logical certainty.
- Necessity: each unit must provide a required fact or connection that would be lost from the chosen explanation without it. Being able to guess the answer without a unit does not make its causal evidence unnecessary.
- Non-redundancy: remove duplicate coverage, but retain distinct repetitions when they create new states, accumulate an effect, or establish a relevant retry or contrast.
- Evidence limits: do not fabricate facts to match the answer. If eligible units cannot provide sufficient support, retain only supported relevant units and explain the missing evidence or conflict in note. If none qualify, return an empty key_units list. Never claim sufficiency when indispensable evidence is unavailable or exists only in excluded non-interaction units.

# 5. Output

Return ONLY one valid JSON object:
{"answer_facts": ["<fact 1>", "<fact 2>"], "key_units": [{"id": "K03", "evidence": "<one sentence: what interaction or state change this unit shows, how it supports the answer, and what required fact or connection would be lost without it>"}], "note": "<one sentence: how the selected events jointly justify the answer, or what required evidence is missing or conflicting>"}
List key units in chronological order. Copy unit IDs exactly. Do not include additional keys, Markdown formatting, or any text outside the JSON object."""


_VERIFIED = ('The captions were verified against the video and provide fine-grained hand-object details that may be '
             'difficult to see in sampled frames.')
_AUTO = ('The captions were generated automatically and were not checked against the video: they provide '
         'fine-grained hand-object details that may be difficult to see in sampled frames, but a caption can be '
         'wrong. When the video shows otherwise, trust the video.')
assert KEY_UNIT_SYSTEM_PROMPT.count(_VERIFIED) == 1


def key_unit_prompt(captions='verified'):
    """KEY_UNIT_SYSTEM_PROMPT with the caption sentence for --captions."""
    return KEY_UNIT_SYSTEM_PROMPT if captions == 'verified' else KEY_UNIT_SYSTEM_PROMPT.replace(_VERIFIED, _AUTO)


def questions(path='', causal_dir=None):
    if path:
        with open(path) as f:
            return [dict(q, question_id=str(q['question_id'])) for q in json.load(f)]
    out = []
    for path in sorted(glob.glob(os.path.join(causal_dir or config_path('qa_causal_graph_dir'), '*_qa_causal_graph.json'))):
        with open(path) as f:
            g = json.load(f)
        for q in g['results']:
            out.append({'question_id': q['question_id'], 'question': q['question'], 'answer': q['answer'],
                        'type': q['type'], 'video': g['video'], 'video_path': g['video_path']})
    return out


def load_units(video, units_dir):
    with open(os.path.join(units_dir, video + '_units.json')) as f:
        units = json.load(f)['units']
    return OrderedDict(('K{:02d}'.format(i + 1), u) for i, u in enumerate(units))


def user_text(q, units):
    lines = ['{} [{:.1f}-{:.1f} s] {}'.format(k, u['start_sec'], u['end_sec'], u['caption']) for k, u in units.items()]
    return 'Question: {}\nAnswer: {}\n\nUnits:\n{}'.format(q['question'], q['answer'], '\n'.join(lines))


def parse(text, ids):
    obj, note = extract_json(text)
    if obj is None or not isinstance(obj.get('key_units'), list):
        return None, note or 'no key_units list'
    out, seen = [], set()
    for r in obj['key_units']:
        if not isinstance(r, dict):
            return None, 'item not an object'
        uid = str(r.get('id', '')).strip().upper()
        if uid not in ids:
            return None, 'unknown id {!r}'.format(r.get('id'))
        if uid not in seen:
            seen.add(uid)
            out.append({'id': uid, 'evidence': str(r.get('evidence', ''))})
    facts = obj.get('answer_facts')
    return {'answer_facts': [str(x) for x in facts] if isinstance(facts, list) else [],
            'key_units': sorted(out, key=lambda r: r['id']), 'note': str(obj.get('note', ''))}, None


def load(path):
    with open(path) as f:
        return json.load(f)


def dump(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + '.tmp', 'w') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(path + '.tmp', path)


def main(args):
    if args.num_seeds:                                  # --num_seeds N: seeds 0..N-1 (3 = the default)
        args.seeds = list(range(args.num_seeds))
    args.units_dir = args.units_dir or config_path('test_gt_root', 'caption_merge', 'units')
    args.out_dir = args.out_dir or config_path('test_gt_root', 'key_units')
    qs = questions(args.questions_file, args.causal_dir)
    if args.questions:
        qs = [q for q in qs if str(q['question_id']) in set(args.questions)]
    units_of = {q['video']: load_units(q['video'], args.units_dir) for q in qs}
    system_prompt = key_unit_prompt(args.captions)
    jobs = [(q, s) for q in qs for s in args.seeds]
    print('{} questions x {} seeds = {} requests'.format(len(qs), len(args.seeds), len(jobs)))
    if args.dry_run:
        q = qs[0]
        print(system_prompt + '\n\n----\n' + user_text(q, units_of[q['video']]))
        return
    live = [u for u in args.base_urls if server_up(u, args.model)]
    if not live:
        sys.exit('no server up serving {} among {}'.format(args.model, args.base_urls))
    raw_dir, auto_dir = os.path.join(args.out_dir, 'raw'), os.path.join(args.out_dir, 'auto')
    raw_path = lambda q, seed: os.path.join(raw_dir, '{}_s{}.json'.format(q['question_id'], seed))
    todo = [j for j in jobs if args.force or not os.path.exists(raw_path(*j))]
    print('{} requests to send ({} saved replies reused) | {} servers, {} concurrent requests'.format(
        len(todo), len(jobs) - len(todo), len(live), args.workers), flush=True)
    # Speed only (what is asked and how replies are combined is unchanged):
    #  - each video is built once, on a separate pool of --build_workers, while requests run;
    #    a build is started when its first request is taken, and dropped when its last ends
    #  - every request of a video (its seeds, its questions) goes to the same server, whose
    #    prefix / encoder caches then reuse the identical system prompt + video
    #  - --balance: requests are taken from the servers in turn (each server's own order kept), so
    #    the requests in flight spread over all servers instead of piling on the server of the
    #    video whose questions come next
    server_of = {v: live[i % len(live)] for i, v in enumerate(OrderedDict.fromkeys(q['video'] for q, _ in todo))}
    left = Counter(q['video'] for q, _ in todo)
    videos, lock = {}, threading.Lock()
    builder = ThreadPoolExecutor(args.build_workers)

    def build(q):
        fps, n = video_info(q['video_path'])
        return build_video(q['video_path'], context_evidence_frames(n, fps, [], args.context_fps), fps, n)

    def video(q):
        with lock:
            if q['video'] not in videos:
                videos[q['video']] = builder.submit(build, q)
            fut = videos[q['video']]
        return fut.result()

    def release(q):
        with lock:
            left[q['video']] -= 1
            if not left[q['video']]:
                videos.pop(q['video'], None)

    def run(job):
        q, seed = job
        if (q['question_id'], seed) not in todo_keys:
            return job, load(raw_path(q, seed))
        try:
            return job, ask(q, seed)
        finally:
            release(q)

    def ask(q, seed):
        units = units_of[q['video']]
        part, mio = video(q)
        a = argparse.Namespace(**vars(args))
        a.seed = seed
        payload = chat_payload(system_prompt, part, mio, user_text(q, units), a)
        res, why, text, body = None, None, None, {}
        for _ in range(args.retries + 1):
            body = post_chat(server_of[q['video']], payload, retries=2, timeout=args.timeout)
            text = body['choices'][0]['message']['content']
            res, why = parse(text, units)
            if res:
                break
        out = {'seed': seed, 'result': res, 'error': None if res else why, 'raw': text, 'usage': body.get('usage')}
        dump(raw_path(q, seed), out)
        return out

    todo_keys = {(q['question_id'], seed) for q, seed in todo}
    runs = {}
    with ThreadPoolExecutor(args.workers) as pool:
        order = jobs
        if args.balance:
            per = OrderedDict((u, []) for u in live)
            for j in jobs:
                if (j[0]['question_id'], j[1]) in todo_keys:
                    per[server_of[j[0]['video']]].append(j)
            order = [j for j in jobs if (j[0]['question_id'], j[1]) not in todo_keys]
            order += [j for row in zip_longest(*per.values()) for j in row if j is not None]
        futs = [pool.submit(run, j) for j in order]
        for n, fut in enumerate(as_completed(futs), 1):
            (q, seed), out = fut.result()
            runs.setdefault(q['question_id'], {})[seed] = out
            print('  {}/{} q{} s{} {}'.format(n, len(futs), q['question_id'], seed,
                                             'ok' if out['result'] else out['error']), flush=True)

    builder.shutdown()
    total = Counter()
    for q in qs:
        units = units_of[q['video']]
        rs = [runs[q['question_id']][s] for s in args.seeds]
        votes, evidence = Counter(), {}
        for r in rs:
            for u in (r['result'] or {}).get('key_units', []):
                votes[u['id']] += 1
                evidence.setdefault(u['id'], []).append(u['evidence'])
        need = len(rs) // 2 + 1
        sel = []
        for uid in sorted(u for u, c in votes.items() if c >= need):
            u = units[uid]
            sel.append(OrderedDict([('id', uid), ('unit_id', u['unit_id']), ('merged_from', u['merged_from']),
                                    ('start_sec', u['start_sec']), ('end_sec', u['end_sec']), ('caption', u['caption']),
                                    ('roles', u['roles']), ('votes', votes[uid]), ('evidence', evidence[uid])]))
        flags = []
        if any(c < len(rs) for c in votes.values()):
            flags.append('seed_disagreement')
        if not sel:
            flags.append('empty')
        if any(IDLE_TEXT.search(s['caption']) for s in sel):
            flags.append('idle_selected')
        if any(r['error'] for r in rs):
            flags.append('parse_error')
        if any(PLAUSIBILITY.search(e) for s in sel for e in s['evidence']):
            flags.append('plausibility_evidence')
        total.update(flags)
        total['questions'] += 1
        total['key_units'] += len(sel)
        dump(os.path.join(auto_dir, '{}_key_units.json'.format(q['question_id'])), OrderedDict([
            ('question_id', q['question_id']), ('type', q['type']), ('question', q['question']), ('answer', q['answer']),
            ('video', q['video']),
            ('settings', OrderedDict([('model', args.model), ('seeds', args.seeds), ('temperature', args.temperature),
                                      ('top_p', args.top_p), ('top_k', args.top_k), ('context_fps', args.context_fps),
                                      ('units', os.path.join(args.units_dir, q['video'] + '_units.json')),
                                      ('captions', args.captions),
                                      ('rule', 'selected by >= {} of {} seeds'.format(need, len(rs)))])),
            ('key_units', sel), ('flags', flags),
            ('votes', OrderedDict(sorted(votes.items()))),
            ('seed_selections', {str(r['seed']): [u['id'] for u in (r['result'] or {}).get('key_units', [])] for r in rs}),
            ('seed_answer_facts', {str(r['seed']): (r['result'] or {}).get('answer_facts') for r in rs}),
            ('seed_notes', {str(r['seed']): (r['result'] or {}).get('note') for r in rs}),
            ('units', [OrderedDict([('id', k), ('unit_id', u['unit_id']), ('start_sec', u['start_sec']),
                                    ('end_sec', u['end_sec']), ('caption', u['caption'])]) for k, u in units.items()])]))
    print(json.dumps(dict(total)))
    print('-> ' + os.path.join(auto_dir, '<question_id>_key_units.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base_urls', nargs='+', default=['http://localhost:{}/v1'.format(x) for x in (8004, 8005, 8006, 8007)])
    p.add_argument('--model', default='Qwen/Qwen3.6-27B')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--num_seeds', type=int, default=0,
                   help='seeds 0..N-1 instead of --seeds: 3 = the default vote (>= 2 of 3); 1 = the key units '
                        'of the one reply, as they are')
    p.add_argument('--questions', nargs='*', default=[], help='question ids (default: all)')
    p.add_argument('--questions_file', default='', help='train: question list json (default: the causal graphs of --causal_dir)')
    p.add_argument('--causal_dir', default=None,
                   help='without --questions_file: <video>_qa_causal_graph.json files (default: config key qa_causal_graph_dir)')
    p.add_argument('--units_dir', default=None, help='default: <test_gt_root>/caption_merge/units')
    p.add_argument('--captions', default='verified', choices=['verified', 'auto'])
    p.add_argument('--out_dir', default=None, help='default: <test_gt_root>/key_units')
    p.add_argument('--context_fps', type=float, default=4.0)
    p.add_argument('--video_max_pixels', type=int, default=0)
    p.add_argument('--temperature', type=float, default=0.7)
    p.add_argument('--top_p', type=float, default=0.8)
    p.add_argument('--top_k', type=int, default=20)
    p.add_argument('--presence_penalty', type=float, default=0.0)
    p.add_argument('--max_tokens', type=int, default=2048)
    p.add_argument('--retries', type=int, default=2)
    p.add_argument('--timeout', type=float, default=900.)
    p.add_argument('--workers', type=int, default=32, help='concurrent requests over all servers')
    p.add_argument('--build_workers', type=int, default=8, help='videos built (decoded + encoded) at once')
    p.add_argument('--balance', action='store_true',
                   help='take requests from the servers in turn (speed only: same requests and outputs)')
    p.add_argument('--force', action='store_true', help='re-ask even when a raw reply is saved')
    p.add_argument('--dry_run', action='store_true')
    main(p.parse_args())
