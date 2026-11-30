"""Stage 5 (dependencies): annotate causes/enables between existing key units with Qwen3.6-27B.

Inputs: a question list (--questions_file) or sample manifests (--sample_dirs, deduplicated by
question), the key units of stage 3 (--key_units_dir, default: config key train_key_units_dir)
and the videos. No key-unit or trace file is modified. Outputs (--out_dir, default
<train_gt_root>/relations/qwen3.6-27b):
  auto/<qid>_relations.json   question, original key units, relations and provenance
  raw/<qid>.json             generated text, usage, finish reason and retry history
  settings.json, summary.json

Completed outputs are reused only when their inputs match. Failed requests are
retried on the next run. Changed generation settings require a new output folder.
Single-event questions need no request and have status "not_applicable".

Usage (from the repository root):
  python data_pipeline/stage5_dependencies/build_relations.py --questions_file /path/to/questions.json --dry_run
  python data_pipeline/stage5_dependencies/build_relations.py --questions_file Q --questions EgoTaskQA_10088 --dry_run
  python data_pipeline/stage5_dependencies/build_relations.py --questions_file Q --limit 100 --out_dir /path/to/pilot
  python data_pipeline/stage5_dependencies/build_relations.py --questions_file Q --base_urls http://localhost:8004/v1
  python data_pipeline/stage5_dependencies/build_relations.py --questions_file Q --model gpt-5.4-mini --yes ...   # OpenAI API, paid

--model gpt-... (e.g. gpt-5.4-mini) sends the requests to the OpenAI API through
data_pipeline/stage3_key_events/openai_compat.py, as the
caption / merge / key stages do (video frames as images, OPENAI_VIDEO_FRAMES first|all; vLLM-only fields dropped);
--yes is required. Its settings.json also records openai_video_frames and openai_reasoning_effort.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))  # repo root
from egospark_paths import path as paths_cfg, REPO  # noqa: E402

HERE = Path(__file__).resolve().parent
SCHEMA_VERSION = 2

SYSTEM_PROMPT = """You annotate direct causal dependencies between key events in egocentric videos.

# Input

- Video.
- Question and ground-truth answer.
- Key events with IDs, time intervals, descriptions, and participating entity roles.

Use the question and answer to resolve the relevant entities and event occurrences. Use the video to establish what happens; automatic descriptions can be wrong. The answer is not evidence that an unobserved mistake, intention, or physical consequence occurred.

The events jointly support the answer, but they need not form a connected chain. Annotate relations between the supplied observed events, not between an event and an imagined next action or final goal.

# Relation Definitions

causes
The source physically produces the state or result represented by the target. Identify the physical action-result mechanism. The target must show that result, not merely a later action performed because the source has finished or a mistake needs correction.

enables
The source establishes a concrete condition that the target operation requires and uses in the observed execution, such as access, possession of a tool, an available material, or a component configuration. The source supplies the condition; another action or process performs the target.

Apply each definition to a specific action or result within the target event. A target containing both a manipulation and its result is not automatically enables: determine whether the source produces that result or supplies a condition for the manipulation.

# Pairwise Annotation

Examine every event pair whose timing permits a source-to-target dependency.

1. Identify the state or condition the source establishes, the affected entity or component, and the exact target action or result being linked. Do not replace the target with a later goal: placing a kettle on its base is not boiling water.

2. Apply the following tests in order:
   - causes: Does the source's physical action produce the target's observed state or result?
   - enables: If not, does the source establish a condition required to perform the target as observed? Remove only that condition when making this check; do not insert replacement actions or compare different plans for the overall task.
   - Otherwise, omit the pair.

3. Write one reason sentence naming the source-established state and the target's use of it or resulting change. Then select the matching label. A reason describing a prerequisite for a separate action supports enables, not causes. Phrases such as "leads to", "ready for", or "the next step" are insufficient without a specific mechanism or condition.

# Boundary Rules

- Temporal order, shared objects, repeated actions, and membership in the same activity do not by themselves establish a dependency. Continuing or repeating an action is not a new causal effect solely because it occupies another key event.
- A mistake may motivate checking instructions, retrying, or correcting an action; motivation alone is not causes under these definitions. A physical failure can be a caused result only when that failure and its mechanism are supported in the target event.
- Cleanliness, fullness, safety, or task progress is an enabling condition only when the target operation depends on that state. Making an object ready for a later goal does not enable every intervening movement.
- The source must establish the claimed condition, not merely occur while it already holds. Confirm the same physical entity and relevant component: two doors of one fridge or two controllers are not interchangeable.
- A condition can enable several later events while it persists. Do not reuse it after it has been removed or reversed, and do not add A -> C solely because A -> B and B -> C.
- For non-overlapping events, the source must precede the target. For overlapping events, the relevant source action must precede the target result or use of the condition.

# Examples

- Pressing a switch -> the light turns on: causes; switch activation produces illumination.
- Attaching a controller -> the later observed assembled state: causes; the attachment produces the connection shown in the target.
- Opening a drawer -> reaching into that drawer: enables; opening establishes access used by the hand.
- Pouring water into one bowl -> manually transferring that water to another bowl: enables; the first event supplies the water used in the second, rather than physically performing the transfer.
- Finishing a pour -> moving the container away: no relation from completion or order alone.
- Rinsing a mug -> placing it on a counter: no relation from cleanliness alone; the placement does not require a clean mug.
- Filling a kettle -> placing it on its base: no relation from preparation for later boiling alone.
- Making an incorrect cut -> checking a recipe: no relation from an assumed corrective intention alone.

# Output

Return exactly one JSON object. Do not use Markdown fences or append commentary, reconsiderations, or another JSON object.

{
  "relations": [
    {
      "source": "K03",
      "target": "K07",
      "reason": "K03 opens the drawer, providing the access used in K07 to reach inside.",
      "relation": "enables"
    }
  ]
}

Use the supplied event IDs. Write reason before relation. Assign at most one label to each directed pair and list each edge once, ordered by source event time and then target event time.

If no supported direct dependency exists, return {"relations": []}."""


def load(path):
    with open(path) as f:
        return json.load(f)


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=path.name + '.', suffix='.tmp',
                                     delete=False) as f:
        temporary = Path(f.name)
        try:
            json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write('\n')
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def event_signature(events):
    return sorted((e['id'], float(e['start_sec']), float(e['end_sec']), e['caption']) for e in events)


def load_jobs(args):
    """Use samples/questions only as a manifest; event nodes come from key-unit files."""
    records = {}
    if args.questions_file:
        rows = load(args.questions_file)
        if not isinstance(rows, list):
            raise ValueError('--questions_file must contain a list of questions')
    else:
        rows = []
        if not args.sample_dirs:
            raise ValueError('give --questions_file or --sample_dirs')
        directories = args.sample_dirs
        for directory in directories:
            p = Path(directory)
            p = p / 'samples' if (p / 'samples').is_dir() else p
            files = sorted(p.glob('*.json'))
            if not files:
                raise ValueError('no sample JSON files in {}'.format(p))
            rows.extend(load(f) for f in files)
    wanted = set(args.questions or [])
    for r in rows:
        qid = str(r['question_id'])
        if wanted and qid not in wanted:
            continue
        if not qid or qid in ('.', '..') or '/' in qid or '\\' in qid:
            raise ValueError('unsafe question ID: {!r}'.format(qid))
        if qid in records:
            for k in ('question', 'answer', 'video', 'video_path'):
                if r.get(k) != records[qid].get(k):
                    raise ValueError('{} has inconsistent {} across manifests'.format(qid, k))
            if event_signature(r.get('key_units', [])) != event_signature(records[qid].get('key_units', [])):
                raise ValueError('{} has inconsistent key units across manifests'.format(qid))
        else:
            records[qid] = r
    if wanted - records.keys():
        raise ValueError('question IDs not found: {}'.format(sorted(wanted - records.keys())))
    selected = sorted(records)
    if args.limit:
        selected = selected[:args.limit]
    key_dir = Path(args.key_units_dir)
    key_dir = key_dir / 'auto' if (key_dir / 'auto').is_dir() else key_dir
    jobs = []
    for qid in selected:
        row = records[qid]
        path = key_dir / (qid + '_key_units.json')
        if args.skip_missing_key and not path.exists():   # --skip_missing_key: questions whose key units are not built yet
            continue
        rec = load(path)
        if str(rec['question_id']) != qid:
            raise ValueError('question ID mismatch in {}'.format(path))
        for k in ('question', 'answer', 'video'):
            if k in row and row[k] != rec[k]:
                raise ValueError('{}: manifest and key units disagree on {}'.format(qid, k))
        units = rec['key_units']
        if 'key_units' in row and event_signature(row['key_units']) != event_signature(units):
            raise ValueError('{}: sample key units differ from {}; use matching inputs'.format(qid, path))
        ids = []
        for u in units:
            if not isinstance(u['id'], str) or not u['id']:
                raise ValueError('{}: missing event ID'.format(qid))
            s, e = float(u['start_sec']), float(u['end_sec'])
            if not math.isfinite(s) or not math.isfinite(e) or s < 0 or e < s:
                raise ValueError('{}: invalid interval for {}'.format(qid, u['id']))
            ids.append(u['id'])
        if len(set(ids)) != len(ids):
            raise ValueError('{}: duplicate key-unit IDs'.format(qid))
        video_path = row.get('video_path') or str(Path(args.videos_dir) / (rec['video'] + '.mp4'))
        jobs.append(dict(question_id=qid, dataset=row.get('dataset'), type=row.get('type', rec.get('type')),
                         question=rec['question'], answer=rec['answer'], video=rec['video'],
                         video_path=video_path, key_units_source=str(path.resolve()), key_units=units))
    if not jobs:
        raise ValueError('no questions selected')
    return jobs


def user_text(job):
    events = [{k: u[k] for k in ('id', 'start_sec', 'end_sec', 'caption', 'roles') if k in u}
              for u in sorted(job['key_units'], key=lambda e: (e['start_sec'], e['end_sec'], e['id']))]
    return 'Question: {}\nGround-truth answer: {}\n\nKey events:\n{}'.format(
        job['question'], job['answer'], json.dumps(events, ensure_ascii=False, indent=2))


def unwrap_json_fence(text):
    """Remove only a complete outer JSON fence, never extract a JSON fragment."""
    text = text.strip()
    match = re.fullmatch(r'```(?:json)?[ \t]*\r?\n(.*?)\r?\n```', text,
                         flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text


def parse_relations(text, units):
    """Validate the whole reply; never salvage a truncated or partially valid graph."""
    obj = json.loads(unwrap_json_fence(text))
    if not isinstance(obj, dict) or set(obj) != {'relations'} or not isinstance(obj['relations'], list):
        raise ValueError('expected an object containing only a relations list')
    order = {u['id']: i for i, u in enumerate(sorted(units, key=lambda e: (e['start_sec'], e['end_sec'], e['id'])))}
    edges, pairs = [], set()
    for edge in obj['relations']:
        if not isinstance(edge, dict) or set(edge) != {'source', 'target', 'reason', 'relation'}:
            raise ValueError('each edge requires source, target, reason, relation')
        a, b, label, reason = (edge[k] for k in ('source', 'target', 'relation', 'reason'))
        if not isinstance(a, str) or not isinstance(b, str) or a not in order or b not in order:
            raise ValueError('unknown source/target ID: {!r}, {!r}'.format(a, b))
        if a == b:
            raise ValueError('self-edge: {}'.format(a))
        if label not in ('causes', 'enables'):
            raise ValueError('unknown relation: {!r}'.format(label))
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError('edge reason must be a nonempty string')
        if (a, b) in pairs:
            raise ValueError('duplicate or conflicting edge: {} -> {}'.format(a, b))
        pairs.add((a, b))
        edges.append(dict(source=a, target=b, reason=reason.strip(), relation=label))
    # Separate occurrences are separate nodes: a cycle cannot be an event dependency.
    pending, seen = {k: set() for k in order}, set()
    for a, b in pairs:
        pending[b].add(a)
    ready = [k for k, predecessors in pending.items() if not predecessors]
    while ready:
        node = ready.pop()
        seen.add(node)
        for target in pending:
            if node in pending[target]:
                pending[target].remove(node)
                if not pending[target]:
                    ready.append(target)
    if len(seen) != len(order):
        raise ValueError('cyclic event dependencies')
    return sorted(edges, key=lambda e: (order[e['source']], order[e['target']]))


def openai_compat():
    sys.path.insert(0, os.path.join(REPO, 'data_pipeline', 'stage3_key_events'))
    import openai_compat as oc
    return oc


def is_openai(model):
    return str(model).startswith(('gpt-', 'o1', 'o3', 'o4'))


def settings(args):
    config = dict(schema_version=SCHEMA_VERSION, model=args.model, system_prompt=SYSTEM_PROMPT,
                  context_fps=args.context_fps, video_max_pixels=args.video_max_pixels,
                  seed=args.seed, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                  presence_penalty=args.presence_penalty, max_tokens=args.max_tokens)
    if is_openai(args.model):                            # only then, so the vLLM settings stay as they were
        oc = openai_compat()
        config.update(openai_video_frames=oc.VIDEO_FRAMES, openai_reasoning_effort=oc.OPENAI_REASONING_EFFORT)
    return config


def fingerprint(job, config, video_stat=None):
    return digest(dict(job=job, settings=config, video_stat=video_stat))


def saved_output(path, input_hash, units):
    try:
        rec = load(path)
        if (not isinstance(rec, dict) or rec.get('input_hash') != input_hash
                or rec.get('status') not in ('ok', 'not_applicable')):
            return None
        rec['relations'] = parse_relations(json.dumps({'relations': rec['relations']}), units)
        if (rec['status'] == 'not_applicable') != (len(units) < 2):
            return None
        return rec
    except (OSError, ValueError, KeyError, TypeError):
        return None


def annotate(job, part, media, server, args, backend):
    """Retry malformed/truncated replies as well as transport errors; keep every attempt."""
    attempts = []
    for i in range(args.retries + 1):
        a = argparse.Namespace(**dict(vars(args), seed=args.seed + i))
        attempt = dict(seed=a.seed, server=server)
        started = time.monotonic()
        try:
            payload = backend.chat_payload(SYSTEM_PROMPT, part, media, user_text(job), a)
            body = backend.post_chat(server, payload, retries=0, timeout=args.timeout)
            choice = body['choices'][0]
            attempt.update(raw=choice['message'].get('content'), finish_reason=choice.get('finish_reason'),
                           usage=body.get('usage'))
            if attempt['finish_reason'] != 'stop':
                raise ValueError('incomplete generation: finish_reason={!r}'.format(attempt['finish_reason']))
            if not isinstance(attempt['raw'], str):
                raise ValueError('missing assistant content (non-thinking mode is required)')
            attempt['outer_json_fence_removed'] = (
                unwrap_json_fence(attempt['raw']) != attempt['raw'].strip())
            edges = parse_relations(attempt['raw'], job['key_units'])
            attempt['elapsed_sec'] = round(time.monotonic() - started, 3)
            attempts.append(attempt)
            return dict(result=edges, attempts=attempts, error=None)
        except Exception as e:
            attempt.update(error='{}: {}'.format(type(e).__name__, e),
                           elapsed_sec=round(time.monotonic() - started, 3))
            attempts.append(attempt)
    return dict(result=None, attempts=attempts, error=attempts[-1]['error'])


def main(args):
    args.key_units_dir = args.key_units_dir or paths_cfg('train_key_units_dir')
    args.videos_dir = args.videos_dir or paths_cfg('train_gt_root', 'videos')
    args.out_dir = args.out_dir or paths_cfg('train_gt_root', 'relations', 'qwen3.6-27b')
    jobs = load_jobs(args)
    counts = Counter(questions=len(jobs), videos=len({j['video_path'] for j in jobs}),
                     eligible_questions=sum(len(j['key_units']) >= 2 for j in jobs), model_requests_sent=0,
                     not_applicable=sum(len(j['key_units']) < 2 for j in jobs))
    print(json.dumps(dict(counts)), flush=True)
    if args.dry_run:
        example = next((j for j in jobs if len(j['key_units']) >= 2), jobs[0])
        print(SYSTEM_PROMPT + '\n\n' + user_text(example))
        return 0
    config = settings(args)
    out = Path(args.out_dir)
    config_path = out / 'settings.json'
    if config_path.exists() and load(config_path) != config:
        raise ValueError('generation settings changed; choose a new --out_dir')
    dump(config_path, config)
    backend = None
    pending, results, video_stats = OrderedDict(), {}, {}
    output_path = lambda j: out / 'auto' / (j['question_id'] + '_relations.json')
    for j in jobs:
        if len(j['key_units']) >= 2:
            p = Path(j['video_path'])
            if str(p) not in video_stats:
                st = p.stat()
                video_stats[str(p)] = dict(size=st.st_size, mtime_ns=st.st_mtime_ns)
        h = fingerprint(j, config, video_stats.get(j['video_path']))
        j['input_hash'] = h
        cached = None if args.force else saved_output(output_path(j), h, j['key_units'])
        if cached is not None:
            results[j['question_id']] = cached
            counts['cached'] += 1
        else:
            # An earlier successful annotation must not survive a changed input and failed retry.
            output_path(j).unlink(missing_ok=True)
            if len(j['key_units']) < 2:
                rec = dict(j, status='not_applicable', relations=[],
                           skip_reason='fewer_than_two_key_units', model_called=False)
                dump(output_path(j), rec)
                results[j['question_id']] = rec
            else:
                pending.setdefault(j['video_path'], []).append(j)
    if pending:
        # Lazy import keeps --help, --dry_run and parser tests independent of video dependencies.
        sys.path.insert(0, os.path.join(REPO, 'data_pipeline', 'inference'))
        import utils as backend
        if is_openai(args.model):                        # the OpenAI API: requests through openai_compat
            oc = openai_compat()
            backend = argparse.Namespace(**{k: getattr(backend, k) for k in (
                'video_info', 'context_evidence_frames', 'build_video', 'chat_payload')},
                post_chat=oc.post_chat, server_up=oc.server_up)
            args.base_urls = args.base_urls[:1]          # no local server; one lane name for the raw records
        live = [u.rstrip('/') for u in args.base_urls if backend.server_up(u, args.model)]
        if not live:
            raise ValueError('no server serving {} at {}'.format(args.model, args.base_urls))
        print('{} pending questions | {} videos | {} servers'.format(
            sum(map(len, pending.values())), len(pending), len(live)), flush=True)
        build_slots = threading.Semaphore(args.build_workers)
        print_lock = threading.Lock()

        def run_video(group, server):
            # Decode once per video; all its questions use one server's encoder/prefix cache.
            part, media, build_error = None, None, None
            try:
                with build_slots:
                    fps, n = backend.video_info(group[0]['video_path'])
                    if not math.isfinite(fps) or fps <= 0 or n <= 0:
                        raise ValueError('invalid video metadata')
                    ids = backend.context_evidence_frames(n, fps, [], args.context_fps)
                    part, media = backend.build_video(group[0]['video_path'], ids, fps, n)
            except Exception as e:
                build_error = '{}: {}'.format(type(e).__name__, e)
            group_results = []
            for j in group:
                raw_path = out / 'raw' / (j['question_id'] + '.json')
                raw = (dict(result=None, attempts=[], error=build_error) if build_error else
                       annotate(j, part, media, server, args, backend))
                dump(raw_path, dict(question_id=j['question_id'], input_hash=j['input_hash'], **raw))
                rec = dict(j, status='ok' if raw['result'] is not None else 'error',
                           relations=raw['result'], error=raw['error'], model_called=bool(raw['attempts']),
                           attempt_count=len(raw['attempts']),
                           raw_file=str(raw_path), generation_settings=str(config_path))
                if rec['status'] == 'ok':
                    dump(output_path(j), rec)
                group_results.append(rec)
                with print_lock:
                    print('{} {}{}'.format(j['question_id'], rec['status'],
                          ': ' + rec['error'][:240] if rec['error'] else ''), flush=True)
            return group_results

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_video, group, live[i % len(live)])
                       for i, group in enumerate(pending.values())]
            for future in as_completed(futures):
                for rec in future.result():
                    results[rec['question_id']] = rec
                    counts['model_requests_sent'] += rec['attempt_count']
    counts.update(status_ok=sum(r['status'] == 'ok' for r in results.values()),
                  status_error=sum(r['status'] == 'error' for r in results.values()),
                  edges=sum(len(r['relations'] or []) for r in results.values()),
                  empty_graphs=sum(r['status'] == 'ok' and not r['relations'] for r in results.values()))
    labels = Counter(e['relation'] for r in results.values() for e in r['relations'] or [])
    summary = dict(counts=dict(counts), relation_counts=dict(labels),
                   question_ids=[j['question_id'] for j in jobs],
                   failed=[dict(question_id=r['question_id'], error=r['error']) for r in results.values()
                           if r['status'] == 'error'], args=vars(args))
    dump(out / 'summary.json', summary)
    print(json.dumps(dict(counts)), flush=True)
    return 1 if counts['status_error'] else 0


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--sample_dirs', nargs='+',
                        help='run dirs or samples dirs of sample manifests (one JSON per question)')
    source.add_argument('--questions_file', help='question-list JSON instead of sample manifests')
    p.add_argument('--key_units_dir', default=None, help='default: config key train_key_units_dir')
    p.add_argument('--skip_missing_key', action='store_true', help='skip questions without a key units file (default: error)')
    p.add_argument('--videos_dir', default=None,
                   help='fallback when a question has no video_path (default: <train_gt_root>/videos)')
    p.add_argument('--out_dir', default=None, help='default: <train_gt_root>/relations/qwen3.6-27b')
    p.add_argument('--questions', nargs='+', help='restrict to these exact question IDs')
    p.add_argument('--limit', type=int, default=0, help='first N question IDs in sorted order; 0: all')
    p.add_argument('--base_urls', nargs='+', default=['http://localhost:{}/v1'.format(i) for i in range(8004, 8008)])
    p.add_argument('--model', default='Qwen/Qwen3.6-27B')
    p.add_argument('--context_fps', type=float, default=4., help='native frame pairs, one patch per 0.5 s at 4 fps')
    p.add_argument('--video_max_pixels', type=int, default=0, help='0: server pixel budget; positive: request budget')
    p.add_argument('--seed', type=int, default=0, help='base seed; a retry uses seed + attempt index')
    p.add_argument('--temperature', type=float, default=0.7)
    p.add_argument('--top_p', type=float, default=0.8)
    p.add_argument('--top_k', type=int, default=20)
    p.add_argument('--presence_penalty', type=float, default=0.)
    p.add_argument('--max_tokens', type=int, default=4096)
    p.add_argument('--workers', type=int, default=8, help='videos processed concurrently')
    p.add_argument('--build_workers', type=int, default=2, help='videos decoded/encoded concurrently')
    p.add_argument('--retries', type=int, default=2, help='additional attempts per question')
    p.add_argument('--timeout', type=float, default=900.)
    p.add_argument('--force', action='store_true', help='regenerate even matching successful outputs')
    p.add_argument('--dry_run', action='store_true', help='validate inputs and print one prompt; no server calls or writes')
    p.add_argument('--yes', action='store_true', help='--model gpt-...: send the paid OpenAI requests')
    return p


if __name__ == '__main__':
    cli = parser()
    args = cli.parse_args()
    if (not math.isfinite(args.context_fps) or args.context_fps <= 0 or args.workers < 1
            or args.build_workers < 1 or args.retries < 0 or args.limit < 0 or args.max_tokens < 1
            or args.video_max_pixels < 0 or not math.isfinite(args.timeout) or args.timeout <= 0):
        cli.error('invalid FPS, worker count, retries, limit, token/pixel budget or timeout')
    if is_openai(args.model) and not args.dry_run and not args.yes:
        cli.error('--model {} sends paid OpenAI requests: add --yes'.format(args.model))
    try:
        sys.exit(main(args))
    except (OSError, ValueError, KeyError, TypeError) as e:
        cli.exit(2, '{}: {}\n'.format(type(e).__name__, e))
