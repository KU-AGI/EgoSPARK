"""Training-data freeze, steps 2 and 3: the training data folder of a freeze dir. python bundle.py <freeze dir> [workers (16)]
Step 2, the check (skipped when <freeze>/verify.json exists): the questions of lists/pre_verify.json whose rows and labels the
trainer's loader reads, with at least one event, and whose video opens with the frames of its row (frame rate and frame count,
the checks of the trainer's video loader before it decodes) -> verify.json {ok, fail: {q: reason}}. It keeps training from
stopping on a missing or changed video. On the paper's data it removed no question.
Step 3: final list = verify.json 'ok'. Writes <freeze>/bundle/:
rows/fulltrace.jsonl (the rows of the final list; video_path = the local video file), rows/stage2.jsonl, ftaux/ + gt/ (real files),
cand_units_full.json, lists/train_full.json (+ train_full_<n>.json), lists/monitor_none.json ([]), data_summary.json (relation class counts
via the trainer's loader + rel_cw freq as DB.rel_class_weights). <freeze>/bundle is the training data folder of
spark_g/scripts/train_grounding.sh (configs/paths.yaml key sparkg_data_dir)."""
import collections, json, os, shutil, sys
from concurrent.futures import ThreadPoolExecutor
O = sys.argv[1]; B = O + '/bundle'; os.makedirs(B + '/rows'); os.makedirs(B + '/ftaux'); os.makedirs(B + '/gt'); os.makedirs(B + '/lists')
V = O + '/views'; GT = O + '/gt/';   # the freeze's GT dir (overlay applied)
# the trainer's loader (g1_data) on the local views
os.environ.update(C2_DATA=V + '/fulltrace.jsonl', C2_S2=V + '/stage2.jsonl', C2_FTAUX=V + '/ftaux')
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))   # spark_g/
import g1_data as GD
from src.data.video import video_info   # the repo root is on sys.path through g1_data / stage_g


def check_video(r):
    try:
        fps, n = video_info(r['video_path'])
    except Exception as e:
        return 'video: ' + repr(e)[:200]
    if n <= 0:
        return 'no frames'
    if r.get('mask_spec') is not None:   # rows with their own input frames (src/data/video.py load_video)
        if abs(fps - r['fps']) > 1e-4 or n != r['num_frames']:
            return 'video timeline changed'
        if max(r['frame_ids']) >= n:
            return 'input frame outside the video'
    return None


def verify(workers):
    P = json.load(open(O + '/lists/pre_verify.json')); fail = {}
    def load(qs):   # the loader on the questions; a batch that raises is halved to find the question
        try:
            its, _ = GD.load_items(qs, GT.rstrip('/'))
        except Exception as e:
            if len(qs) == 1:
                fail[qs[0]] = 'load: ' + repr(e)[:200]; return []
            return load(qs[:len(qs) // 2]) + load(qs[len(qs) // 2:])
        have = {it['r']['question_id'] for it in its}
        fail.update((q, 'no GT json') for q in qs if q not in have)
        return its
    items = []
    for it in load(P):
        if it['events']: items.append(it['r'])
        else: fail[it['r']['question_id']] = 'no events'
    print('verify: {} questions loaded, {} load failures'.format(len(items), len(fail)), flush=True)
    with ThreadPoolExecutor(workers) as ex:
        err = list(ex.map(check_video, items))
    fail.update((r['question_id'], e) for r, e in zip(items, err) if e)
    ok = [q for q in P if q not in fail]
    json.dump(dict(ok=ok, fail=fail), open(O + '/verify.json', 'w'), indent=0)
    print('verify: ok {}, fail {}'.format(len(ok), len(fail)), flush=True)


if not os.path.exists(O + '/verify.json'):
    verify(int(sys.argv[2]) if len(sys.argv) > 2 else 16)
ok = json.load(open(O + '/verify.json'))['ok']; S = set(ok); n = 0; rows = {}
for l in open(V + '/fulltrace.jsonl'):
    r = json.loads(l)
    if r['question_id'] in S: rows[r['question_id']] = r
with open(B + '/rows/fulltrace.jsonl', 'w') as f:
    for q in ok:
        r = dict(rows[q]); f.write(json.dumps(r) + '\n'); n += 1
        shutil.copyfile(V + '/ftaux/' + q + '.json', B + '/ftaux/' + q + '.json'); shutil.copyfile(GT + q + '.json', B + '/gt/' + q + '.json')
with open(B + '/rows/stage2.jsonl', 'w') as f:
    for l in open(V + '/stage2.jsonl'):
        if json.loads(l)['question_id'] in S: f.write(l)
C = json.load(open(O + '/cand_units.json')); json.dump(dict(src='units', cands={q: C['cands'][q] for q in ok}), open(B + '/cand_units_full.json', 'x'))
json.dump(ok, open(B + '/lists/train_full.json', 'x')); json.dump(ok, open(B + '/lists/train_full_%d.json' % len(ok), 'x')); json.dump([], open(B + '/lists/monitor_none.json', 'x'))
# relation counts through the trainer's loader on the local views (same content as the bundle)
T, rm = GD.load_items(ok, GT.rstrip('/')); cc = collections.Counter(y for it in T for y in it['rel'].values()); tot = sum(cc.values()); fr = [cc[k] / tot for k in range(3)]
summ = dict(n_train=len(ok), removed=rm, rows=n, events=sum(len(it['events']) for it in T), pairs=tot, rel_counts=dict(before=cc[0], causes=cc[1], enables=cc[2]),
            rel_cw_freq=[round((fr[0] / x) ** .5, 4) if x else None for x in fr], by_dataset=dict(collections.Counter(rows[q]['dataset'] for q in ok)))
json.dump(summ, open(B + '/data_summary.json', 'x'), indent=1); print(json.dumps({k: v for k, v in summ.items() if k != 'by_dataset'}))
