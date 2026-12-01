"""Training-data freeze, step 1 = question list + structural sanity filter + loader views + candidate units
(steps 2 and 3 = bundle.py: the loader and video check, verify.json, then the training data folder).
python freeze.py <out dir (new)> [<question list>]
  <question list> (optional): a JSON list of question ids or a .jsonl with question_id per line (e.g. the released train.jsonl);
  candidates are then restricted to these questions. Pass the released train.jsonl to reproduce the paper's training list.
Inputs (configs/paths.yaml): train_gt_root (pipeline output of the training split: train_questions*.json, gebd/, caption_merge/units/),
train_token_gt_dir (per-question action-set GT of g1_gt.py, <qid>.json), train_annotations (training question pool), fulltrace_rows /
stage2_rows / ftaux_dir (the stage-4 inputs of data_pipeline/stage4_interactions/build_stage4_inputs.py: <out>/fulltrace.jsonl,
<out>/stage2.jsonl, <out>/ftaux/), test_annotations (evaluation questions), test_gt_root (videos.json of the evaluation split's pipeline)
and test_pipeline_questions (question list of the evaluation split's pipeline).
Candidates = every training-ready GT (<qid>.json in train_token_gt_dir, not .removed.json) whose recording keys (keys(): full source
path, LEMMA recording, HoloAssist folder, CaptainCook id, EgoPER clip, Ego4D uuid; from the pool annotation video_path + train_questions
video_path + the pipeline source video) do not meet the recordings of the evaluation questions (test_annotations and
test_pipeline_questions) and whose video is not a video of the evaluation split's pipeline.
NO filtering by event count, duration or position. Structural checks (HARD -> quarantine.json, SOFT -> reported only):
  rows      HARD missing fulltrace row / stage2 row / ftaux file; row video != GT video; EgoPlan-Bench GT on the grouped clip although
            the per-question epq_ clip has units (KEEP_EGOPLAN_GROUPED=1 keeps it on the epq_ units)
  dup       HARD qid twice in the rows with different content; same (video, normalised question) under 2 qids (later qid quarantined)
  interval  HARD start >= end, non-finite, start < -0.5 or end > duration + 1.0 (gebd duration)
  boxes     HARD box not 4 finite numbers or x2 <= x1 or y2 <= y1;  SOFT coordinate < -2 or > 8192
  tracks    HARD box key not a member of the action; token index outside the token grid; token without frames entry; GT event old_id not an
            event of the row trace; action without any member;  SOFT same id in two roles of one action; hand role id not H_*; non-hand
            role id H_*; token time outside the event interval (> .5 s)
  relation  HARD relation endpoint not an event of the row trace;  SOFT relation in reverse id order (ignored by the loader); endpoint
            event dropped from the GT (pair ignored by the loader)
  cand      HARD missing caption_merge units or gebd long json / duration <= 0;  local video file missing
Outputs: lists/candidates.json, lists/pre_verify.json (= candidates - quarantine), quarantine.json {q: [reasons]}, sanity_report.json,
views/{fulltrace.jsonl,stage2.jsonl,ftaux/} (rows of pre_verify only), gt/ (symlinks to the GT files),
cand_units.json ({src: 'units', cands: {qid: {video, dur, bt}}}, bt = merged-unit starts after the first), lists/excluded_test_overlap.json."""
import collections, glob, json, math, os, re, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))  # repo root
from egospark_paths import path  # noqa: E402
O = sys.argv[1]; os.makedirs(O); os.makedirs(O + '/lists'); os.makedirs(O + '/views/ftaux')
R = os.path.join(path('train_gt_root'), ''); G = os.path.join(path('train_token_gt_dir'), '')
# ------------------------------------------------------------------ recording keys
A = json.load(open(path('train_annotations'))); meta = {}
for f in glob.glob(R + 'train_questions*.json'):
    for x in json.load(open(f)): meta.setdefault(x['question_id'], x)
def pq(a):
    for pat, pre in ((r'EgoTaskQA/k1r1:EgoTaskQA:(\d+)$', 'EgoTaskQA_'), (r'ProcObject/k1r1:ProcObject:(\d+)$', 'ProcObject-10K_'), (r'EgoPlan-IT/egoplan_it:EgoPlan-Bench/(\d+)$', 'EgoPlan-Bench_')):
        m = re.match(pat, a['id'])
        if m: return pre + m.group(1)
    return re.sub(r'[^A-Za-z0-9._+-]', '-', a['id'].replace('/', '_'))
UU = re.compile(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}')
def keys(path, ds=''):
    p = re.sub(r'\.(mp4|MP4|mkv|webm)$', '', (path or '').rstrip('/')); b = p.split('/')[-1]; k = {'path:' + p}
    if 'EgoTaskQA' in (path or '') or ds == 'EgoTaskQA': k.add('lemma:' + b.split('_P')[0])
    if '/holoassist/' in p.lower(): k.add('holo:' + p.split('/holoassist/')[1].split('/')[0].lower()) if p.lower().split('/holoassist/')[1] else None
    if 'captain_cook' in p.lower(): m = re.match(r'(\d+_\d+)', b); k |= {'cc:' + m.group(1)} if m else set()
    if 'EgoPER' in p: k.add('egoper:' + b)
    k |= {'uuid:' + u for u in UU.findall(p)}
    k.discard('path:'); return k
T5 = json.load(open(path('test_annotations'))); TK = set()
for x in T5: TK |= keys(x.get('video_path'), x.get('dataset', ''))
te = json.load(open(path('test_gt_root', 'videos.json'))); TQ = json.load(open(path('test_pipeline_questions')))
for x in TQ: TK |= keys(te[x['video']]['source_video'], x['dataset']); TK |= keys(x.get('video_path') or '', x['dataset'])
TVID = set(te)   # test pipeline video names (extra exact-name check)
pool = {}
for a in A: pool.setdefault(pq(a), a)
# ------------------------------------------------------------------ GT (g1_gt.py) + rows (build_stage4_inputs.py)
GA = os.listdir(G); GT = sorted(f[:-5] for f in GA if f.endswith('.json') and not f.endswith('.removed.json') and f != 'summary.json')   # summary.json: g1_gt.py run summary
def gpath(q): return G + q + '.json'
RW, S2, GTS = {}, {}, set(GT)
for l in open(path('fulltrace_rows')):
    r = json.loads(l); q = r['question_id']
    if q not in GTS: continue
    if q in RW and json.dumps(RW[q], sort_keys=True) != json.dumps(r, sort_keys=True): RW[q] = 'CONFLICT'
    elif q not in RW: RW[q] = r
for l in open(path('stage2_rows')):
    r = json.loads(l); q = r['question_id']
    if q in GTS: S2.setdefault(q, r)
def ftaux_path(q): return os.path.join(path('ftaux_dir'), q + '.json')
KEEP_EPG = os.environ.get('KEEP_EGOPLAN_GROUPED', '0') == '1'
Q = collections.defaultdict(list); soft = collections.defaultdict(list); cnt = collections.Counter(); scnt = collections.Counter()
def hard(q, why): Q[q].append(why); cnt[why.split(':')[0]] += 1
def sft(q, why): soft[q].append(why); scnt[why.split(':')[0]] += 1
# ------------------------------------------------------------------ test overlap
excl_overlap, notpool = [], []
for q in GT:
    a = pool.get(q); m = meta.get(q) or {}; ds = (a or {}).get('dataset') or m.get('dataset', ''); tk = set()
    if a: tk |= keys(a.get('video_path'), ds)
    else: notpool.append(q)
    if m.get('video_path'): tk |= keys(m['video_path'], ds)
    r = RW.get(q)
    if isinstance(r, dict) and r.get('video') in TVID: tk.add('TESTVIDEO')
    if tk & (TK | {'TESTVIDEO'}): excl_overlap.append(q)
EXO = set(excl_overlap); cands = [q for q in GT if q not in EXO]
if len(sys.argv) > 2:   # optional restriction to a given question list
    ONLY = {json.loads(l)['question_id'] for l in open(sys.argv[2]) if l.strip()} if sys.argv[2].endswith('.jsonl') else set(json.load(open(sys.argv[2])))
    cands = [q for q in cands if q in ONLY]
# ------------------------------------------------------------------ structural checks
EVR = re.compile(r'<event id="(E\d+)">'); RELR = re.compile(r'<relation>(E\d+) (causes|enables) (E\d+)</relation>')
def fin(x): return isinstance(x, (int, float)) and math.isfinite(x)
dur = {}; CU = {}; seen_qv = {}
for q in cands:
    r = RW.get(q); s2 = S2.get(q); g = json.load(open(gpath(q)))
    if r is None: hard(q, 'rows:no_fulltrace_row'); continue
    if r == 'CONFLICT': hard(q, 'dup:conflicting_rows_in_source'); continue
    if s2 is None: hard(q, 'rows:no_stage2_row')
    if not os.path.exists(ftaux_path(q)): hard(q, 'rows:no_ftaux')
    if r.get('video') != g.get('video'): hard(q, 'rows:video_mismatch')
    if not os.path.exists(r['video_path']): hard(q, 'cand:local_video_missing')
    k = (r.get('video'), re.sub(r'\W+', ' ', (r.get('question') or '').lower()).strip(), re.sub(r'\W+', ' ', str(r.get('gt_answer') or '').lower()).strip())
    if k in seen_qv: hard(q, 'dup:same_video_question_answer_as:' + seen_qv[k])
    elif k[:2] in seen_qv: sft(q, 'dup:same_video_question_other_answer')
    else: seen_qv[k] = q
    if k[:2] not in seen_qv: seen_qv[k[:2]] = q
    v = g['video']
    if q.startswith('EgoPlan-Bench_') and not v.startswith('epq_') and os.path.exists(f'{R}caption_merge/units/epq_{q}_units.json'):
        # GT built on the grouped clip although key units / captions / tracks ran on the per-question epq_ clip (time base offset = epq slice start;
        # the grouped clip also shows frames after the observation frame). Units for candidates exist only for the epq clip.
        if not KEEP_EPG: hard(q, 'rows:egoplan_gt_on_grouped_clip'); continue
        v = 'epq_' + q
    try:
        D = float(json.load(open(f'{R}gebd/{v}_long.json'))['duration']); U = json.load(open(f'{R}caption_merge/units/{v}_units.json'))['units']
        assert D > 0; CU[q] = dict(video=v, dur=D, bt=sorted(float(u['start_sec']) for u in U[1:] if 0 < float(u['start_sec']) < D)); dur[q] = D
    except Exception as e: hard(q, 'cand:units_or_gebd:' + type(e).__name__); D = None
    rid = EVR.findall(r.get('gt_evidence') or ''); rids = set(rid); ntok = len(g['tokens']); tt = {i: g['tokens'][i] for i in range(ntok)}
    for e in g['events']:
        st_, en_ = e.get('start'), e.get('end')
        if not (fin(st_) and fin(en_)) or st_ >= en_: hard(q, 'interval:bad_start_end'); continue
        if st_ < -.5 or (D is not None and en_ > D + 1.): hard(q, 'interval:outside_video')
        if e['old_id'] not in rids: hard(q, 'tracks:gt_event_not_in_row_trace')
        for x in e['actions']:
            mem = {r_: list(x.get(r_) or []) for r_ in ('hand', 'tool', 'target')}; allm = [m_ for L in mem.values() for m_ in L]
            if not allm: hard(q, 'tracks:action_without_members')
            if len(set(allm)) < len(allm): sft(q, 'tracks:id_in_two_roles')
            if any(not m_.startswith('H_') for m_ in mem['hand']): sft(q, 'tracks:hand_role_not_H')
            if any(m_.startswith('H_') for m_ in mem['tool'] + mem['target']): sft(q, 'tracks:H_id_in_object_role')
            for tk_ in x.get('tokens', []):
                if not (isinstance(tk_, int) and 0 <= tk_ < ntok): hard(q, 'tracks:token_out_of_grid'); continue
                if str(tk_) not in (x.get('frames') or {}): hard(q, 'tracks:token_without_frames')
                t0, t1 = (tt[tk_] + [None, None, None, None])[2:4]
                if not (fin(t0) and fin(t1)): sft(q, 'tracks:token_time_missing')
                elif t1 < st_ - .5 or t0 > en_ + .5: sft(q, 'tracks:token_outside_event')
            for kk, bb in (x.get('boxes') or {}).items():
                for mid, b in bb.items():
                    if mid not in allm: hard(q, 'tracks:box_for_non_member')
                    if not (isinstance(b, (list, tuple)) and len(b) == 4 and all(fin(z) for z in b)) or b[2] <= b[0] or b[3] <= b[1]: hard(q, 'boxes:invalid'); continue
                    if min(b) < -2 or max(b) > 8192: sft(q, 'boxes:coord_out_of_range')
    if s2 is not None:
        old = {e['old_id'] for e in g['events']}; pos = {x: i for i, x in enumerate(rid)}
        for a_, t_, b_ in RELR.findall(s2['target']):
            if a_ not in rids or b_ not in rids: hard(q, 'relation:endpoint_not_in_trace'); continue
            if pos[a_] > pos[b_]: sft(q, 'relation:reverse_order_ignored')
            if a_ not in old or b_ not in old: sft(q, 'relation:endpoint_dropped_in_gt')
QD = {q: sorted(set(v)) for q, v in Q.items()}; pre = [q for q in cands if q not in QD]
# ------------------------------------------------------------------ views (pre_verify only)
P = set(pre)
with open(O + '/views/fulltrace.jsonl', 'w') as ff, open(O + '/views/stage2.jsonl', 'w') as fs:
    for q in pre:
        ff.write(json.dumps(RW[q]) + '\n'); fs.write(json.dumps(S2[q]) + '\n'); os.symlink(ftaux_path(q), O + '/views/ftaux/' + q + '.json')
json.dump(dict(src='units', cands={q: CU[q] for q in pre}), open(O + '/cand_units.json', 'x'))
os.makedirs(O + '/gt')
for q in pre: os.symlink(gpath(q), O + '/gt/' + q + '.json')   # the GT dir of this freeze; the decode check and bundle.py read it
json.dump(cands, open(O + '/lists/candidates.json', 'x')); json.dump(pre, open(O + '/lists/pre_verify.json', 'x')); json.dump(QD, open(O + '/quarantine.json', 'x'), indent=0)
json.dump(sorted(excl_overlap), open(O + '/lists/excluded_test_overlap.json', 'x'))
ds = collections.Counter(RW[q]['dataset'] for q in pre)
rep = dict(gt_ready=len(GT), excluded_test_overlap=len(excl_overlap), gt_not_in_pool=len(notpool), gt_not_in_pool_kept=sum(q not in EXO and q not in QD for q in notpool), candidates=len(cands),
           quarantined=len(QD), pre_verify=len(pre), hard_counts=dict(cnt), soft_counts=dict(scnt), soft_questions=sum(1 for q in soft if q in P),
           by_dataset=dict(ds), soft_examples={k: [q for q in soft if any(x.startswith(k) for x in soft[q])][:5] for k in scnt})
json.dump(rep, open(O + '/sanity_report.json', 'x'), indent=1); json.dump(soft, open(O + '/soft_flags.json', 'x'))
print(json.dumps({k: rep[k] for k in rep if k not in ('soft_examples', 'by_dataset')}, indent=1))
