"""Training-data freeze, step 3: the training data folder of a freeze dir. python bundle.py <freeze dir>
Final list = <freeze>/verify.json 'ok' (pre_verify minus loader / decode failures, written by the decode check of step 2). Writes <freeze>/bundle/:
rows/fulltrace.jsonl (the rows of the final list; video_path = the local video file), rows/stage2.jsonl, ftaux/ + gt/ (real files),
cand_units_full.json, lists/train_full.json (+ train_full_<n>.json), lists/monitor_none.json ([]), data_summary.json (relation class counts
via the trainer's loader + rel_cw freq as DB.rel_class_weights). <freeze>/bundle is the training data folder of
spark_g/scripts/train_grounding.sh (configs/paths.yaml key sparkg_data_dir)."""
import collections, json, os, shutil, sys
O = sys.argv[1]; B = O + '/bundle'; os.makedirs(B + '/rows'); os.makedirs(B + '/ftaux'); os.makedirs(B + '/gt'); os.makedirs(B + '/lists')
V = O + '/views'; GT = O + '/gt/';   # the freeze's GT dir (overlay applied)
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
os.environ.update(C2_DATA=V + '/fulltrace.jsonl', C2_S2=V + '/stage2.jsonl', C2_FTAUX=V + '/ftaux')
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))   # spark_g/
import g1_data as GD
T, rm = GD.load_items(ok, GT.rstrip('/')); cc = collections.Counter(y for it in T for y in it['rel'].values()); tot = sum(cc.values()); fr = [cc[k] / tot for k in range(3)]
summ = dict(n_train=len(ok), removed=rm, rows=n, events=sum(len(it['events']) for it in T), pairs=tot, rel_counts=dict(before=cc[0], causes=cc[1], enables=cc[2]),
            rel_cw_freq=[round((fr[0] / x) ** .5, 4) if x else None for x in fr], by_dataset=dict(collections.Counter(rows[q]['dataset'] for q in ok)))
json.dump(summ, open(B + '/data_summary.json', 'x'), indent=1); print(json.dumps({k: v for k, v in summ.items() if k != 'by_dataset'}))
