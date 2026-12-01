"""Labels, step 2: the per-question interaction label (version action_set_v3j_token), by the stage-4 rules.
Inputs: the g1_parse.py output (<parse dir>/<qid>.json), the per-question aux label (events with their key unit, the
input frames / tokens, track boxes normalized to 0-1000), the full-trace rows (the event text:
<event id><start><end><description>) and the SAM 2.1 tracks for action members that have no box in the aux label.
Rules: a key unit with no complete action (a hand and a target, valid ids) -> event removed; a question with no event ->
sample removed (<qid>.removed.json); event ids renumbered in order (old_id kept); relations are kept between the
remaining events (by the consumers of the label, through old_id).
Interaction tokens: a token (input frame pair) qualifies when in either frame a target of the set overlaps (box IoU > 0)
a tool or hand of the set; no minimum; consecutive tokens = one segment. status: ok | no_overlap (no qualifying token) |
missing_track (a member has no box in the event).

Default inputs (config keys): aux_labels_dir (<qid>.json), fulltrace_rows (jsonl with question_id, gt_evidence, video),
train_tracks_dir (<video>_sam2_tracks.json). Environment overrides: G1_LAB (aux label pattern, {} = question id),
G1_FT (full-trace rows), G1_TR (tracks pattern, {} = video), G1_NO_TR=1 (only the boxes of the aux label),
G1_PAR (worker processes, default 16).
build_stage4_inputs.py (this folder) makes the aux labels (<out_dir>/labels) and the full-trace rows (<out_dir>/fulltrace.jsonl)
from the key units, the SAM 2.1 tracks and the relation files.

    python g1_gt.py /path/to/interaction_parse /path/to/interaction_gt /path/to/question_ids.json [more lists ...]
"""
import collections, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))  # repo root
from egospark_paths import path  # noqa: E402


def _input(env, key, pattern=None):
    """the environment override env, else the config key (joined with pattern)"""
    if env in os.environ:
        return os.environ[env]
    return os.path.join(path(key), pattern) if pattern else path(key)


LAB = _input('G1_LAB', 'aux_labels_dir', '{}.json'); FT = _input('G1_FT', 'fulltrace_rows'); TR = _input('G1_TR', 'train_tracks_dir', '{}_sam2_tracks.json')
VERSION = 'action_set_v3j_token'; ROLES = ('hand', 'tool', 'target')
EV = re.compile(r'<event id="(E\d+)">\s*<start>([\d.]+)</start>\s*<end>([\d.]+)</end>\s*<description>(.*?)</description>', re.S)
def ov(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])) > 0
def build(job):
    q, gt_ev, video, pdir, out = job
    pf = os.path.join(pdir, q + '.json'); 
    if not os.path.exists(pf) or not os.path.exists(LAB.format(q)): return q, dict(status='no_input')
    P = json.load(open(pf)); lab = json.load(open(LAB.format(q))); fps = float(lab['fps']); ev_text = {m.group(1): m for m in EV.finditer(gt_ev)}; TK = None
    tok_of = {int(f): k for k, t in enumerate(lab['tokens']) for f in t[:2] if f is not None}; pairs = collections.defaultdict(list)
    for f, k in tok_of.items(): pairs[k].append(f)
    evs = []; st = collections.Counter()
    for e in lab['events']:
        st['events_in'] += 1; u = P['units'].get(e['key_unit'])
        if u is None: st['event_no_parse'] += 1; continue
        if not u['ok']: st['unit_parse_fail'] += 1
        tr = {t['track_id']: {int(f): b for f, b in t['boxes'].items()} for t in e['tracks']}; frames = sorted(int(f) for f in e['frames'] if int(f) in tok_of); acts = []
        for a in u['actions']:
            st['actions_in'] += 1; h, t, g = [list(dict.fromkeys(a.get(x) or [])) for x in ('hand', 'tool', 'target')]; ids = set(u['ids'])
            if any(x not in ids for x in h + t + g): st['action_invalid_id'] += 1; continue
            if not h or not g: st['action_incomplete'] += 1; continue
            if a.get('action', '') not in u['caption']: st['action_not_verbatim'] += 1
            need = [x for x in h + t + g if x not in tr]
            if need and os.environ.get('G1_NO_TR') == '1':   # G1_NO_TR=1: only the boxes of the label (e.g. human-reviewed); members without them stay empty
                for x in need: tr[x] = {}
                need = []
            if need:
                if TK is None:
                    T = json.load(open(TR.format(video))); W, H_ = T['width'], T['height']; TK = {}
                    for fr in T['frames']:
                        if int(fr['frame_idx']) in tok_of:
                            for x in fr['tracks']:
                                if x.get('active', True):
                                    b = x['bbox']; TK.setdefault(x['track_id'], {})[int(fr['frame_idx'])] = [int(b[0] / W * 1000), int(b[1] / H_ * 1000), int(b[2] / W * 1000), int(b[3] / H_ * 1000)]
                for x in need:
                    tr[x] = {f: b for f, b in TK.get(x, {}).items() if f in set(frames)}
            miss = [x for x in h + t + g if not tr[x]]
            toks, picked = [], {}
            byk = collections.defaultdict(list)
            for f in frames: byk[tok_of[f]].append(f)
            for k in sorted(byk):
                fs = sorted(byk[k]); ok = [f for f in fs if any(f in tr[x] and f in tr[y] and ov(tr[x][f], tr[y][f]) for x in g for y in h + t if y != x)]
                if ok: toks.append(k); picked[k] = ok[0]
                else: picked[k] = fs[0]
            seg = []; c = []
            for k in toks:
                if c and k != c[-1] + 1: seg.append(c); c = []
                c.append(k)
            if c: seg.append(c)
            # native record only
            nat = 0
            status = 'missing_track' if miss else ('ok' if toks else 'no_overlap'); st['status_' + status] += 1
            boxes = {}
            for k in sorted(byk):
                f = picked[k]; boxes[k] = {x: tr[x][f] for x in h + t + g if f in tr[x]}
            acts.append(dict(text=a.get('action', ''), hand=h, tool=t, target=g, tokens=toks, segments=seg, status=status, boxes={str(k): v for k, v in boxes.items()}, frames={str(k): picked[k] for k in byk}))
        if not acts: st['event_removed'] += 1; continue
        m = ev_text[e['id']]; evs.append(dict(id='E%d' % (len(evs) + 1), old_id=e['id'], key_unit=e['key_unit'], start=float(m.group(2)), end=float(m.group(3)), description=m.group(4).strip(), actions=acts))
    st['events_out'] = len(evs)
    if not evs: st['sample_removed'] = 1; json.dump(dict(question_id=q, removed=True, stats=st), open(os.path.join(out, q + '.removed.json'), 'w')); return q, dict(status='removed', st=dict(st))
    json.dump(dict(question_id=q, version=VERSION, video=lab['video'], fps=fps, tokens=lab['tokens'], events=evs, stats=st), open(os.path.join(out, q + '.json'), 'w')); return q, dict(status='ok', st=dict(st))
if __name__ == '__main__':
    pdir, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); qs = {q for f in sys.argv[3:] for q in json.load(open(f))}; jobs = []
    for l in open(FT):
        r = json.loads(l)
        if r['question_id'] in qs: jobs.append((r['question_id'], r['gt_evidence'], r['video'], pdir, out))
    S = collections.Counter(); C = collections.Counter()
    with ProcessPoolExecutor(int(os.environ.get('G1_PAR', 16))) as ex:
        for q, o in ex.map(build, jobs, chunksize=8):
            C[o['status']] += 1; S.update(o.get('st', {}))
    print(dict(C)); print(dict(S)); json.dump(dict(version=VERSION, questions=dict(C), counts=dict(S)), open(os.path.join(out, 'summary.json'), 'w'), indent=1)
