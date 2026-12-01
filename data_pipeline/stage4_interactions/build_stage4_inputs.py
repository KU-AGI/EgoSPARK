"""Labels, step 1 (after stages 4 and 5): the per-question inputs of g1_gt.py, from the outputs of stages 1-3 and 5.

For every listed question, from its stage-3 key units (<key_units_dir>/<qid>_key_units.json), the SAM 2.1 tracks of its
video (<tracks_dir>/<video>_sam2_tracks.json, after dedup + identity fix), its stage-5 relation file
(<relations_dir>/<qid>_relations.json; needed when the question has more than one key unit) and the video index
(fps, frame count):
  labels/<qid>.json   the aux label read by g1_gt.py (aux_labels_dir):
      fps, num_frames, video, tokens [[fa, fb|null, ta, tb|null], ...] = the input frame pairs (context_frames of
      src/data/video.py at 4 fps: a pair of native frames every 0.5 s; times = frame / fps),
      events [{id, key_unit, interval, native, frames, tracks: [{track_id, roles, boxes {frame: box}, absent, unknown}]}]
      (boxes 0-1000 = round(pixel / size * 1000), valid boxes only, on the input frames inside the event),
      relevance, boundary, overflow, role_boxes, role_empty, relations {status, labels [[i, j, 0|1 causes|2 enables]]}
  fulltrace.jsonl     one row per built question (fulltrace_rows): question_id, video, video_path, fps, frame_ids,
      question, gt_answer, dataset, user_text and gt_evidence (= target) with one block per event,
      <event id="Ek"><start>s</start><end>e</end><description>text</description></event>
  stage2.jsonl        the dependency rows: target '<grounding>\\n<relation>Ei causes|enables Ej</relation>...</grounding>'
  ftaux/<qid>.json    {question_id, video, fps, tokens, patch_ts}  (the token grid for the SPARK-G loader)
  summary.json, errors.json

Rules (unchanged from the builders that made the paper labels):
  events   = all key units of the question in time order (start, end, id); events without an interaction-proxy segment
             (a hand box overlapping a target box, or hand-tool and tool-target overlaps, on the input frames of the event)
             are dropped and the rest renumbered E1..; a question with no event left is skipped ('no event with an
             interaction')
  relations: with more than one key unit, the relation file must exist, have status 'ok' and list the same key units
             (id, start_sec, end_sec, caption, roles); causes / enables edges between kept events, every other pair 0
  video    = the video of the key-units file (the question record's video when the file has none); fps / frame count
             from the video index
  event text (--event_text):
    caption   description = the key-unit caption, times = '{:.1f}' of the event interval (default; the rule of every
              label build after the first 8k questions)
    sentence  description = the first sentence of the caption without track ids, times rounded to 0.1 s with end > start,
              events ordered by interval (the rule of the first 8k questions)

    python build_stage4_inputs.py --qids /path/to/question_ids.json --out_dir /path/to/stage4_inputs [--workers 16]
then aux_labels_dir = <out_dir>/labels and fulltrace_rows = <out_dir>/fulltrace.jsonl (configs/paths.yaml) for g1_gt.py.
Defaults: --root train_gt_root (questions <root>/train_questions*.json, video index <root>/videos*.json, videos
<root>/videos/<video>.mp4), --key_units_dir train_key_units_dir, --tracks_dir train_tracks_dir, --relations_dir
train_relations_dir (several directories separated by os.pathsep are searched in order).
"""
import argparse
import glob
import json
import math
import os
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))  # repo root
from egospark_paths import path  # noqa: E402
from src.data.video import context_frames  # noqa: E402
from src.data.temporal_evidence import serialize  # noqa: E402

ROLES = ('hand', 'tool', 'target')
REL = {'causes': 1, 'enables': 2}
GAP_TOK = 1
KU = TRK = VID = None   # location patterns, set by configure()
RELS = []


def configure(key_units_dir, tracks_dir, relations_dirs, root):
    global KU, TRK, VID, RELS
    KU = os.path.join(key_units_dir, '{}_key_units.json')
    TRK = os.path.join(tracks_dir, '{}_sam2_tracks.json')
    RELS = [os.path.join(d, '{}_relations.json') for d in relations_dirs]
    VID = os.path.join(root, 'videos', '{}.mp4')


# ---------------------------------------------------------------------------------------------- SAM 2.1 tracks
def valid_track_box(box):
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(type(x) in (int, float) and math.isfinite(x) for x in box)
            and 0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000)


def load_tracks(path):
    """{track id: {native frame: box 0-1000}}, normalized as build_role_sft_traces.tracking_data"""
    with open(path) as f:
        tracking = json.load(f)
    w, h = tracking['width'], tracking['height']
    tracks = {}
    for frame in tracking['frames']:
        f = int(frame['frame_idx'])
        for row in frame['tracks']:
            if row.get('active', True) and row.get('bbox'):
                x0, y0, x1, y1 = row['bbox']
                box = [round(x0 / w * 1000), round(y0 / h * 1000), round(x1 / w * 1000), round(y1 / h * 1000)]
                if valid_track_box(box):
                    tracks.setdefault(row['track_id'], {})[f] = box
    return tracks


# ---------------------------------------------------------------------------------------------- aux label
def valid_box(b):
    return (isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(x, (int, float)) for x in b)
            and 0 <= b[0] < b[2] <= 1000 and 0 <= b[1] < b[3] <= 1000)


def native_range(s, e, fps):
    return math.ceil(s * fps - .01), math.ceil(e * fps - .01)


def gaps_of(t, centres):
    """gap index of time t: g with c_{g-1} < t <= c_g (gap 0: t <= c_0; gap K: t > c_{K-1}) and its offset"""
    K = len(centres)
    for g in range(K + 1):
        lo = centres[g - 1] if g > 0 else -math.inf
        hi = centres[g] if g < K else math.inf
        if lo < t <= hi:
            if g == 0:
                return g, 1.0
            if g == K:
                return g, 0.0
            return g, min(1., max(0., (t - lo) / (hi - lo)))
    return K, 0.0


def build_label(rec, s):
    """rec {question_id, video, frame_ids}, s = the question's sample (pseudo_sample) -> (aux label, stats)"""
    fps, n, ids = float(s['fps']), int(s['num_frames']), list(rec['frame_ids'])
    tokens = [[ids[i], ids[i + 1] if i + 1 < len(ids) else None] for i in range(0, len(ids), 2)]
    tokens = [[a, b, a / fps, b / fps if b is not None else None] for a, b in tokens]
    centres = [(t[2] + (t[3] if t[3] is not None else t[2])) / 2 for t in tokens]
    tracks = load_tracks(s['provenance']['tracking']['path'])
    life = {tid: (min(fr), max(fr)) for tid, fr in tracks.items() if fr}
    units = {u['id']: u for u in s['key_units']}
    input_frames = [f for t in tokens for f in t[:2] if f is not None]
    events, stats = [], Counter()
    for e in s['evidence']:
        a, b = float(e['t'][0]), float(e['t'][1])
        lo, hi = native_range(a, b, fps)
        frames = [f for f in input_frames if lo <= f < hi]
        u = units[e['key_unit_id']]
        roles = {}
        for r in ROLES:
            for tid in (u.get('roles') or {}).get(r) or []:
                roles.setdefault(tid, set()).add(r)
        tr = []
        for tid, rs in roles.items():
            reviewed = u.get('track_boxes', {}).get(tid) if 'track_boxes' in u else None
            dense = ({round(float(k) * fps): v for k, v in reviewed.items()} if reviewed is not None
                     else tracks.get(tid, {}))
            boxes = {f: dense[f] for f in frames if valid_box(dense.get(f))}
            if not boxes:
                continue
            lf = life.get(tid, (min(boxes), max(boxes)))
            absent = [f for f in frames if f not in boxes and lf[0] <= f <= lf[1]]
            unknown = [f for f in frames if f not in boxes and not lf[0] <= f <= lf[1]]
            tr.append(dict(track_id=tid, roles=sorted(rs), boxes={str(f): v for f, v in boxes.items()},
                           absent=absent, unknown=unknown))
            stats['multi_role_tracks'] += len(rs) > 1
            stats['visible'] += len(boxes)
            stats['absent'] += len(absent)
            stats['unknown'] += len(unknown)
        stats['events'] += 1
        stats['events_no_frame'] += not frames
        stats['tracks'] += len(tr)
        stats['max_tracks_per_event'] = max(stats['max_tracks_per_event'], len(tr))
        events.append(dict(id=e['id'], key_unit=e['key_unit_id'], interval=[a, b], native=[lo, hi], frames=frames,
                           tracks=tr, role_lists={r: [t for t, rs in roles.items() if r in rs] for r in ROLES}))
    rel = [1 if any(ev['native'][0] <= f < ev['native'][1] for ev in events for f in t[:2] if f is not None) else 0
           for t in tokens]
    bnd, over = {'start': [], 'end': []}, {'start': [], 'end': []}
    for kind, idx in (('start', 0), ('end', 1)):
        per = {}
        for ev in events:
            g, off = gaps_of(ev['interval'][idx], centres)
            per.setdefault(g, []).append((ev['interval'][idx], off))
        for g, xs in sorted(per.items()):
            xs.sort()
            if len(xs) > 2:
                over[kind].append(g)
                stats['overflow_' + kind] += 1
                continue
            bnd[kind] += [[g, k, off] for k, (_, off) in enumerate(xs)]
            stats['two_in_gap_' + kind] += len(xs) == 2
    role_boxes, role_empty = {}, {}
    for ev in events:
        for f in ev['frames']:
            rb = role_boxes.setdefault(str(f), {r: [] for r in ROLES})
            for t in ev['tracks']:
                b = t['boxes'].get(str(f))
                if b:
                    for r in t['roles']:
                        rb[r].append(b)
            for r in ROLES:
                if not ev['role_lists'][r]:
                    role_empty.setdefault(str(f), set()).add(r)
    # a role empty in one active event but listed in another active event at the same frame is not empty
    role_empty = {f: sorted(r for r in rs if not any(f_ev for f_ev in events if int(f) in f_ev['frames']
                                                     and f_ev['role_lists'][r]))
                  for f, rs in role_empty.items()}
    role_empty = {f: rs for f, rs in role_empty.items() if rs}
    rp = s['provenance'].get('relation', {}).get('path')
    status = None
    if rp and os.path.exists(rp):
        status = json.load(open(rp)).get('status')
    labels = []
    if status == 'ok' and len(events) >= 2:
        given = {(r['source'], r['target']): REL.get(r['relation'], 0) for r in s.get('relations') or []}
        order = sorted(range(len(events)), key=lambda i: (events[i]['interval'][0], events[i]['interval'][1]))
        for x, i in enumerate(order):
            for j in order[x + 1:]:
                labels.append([i, j, given.get((events[i]['id'], events[j]['id']), 0)])
    stats['relation_status_' + str(status)] += 1
    stats['relation_pairs'] += len(labels)
    for _, _, c in labels:
        stats['relation_label_{}'.format(c)] += 1
    for ev in events:
        ev.pop('role_lists')
    out = dict(question_id=rec['question_id'], video=rec['video'], fps=fps, num_frames=n, tokens=tokens,
               relevance=rel, boundary=bnd, overflow=over, events=events, role_boxes=role_boxes,
               role_empty=role_empty, relations=dict(status=status, labels=labels))
    return out, stats


# ---------------------------------------------------------------------------------------------- events of a question
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.


def segments(frames_ok, tok_of):
    fr = sorted(frames_ok)
    segs, cur = [], []
    for f in fr:
        if cur and tok_of[f] - tok_of[cur[-1]] > 1 + GAP_TOK:
            segs.append(cur)
            cur = []
        cur.append(f)
    if cur:
        segs.append(cur)
    return [(s[0], s[-1]) for s in segs]


def event_units(ev, tok_of):
    frames = [int(f) for f in ev['frames'] if int(f) in tok_of]
    tr = ev['tracks']
    H = [t for t in tr if 'hand' in t['roles']]
    U = [t for t in tr if 'tool' in t['roles']]
    O = [t for t in tr if 'target' in t['roles']]
    ok = lambda t, f: str(f) in t['boxes']
    bx = lambda t, f: t['boxes'][str(f)]
    units = []
    for h in H:
        for o in O:
            if o is h:
                continue
            q = [f for f in frames if ok(h, f) and ok(o, f) and iou(bx(h, f), bx(o, f)) > 0]
            units += [(a, b, (('hand', h), ('target', o))) for a, b in segments(q, tok_of)]
            for u in U:
                if u is h or u is o:
                    continue
                q = [f for f in frames if ok(h, f) and ok(u, f) and ok(o, f)
                     and iou(bx(h, f), bx(u, f)) > 0 and iou(bx(u, f), bx(o, f)) > 0]
                units += [(a, b, (('hand', h), ('tool', u), ('target', o))) for a, b in segments(q, tok_of)]
    units.sort(key=lambda x: (x[0], x[1], len(x[2])))
    return units, H, U, O


def relation_file(q):
    for p in RELS:
        p = p.format(q)
        if os.path.exists(p):
            return p
    return None


def pseudo_sample(job, units, fps, n, frame_ids, rel_path, rel_edges):
    ev = [dict(id='E{}'.format(i + 1), key_unit_id=u['id'], t=[float(u['start_sec']), float(u['end_sec'])])
          for i, u in enumerate(units)]
    idm = {u['id']: 'E{}'.format(i + 1) for i, u in enumerate(units)}
    rels = [dict(source=idm[e['source']], target=idm[e['target']], relation=e['relation'])
            for e in rel_edges if e['source'] in idm and e['target'] in idm]
    prov = dict(tracking=dict(path=TRK.format(job['video'])))
    if rel_path:
        prov['relation'] = dict(path=rel_path)
    return dict(question_id=job['question_id'], fps=fps, num_frames=n, frame_ids=frame_ids, key_units=units,
                evidence=ev, relations=rels, provenance=prov)


def build_one(job, meta, ku):
    """job {question_id, video, ...}, meta {fps, frames} of the video, ku = the key-units file -> (label, kept units, stats)"""
    q = job['question_id']
    units = sorted(ku['key_units'], key=lambda u: (u['start_sec'], u['end_sec'], u['id']))
    fps, n = float(meta['fps']), int(meta['frames'])
    frame_ids = context_frames(n, fps, 4.0)
    rel_path, edges = None, []
    if len(units) > 1:
        rel_path = relation_file(q)
        if not rel_path:
            raise ValueError('no relation file')
        ann = json.load(open(rel_path))
        if ann.get('status') != 'ok':
            raise ValueError('relation status ' + str(ann.get('status')))
        fields = ('id', 'start_sec', 'end_sec', 'caption', 'roles')
        sig = lambda us: sorted([{k: u.get(k) for k in fields} for u in us], key=lambda u: u['id'])
        if sig(ann['key_units']) != sig(ku['key_units']):
            raise ValueError('relation nodes differ from key units')
        edges = [e for e in ann['relations'] if e.get('relation') in ('causes', 'enables')]
    rec = dict(question_id=q, video=job['video'], frame_ids=frame_ids)

    def labels_of(us):
        return build_label(rec, pseudo_sample(job, us, fps, n, frame_ids, rel_path, edges))

    lab, _ = labels_of(units)
    tok_of = {int(f): k for k, t in enumerate(lab['tokens']) for f in t[:2] if f is not None}
    keep = [u for u, ev in zip(units, lab['events']) if event_units(ev, tok_of)[0]]
    st = Counter(units=len(units), dropped_no_interaction=len(units) - len(keep))
    if not keep:
        raise ValueError('no event with an interaction')
    if len(keep) != len(units):
        lab, _ = labels_of(keep)
    if len(keep) > 1 and lab['relations']['status'] != 'ok':
        raise ValueError('relation labels missing after filtering')
    st['events'] = len(lab['events'])
    return lab, keep, st


# ---------------------------------------------------------------------------------------------- rows
def describe(caption):
    c = re.sub(r'\s*\((?:[HUO]_\d+(?:,\s*)?)+\)', '', caption or '').strip()
    s = re.split(r'(?<=[.!?])\s+', c)[0].strip()
    s = s.rstrip('.') + '.'
    return s.replace('<', '(').replace('>', ')')


def events_of(lab, U):
    out = []
    for e in sorted(lab['events'], key=lambda e: (e['interval'][0], e['interval'][1])):
        s, t = round(e['interval'][0] + 1e-9, 1), round(e['interval'][1] + 1e-9, 1)
        if t <= s:
            t = round(s + 0.1, 1)
        out.append([s, t, describe(U[e['key_unit']]['caption'])])
    return [('E{}'.format(i + 1), s, t, d) for i, (s, t, d) in enumerate(out)]


def evidence_text(lab, ku, mode):
    """<evidence> text of the kept events (see --event_text)"""
    cap = {u['id']: u['caption'] for u in ku['key_units']}
    if mode == 'sentence':
        return serialize(events_of(lab, {u['id']: u for u in ku['key_units']}))
    ev = lab['events']
    return '<evidence>\n' + ''.join('  <event id="{}">\n    <start>{:.1f}</start>\n    <end>{:.1f}</end>\n    <description>{}</description>\n  </event>\n'.format(
        e['id'], e['interval'][0], e['interval'][1], cap[e['key_unit']]) for e in ev) + '</evidence>'


def rows_of(job, lab, ku, mode):
    """(fulltrace row, stage-2 row, ftaux record) of one question"""
    q = job['question_id']; ev = lab['events']; ids = [e['id'] for e in ev]; name = {1: 'causes', 2: 'enables'}
    gt = evidence_text(lab, ku, mode)
    row = dict(question_id=q, type='orig', rollout=0, schema='fulltrace_v1', dataset=job.get('dataset'), question=job['question'], gt_answer=job['answer'],
               video=job['video'], video_path=VID.format(job['video']), mask_spec=dict(mode=None, blank_frames=[], regions=[]),
               frame_ids=context_frames(int(lab['num_frames']), float(lab['fps']), 4.0), fps=lab['fps'], num_frames=lab['num_frames'],
               quality_score=3, n_events=len(ev), split='train', user_text='Question: ' + job['question'], gt_evidence=gt, target=gt, target_original=gt)
    rel = ''.join('<relation>{} {} {}</relation>\n'.format(ids[i], name[c], ids[j]) for i, j, c in lab['relations'].get('labels', []) if c in name)
    s2 = dict(question_id=q, target='<grounding>\n' + rel + '</grounding>')
    ax = dict(question_id=q, video=lab['video'], fps=lab['fps'], tokens=lab['tokens'],
              patch_ts=[round((a[2] + (a[3] if a[3] is not None else a[2])) / 2, 1) for a in lab['tokens']])
    return row, s2, ax


# ---------------------------------------------------------------------------------------------- driver
def work(args):
    job, meta, out_dir, mode = args
    q = job['question_id']
    try:
        ku = json.load(open(KU.format(q)))
        lab, keep, st = build_one(job, meta, ku)
        row, s2, ax = rows_of(job, lab, ku, mode)
    except Exception as e:  # noqa: BLE001
        return q, None, None, '{}: {}'.format(type(e).__name__, e)
    with open(os.path.join(out_dir, 'labels', q + '.json'), 'w') as f:
        json.dump(lab, f)
    with open(os.path.join(out_dir, 'ftaux', q + '.json'), 'w') as f:
        json.dump(ax, f)
    return q, (row, s2), st, None


def merged(files, key=None):
    """records of several json files, first occurrence wins: dict files are merged by key, list files by record[key]"""
    out = {}
    for fn in files:
        d = json.load(open(fn))
        for k, v in (d.items() if isinstance(d, dict) else ((x[key], x) for x in d)):
            out.setdefault(k, v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--qids', required=True, help='json list of question ids')
    ap.add_argument('--out_dir', required=True, help='new output directory')
    ap.add_argument('--root', default=None, help='pipeline output root (default: train_gt_root)')
    ap.add_argument('--questions', nargs='*', default=None, help='question record files (default: <root>/train_questions*.json, sorted)')
    ap.add_argument('--videos', nargs='*', default=None, help='video index files with fps / frames (default: <root>/videos*.json, sorted)')
    ap.add_argument('--key_units_dir', default=None, help='stage-3 key units (default: train_key_units_dir)')
    ap.add_argument('--tracks_dir', default=None, help='SAM 2.1 tracks after dedup + identity fix (default: train_tracks_dir)')
    ap.add_argument('--relations_dir', default=None, help='stage-5 relation files, several separated by os.pathsep (default: train_relations_dir)')
    ap.add_argument('--event_text', default='caption', choices=['caption', 'sentence'], help='description / time rule of gt_evidence (see the module docstring)')
    ap.add_argument('--workers', type=int, default=16, help='worker processes; each holds the tracks of one video in memory (several GB for the longest videos)')
    a = ap.parse_args()
    root = a.root or path('train_gt_root')
    configure(a.key_units_dir or path('train_key_units_dir'), a.tracks_dir or path('train_tracks_dir'),
              (a.relations_dir or path('train_relations_dir')).split(os.pathsep), root)
    if os.path.exists(os.path.join(a.out_dir, 'summary.json')):
        raise SystemExit('{} exists: use a new out_dir'.format(a.out_dir))
    os.makedirs(os.path.join(a.out_dir, 'labels'), exist_ok=True); os.makedirs(os.path.join(a.out_dir, 'ftaux'), exist_ok=True)
    qr = merged(a.questions if a.questions is not None else sorted(glob.glob(os.path.join(root, 'train_questions*.json'))), 'question_id')
    index = merged(a.videos if a.videos is not None else sorted(glob.glob(os.path.join(root, 'videos*.json'))))
    qids = json.load(open(a.qids))
    jobs, errors, err_ex = [], Counter(), {}
    for q in qids:
        p = KU.format(q)
        if q not in qr or not os.path.exists(p):
            errors['no question record or key units'] += 1; err_ex[q] = 'no question record or key units'; continue
        kv = json.load(open(p)).get('video') or qr[q]['video']   # the video of the key units (EgoPlan: the per-question clip)
        if kv not in index:
            errors['no video index entry'] += 1; err_ex[q] = 'no video index entry: ' + kv; continue
        jobs.append((dict(qr[q], video=kv), index[kv], a.out_dir, a.event_text))
    tot, rows = Counter(), []
    with ProcessPoolExecutor(a.workers) as ex:
        for q, r, st, err in ex.map(work, jobs, chunksize=16):
            if err:
                k = err.split(':')[0] + ':' + err.split(':')[1][:40] if ':' in err else err
                errors[k] += 1
                err_ex[q] = err
                continue
            rows.append(r)
            tot.update(st)
    with open(os.path.join(a.out_dir, 'fulltrace.jsonl'), 'w') as ff, open(os.path.join(a.out_dir, 'stage2.jsonl'), 'w') as fs:
        for row, s2 in rows:
            ff.write(json.dumps(row) + '\n'); fs.write(json.dumps(s2) + '\n')
    summary = dict(qids=a.qids, requested=len(qids), built=len(rows), errors=dict(errors), counts=dict(tot), event_text=a.event_text)
    json.dump(err_ex, open(os.path.join(a.out_dir, 'errors.json'), 'w'), indent=1)
    json.dump(summary, open(os.path.join(a.out_dir, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
