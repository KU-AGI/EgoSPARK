"""Build the Hugging Face release files of the EgoSPARK grounding data: train.jsonl (25,894 questions) and eval.jsonl (3,901 questions).
One JSON object per line, the same keys on every line (absent values are null or []):

  question_id, question, answer
  video       clip_id (file stem of the clip), source_path (source video relative to its dataset root, official file names), clip_start /
              clip_end (seconds in the source video; null = the whole source video), source_frames (EgoPlan-Bench: [first, last] EPIC-KITCHENS
              rgb_frames index, 1-indexed, of a frame-folder source; else null),
              fps, num_frames, width, height (of the clip; every time and frame index below is clip-relative),
              num_tokens (length of the label's input token grid: the grid is the first num_tokens frame pairs of
              src.data.video.context_frames(num_frames, fps, 4.0), a trailing single frame being a token of its own)
  source      dataset (question source), source_question_id (id in the source dataset), video_dataset (dataset of the source video)
  grounding   events        [{event_id, start, end, description}]
              interactions  [{interaction_id, event_id, description, participants: [{track_id, role, boxes: [{frame, time, bbox}]}]}]
                            role in hand / tool / target, bbox = [x1, y1, x2, y2] normalized to 0-1000, at most one box per token
                            of the grid ('frame' is a frame of that token; for a token where a target of the interaction overlaps
                            one of its hands or tools, a frame where it does), time = frame / fps (3 decimals)
              dependencies  [{source, target, type}] over every event pair (source earlier), type in causes / enables / before
  meta_info   split, is_gold (eval: one of the 1,639 human-verified (gold) questions; train: false), capability (one of the six
              causal capabilities; eval: the C1-filtered annotation file, train: the training annotation file, 25 questions outside it
              by question type), question_type (type in the source dataset), recording_id, num_events,
              num_interactions, annotation_version

Label sources (config keys of configs/paths.yaml; as used for training and for the paper evaluation):
  train  train_rows (jsonl: question_id, question, gt_answer, dataset, video, num_frames; the training questions),
         train_token_gt_dir (<qid>.json, g1_gt.py labels: events, interactions), train_relation_rows (jsonl: question_id,
         target text with <relation>Ei causes|enables Ej</relation>; ids remapped old_id -> id, pairs whose events were dropped
         removed), every other pair = before; video metadata <train_gt_root>/videos*.json, source questions
         <train_gt_root>/train_questions*.json, capabilities train_annotations
  eval   questions: the 'kept' list of eval_split_file; human-verified (gold) ids: eval_verified_ids
         gold      eval_token_gt_dir (<qid>.json labels) + eval_labels_dir (<qid>.json with relations) (= the evaluation rows)
         non-gold  eval_repaired_gt_dir + eval_repaired_labels_dir (labels rebuilt after repair) when present, else eval_token_gt_dir /
                   eval_labels_dir
         relation ids mapped old_id -> id as the scorer does; pairs without a stored relation = before (overlaps counted);
         video metadata <test_gt_root>/videos.json, questions <test_gt_root>/test_questions.json, capabilities test_annotations
  video_roots: the absolute roots of the source videos on this machine (os.pathsep-separated, most specific first);
         source_path = the path below its root

  python build_hf_jsonl.py --out /path/to/hf_release
"""
import argparse, collections, glob, json, os, re, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))  # repo root
from egospark_paths import path  # noqa: E402

VERSION = '1.0'
CAPS = {'CE': 'causal explanation', 'CF': 'counterfactual', 'H': 'hypothetical', 'A': 'anticipation', 'P': 'planning', 'G': 'goal attribution'}
# test_annotations: the 5,103 evaluation questions after C1 with their capability.
# train_annotations: the 43,800 training-pool questions with capability. Pool ids: as our source_question_id, except
# EgoPlan-IT 'EgoPlan-IT/egoplan_it:EgoPlan-Bench/<n>' and EgoTaskQA / ProcObject 'k1r1:<set>:<index>' (matched by
# question + answer + video). 25 training questions are not in the pool: their capability follows their question type,
# the mapping below (23 EgoPlan-IT P, 1 ProcObject-10K CF, 1 EgoTaskQA G).
TYPE_CAP = {('EgoPlan-Bench', ('egoplan',)): 'P', ('ProcObject-10K', ('counterfactual',)): 'CF', ('ProcObject-10K', ('mistake',)): 'CE',
            ('EgoTaskQA', ('counterfactual',)): 'CF', ('EgoTaskQA', ('explanatory',)): 'CE', ('EgoTaskQA', ('explanatory', 'intent')): 'G',
            ('EgoTaskQA', ('prediction',)): 'A', ('EgoTaskQA', ('prediction', 'intent')): 'A'}
# absolute source-video roots of this machine (config key video_roots) -> path relative to the dataset root (first
# component = dataset folder)
ROOTS = []


def rel_source(p):
    if not ROOTS:
        ROOTS.extend(os.path.join(r, '') for r in path('video_roots').split(os.pathsep) if r)
    for r in ROOTS:
        if p.startswith(r):
            return p[len(r):]
    raise ValueError('unmapped source path: ' + p)


def load_videos(files):
    M, conflict = {}, 0
    for f in files:
        for k, v in json.load(open(f)).items():
            if k in M and (M[k].get('clip_sec'), M[k].get('source_video')) != (v.get('clip_sec'), v.get('source_video')):
                conflict += 1
            M.setdefault(k, v)
    return M, conflict


VIDEO_DS = {'charadesego': 'Charades-Ego', 'egoexo4d': 'Ego-Exo4D'}   # spelling of the source-video dataset across our metadata files
EPIC_FPS = 60    # EPIC-KITCHENS rgb_frames rate our EgoPlan-Bench clips were cut at (prepare_train_videos.EPIC_FPS)
CLIP_FPS = 15


def official_path(rel):
    """our re-encoded EgoTaskQA copy (qa_videos_h264, '|' -> '_') -> the file name of the official release (qa_videos)"""
    if rel.startswith('EgoTaskQA/qa_videos_h264/'):
        stem = os.path.splitext(os.path.basename(rel))[0]
        return 'EgoTaskQA/qa_videos/' + '|'.join(stem.rsplit('_', 3)) + '.mp4'
    return rel


def recording_of(rel):
    """source recording: the source video path without extension (file names repeat across recordings, e.g. HoloAssist
    Video_pitchshift.mp4); EgoTaskQA question videos are intervals <recording>|<start>|<end> of one LEMMA recording"""
    r = os.path.splitext(rel)[0]
    return r.rsplit('|', 2)[0] if rel.startswith('EgoTaskQA/qa_videos/') else r


def video_block(stem, vm, fps, num_frames):
    m = vm[stem]
    rel = official_path(rel_source(m['source_video']))
    cs, sf = m.get('clip_sec'), None
    if str(m.get('source_clip', '')).startswith('ep_'):
        # EgoPlan-Bench: frames [A, B) (15 fps) of the grouped clip ep_<video>_<first>-<last>, which starts at EPIC rgb frame <first>
        # (1-indexed file names) read at 60 fps -> EPIC frames [first + 4A, first + 4B - 1], seconds from (first - 1) / 60
        first = int(m['source_clip'].rsplit('_', 1)[1].split('-')[0]); a, b = int(m['source_start_frame']), int(m['source_end_frame'])
        r = EPIC_FPS // CLIP_FPS
        sf = [first + r * a, first + r * b - 1]
        cs = [(first - 1) / EPIC_FPS + a / CLIP_FPS, (first - 1) / EPIC_FPS + b / CLIP_FPS]
    return dict(clip_id=stem, source_path=rel, clip_start=None if cs is None else round(float(cs[0]), 3),
                clip_end=None if cs is None else round(float(cs[1]), 3), source_frames=sf, fps=float(fps), num_frames=int(num_frames),
                width=m.get('width'), height=m.get('height')), VIDEO_DS.get(m.get('source'), m.get('source'))


def grounding(g, rel, stats):
    """g = action_set_v3j_token label; rel = {(src, tgt): type} for causes / enables / before (ids of g)"""
    fps = float(g['fps'])
    events = sorted(g['events'], key=lambda e: (e['start'], e['end']))
    ev = [dict(event_id=e['id'], start=round(float(e['start']), 3), end=round(float(e['end']), 3), description=e.get('description', ''))
          for e in events]
    inter = []
    for e in events:
        for k, a in enumerate(e.get('actions') or []):
            parts = []
            for role in ('hand', 'tool', 'target'):
                for t in a.get(role) or []:
                    bx = []
                    for tok, d in sorted((a.get('boxes') or {}).items(), key=lambda x: int(x[0])):
                        if t in d and d[t]:
                            fr = int(a['frames'][tok])
                            bx.append(dict(frame=fr, time=round(fr / fps, 3), bbox=[int(round(v)) for v in d[t]]))
                    parts.append(dict(track_id=t, role=role, boxes=bx))
                    stats['participants'] += 1; stats['boxes'] += len(bx)
            inter.append(dict(interaction_id='%s_I%d' % (e['id'], k + 1), event_id=e['id'], description=a.get('text', ''), participants=parts))
    ids = [e['event_id'] for e in ev]
    span = {e['event_id']: (e['start'], e['end']) for e in ev}
    deps = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            src, tgt = a, b                                  # a starts first
            if (a, b) in rel:
                ty = rel[(a, b)]
            elif (b, a) in rel:
                ty = rel[(b, a)]; stats['stored_later_to_earlier_' + ty] += 1
                if ty != 'before':
                    src, tgt = b, a                          # causes / enables are directed: stored direction kept
            else:
                ty = 'before'; stats['before_filled'] += 1
                if min(span[a][1], span[b][1]) - max(span[a][0], span[b][0]) > 0:
                    stats['filled_overlap'] += 1
            deps.append(dict(source=src, target=tgt, type=ty)); stats['dep_' + ty] += 1
    return dict(events=ev, interactions=inter, dependencies=deps)


def rel_from_triples(trip, g, stats):
    """labels_final relations use the event ids before renumbering (old_id); mapped as the evaluation scorer does (g1_rescore_native
    gt_rel), relations of events absent from the token GT dropped"""
    o2n = {e['old_id']: e['id'] for e in g['events']}
    out = {}
    for s, ty, t in trip or []:
        if s in o2n and t in o2n:
            out[(o2n[s], o2n[t])] = ty
        else:
            stats['rel_dropped_event_' + ty] += 1
    return out


def build_train(out, stats):
    GTR, TRAIN_POOL = path('train_gt_root'), path('train_annotations')
    TRAIN_GT, TRAIN_ROWS, TRAIN_REL_ROWS = path('train_token_gt_dir'), path('train_rows'), path('train_relation_rows')
    vm, conflict = load_videos(sorted(glob.glob(os.path.join(GTR, 'videos*.json'))))
    stats['video_meta_conflicts'] = conflict
    srcq = {}
    for f in sorted(glob.glob(os.path.join(GTR, 'train_questions*.json'))):
        for x in json.load(open(f)):
            srcq.setdefault(x['question_id'], x)
    pool = json.load(open(TRAIN_POOL))
    norm = lambda x: ' '.join(str(x).lower().split())
    vstem = lambda p: os.path.splitext(os.path.basename(p))[0]
    cap_id, cap_ep, cap_txt = {}, {}, collections.defaultdict(list)
    for x in pool:
        cap_id[x['id']] = x['capability']
        if x['dataset'] == 'EgoPlan-IT':
            cap_ep[x['id'].split('EgoPlan-Bench/')[-1]] = x['capability']
        elif x['dataset'] in ('EgoTaskQA', 'ProcObject'):
            cap_txt[(x['dataset'], norm(x['question']), norm(x['answer']))].append(x)

    def pool_cap(r, sid, vb):
        if sid in cap_id:
            return cap_id[sid]
        if r['dataset'] == 'EgoPlan-Bench':
            return cap_ep.get(sid.split('/')[-1])
        if r['dataset'] in ('EgoTaskQA', 'ProcObject-10K'):
            c = cap_txt.get(('EgoTaskQA' if r['dataset'] == 'EgoTaskQA' else 'ProcObject', norm(r['question']), norm(r['gt_answer'])), [])
            c = [x for x in c if vstem(x['video_path']) in vb['clip_id'] or os.path.basename(x['video_path']) in vb['source_path']] or c
            caps = {x['capability'] for x in c}
            if len(caps) > 1:
                stats['cap_pool_ambiguous'] += 1
            return caps.pop() if len(caps) == 1 else None
        return None
    s2 = {}
    for l in open(TRAIN_REL_ROWS):
        d = json.loads(l); s2[d['question_id']] = d['target']
    n = 0
    with open(out, 'w') as fo:
        for l in open(TRAIN_ROWS):
            r = json.loads(l); q = r['question_id']
            g = json.load(open(os.path.join(TRAIN_GT, '%s.json' % q)))
            o2n = {e['old_id']: e['id'] for e in g['events']}
            rel = {}
            for s, ty, t in re.findall(r'<relation>(E\d+) (causes|enables) (E\d+)</relation>', s2[q]):
                if s in o2n and t in o2n:
                    rel[(o2n[s], o2n[t])] = ty
            gr = grounding(g, rel, stats)
            sq = srcq.get(q, {})
            qt = sq.get('qa_type') or sq.get('type')
            qtl = qt if isinstance(qt, list) else ([qt] if qt else [])
            vb, vsrc = video_block(r['video'], vm, g['fps'], r['num_frames'])
            vb['num_tokens'] = len(g['tokens'])              # length of the label's token grid
            cap = pool_cap(r, sq.get('id'), vb); stats['cap_from_pool'] += cap is not None
            if cap is None:
                cap = TYPE_CAP.get((r['dataset'], tuple(qtl))); stats['cap_from_type'] += cap is not None
            stats['cap_missing'] += cap is None
            rec = dict(question_id=q, question=r['question'], answer=r['gt_answer'], video=vb,
                       source=dict(dataset=r['dataset'], source_question_id=sq.get('id'), video_dataset=vsrc), grounding=gr,
                       meta_info=dict(split='train', is_gold=False, capability=CAPS.get(cap), question_type=qtl,
                                      recording_id=recording_of(vb['source_path']), num_events=len(gr['events']),
                                      num_interactions=len(gr['interactions']), annotation_version=VERSION))
            stats['src_qid_missing'] += sq.get('id') is None
            fo.write(json.dumps(rec, ensure_ascii=False) + '\n'); n += 1
    return n


def build_test(out, stats):
    GTE, C1_FILE = path('test_gt_root'), path('test_annotations')
    GT, LABELS = path('eval_token_gt_dir'), path('eval_labels_dir')
    GT_REP, LABELS_REP = path('eval_repaired_gt_dir'), path('eval_repaired_labels_dir')
    vm, conflict = load_videos([os.path.join(GTE, 'videos.json')])
    split = json.load(open(path('eval_split_file')))
    kept = split['kept']; gold = set(json.load(open(path('eval_verified_ids'))))
    tq = {x['question_id']: x for x in json.load(open(os.path.join(GTE, 'test_questions.json')))}
    cap5 = {x['id']: x['capability'] for x in json.load(open(C1_FILE))}
    n = 0
    with open(out, 'w') as fo:
        for q in sorted(kept):
            if q in gold:
                g = json.load(open(os.path.join(GT, '%s.json' % q)))
                trip = json.load(open(os.path.join(LABELS, '%s.json' % q))).get('relations'); stats['src_gold_store'] += 1
            elif os.path.exists(os.path.join(GT_REP, '%s.json' % q)):
                g = json.load(open(os.path.join(GT_REP, '%s.json' % q)))
                trip = json.load(open(os.path.join(LABELS_REP, '%s.json' % q))).get('relations'); stats['src_auto_repaired'] += 1
            else:
                g = json.load(open(os.path.join(GT, '%s.json' % q)))
                trip = json.load(open(os.path.join(LABELS, '%s.json' % q))).get('relations'); stats['src_auto_store'] += 1
            gr = grounding(g, rel_from_triples(trip, g, stats), stats)
            t = tq[q]
            vb, vsrc = video_block(t['video'], vm, g['fps'], vm[t['video']]['frames'])
            vb['num_tokens'] = len(g['tokens'])              # length of the label's token grid
            qt = t.get('qa_type') or t.get('type') or []
            rec = dict(question_id=q, question=t['question'], answer=t['answer'], video=vb,
                       source=dict(dataset=t['dataset'], source_question_id=t.get('id'), video_dataset=vsrc), grounding=gr,
                       meta_info=dict(split='eval', is_gold=q in gold, capability=CAPS[cap5[t['id']]], question_type=qt if isinstance(qt, list) else [qt],
                                      recording_id=recording_of(vb['source_path']), num_events=len(gr['events']),
                                      num_interactions=len(gr['interactions']), annotation_version=VERSION))
            fo.write(json.dumps(rec, ensure_ascii=False) + '\n'); n += 1
    stats['n_gold'] = len(gold & set(kept))
    return n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--only', choices=['train', 'eval'])
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    report = {}
    for sp, fn in (('train', build_train), ('eval', build_test)):
        if a.only and a.only != sp:
            continue
        st = collections.Counter()
        st['n'] = fn(os.path.join(a.out, sp + '.jsonl'), st)
        report[sp] = dict(st); print(sp, json.dumps(dict(st)))
    json.dump(report, open(os.path.join(a.out, 'build_report.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
