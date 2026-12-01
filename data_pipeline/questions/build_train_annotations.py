"""One training annotation file from several QA datasets, with the key fields unified, and a
check that every video is available locally.

Dataset roots come from configs/paths.yaml (egotaskqa_root, procobject_root, egoplan_root,
ego4d_root, epic_kitchens_root).

Sources (SUBSETS; add an entry to add data):
  EgoTaskQA       <egotaskqa_root>/qa/direct/train_qas.json
                    explanatory     type has 'explanatory', reference == 'direct'
                    counterfactual  type has 'counterfactual', reference == 'direct'
                    prediction      type has 'prediction', reference == 'direct'
                    intent          category has 'intent', reference == 'direct'
                  video: qa_videos_h264/<interval with '|' -> '_'>.mp4 (as the test sample)
  ProcObject-10K  <procobject_root>/training.json
                    counterfactual  qa_type == 'counterfact'  (counterfactual reasoning)
                    mistake         qa_type == 'mistake'      (mistake recognition)
                  video: the annotation's video_path mapped onto the local layout of
                  <procobject_root>/videos (LOCAL_LAYOUT)

A question matching several subsets is written once; qa_type lists every subset it matched.

--extended (off by default; the default output is unchanged) uses SUBSETS_EXTENDED instead:
  EgoTaskQA       direct/train_qas.json and indirect/train_qas.json, the same four subsets
                  with reference 'direct' OR 'indirect'. The two files are two different
                  train/test splits of the same questions, so a question is written once
                  (first file wins), and every question of the direct split's test/val
                  (EXCLUDE_EGOTASKQA; the benchmark questions come from direct/test) is dropped.
  ProcObject-10K  as above
  EgoPlan-Bench   <egoplan_root>/EgoPlan_IT.json (EgoPlan-IT, the training
                  set; never the benchmark's validation/test), every sample (egoplan), except a
                  sample with the same (video_id, current_observation_frame) as a validation/test
                  sample (EXCLUDE_EGOPLAN)
                  question, answer as in the annotation; task_goal, negative_answers etc. under
                  meta_info
                  video: <ego4d_root>/v2/full_scale/<video_id>.mp4 (36-char uid), else the
                  EPIC-KITCHENS frame directory <epic_kitchens_root>/<Pxx>/rgb_frames/<video_id>
                  (available when it holds at least one .jpg)

Record:
  id          '<dataset>/<original question id>'
  dataset     'EgoTaskQA' | 'ProcObject-10K' | 'EgoPlan-Bench' (--extended)
  video_path  absolute local path (where the video is expected when it is missing)
  source      the corpus the video comes from: LEMMA for EgoTaskQA, the annotation's
              source for ProcObject-10K (HoloAssist, COIN, EgoPER, CaptainCook4D),
              Ego4D or EPIC-KITCHENS for EgoPlan-Bench
  question, answer
  qa_type     [subset names] (above)
  meta_info   every other field of the original annotation under its own name (ProcObject's
              video_path as video_path_original), plus annotation_file and video_available

A video is available when the file exists and OpenCV reads a frame count > 0 from it.
Missing videos: one line per video, '<video_path>\t<dataset>\t<source>\t<n questions>\t<reason>'.

Usage:
    python data_pipeline/questions/build_train_annotations.py [--extended] [--out_dir DIR]
    (default --out_dir: the folder of train_annotations in configs/paths.yaml)
"""
import argparse
import json
import os
import sys
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor

import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))  # repo root
from egospark_paths import path  # noqa: E402

EGOTASKQA = path('egotaskqa_root')
PROCOBJECT = path('procobject_root')

EGOPLAN = path('egoplan_root')
EGO4D_VIDEOS = path('ego4d_root', 'v2', 'full_scale')
EPIC_FRAMES = path('epic_kitchens_root')

SUBSETS = {
    'EgoTaskQA': {
        'file': os.path.join(EGOTASKQA, 'qa', 'direct', 'train_qas.json'),
        'subsets': OrderedDict([
            ('explanatory', lambda q: 'explanatory' in q['type'] and q['reference'] == 'direct'),
            ('counterfactual', lambda q: 'counterfactual' in q['type'] and q['reference'] == 'direct'),
            ('prediction', lambda q: 'prediction' in q['type'] and q['reference'] == 'direct'),
            ('intent', lambda q: 'intent' in q['category'] and q['reference'] == 'direct'),
        ]),
    },
    'ProcObject-10K': {
        'file': os.path.join(PROCOBJECT, 'training.json'),
        'subsets': OrderedDict([
            ('counterfactual', lambda q: q['qa_type'] == 'counterfact'),
            ('mistake', lambda q: q['qa_type'] == 'mistake'),
        ]),
    },
}

_EGOTASKQA_KEEP = OrderedDict([
    ('explanatory', lambda q: 'explanatory' in q['type'] and q['reference'] in ('direct', 'indirect')),
    ('counterfactual', lambda q: 'counterfactual' in q['type'] and q['reference'] in ('direct', 'indirect')),
    ('prediction', lambda q: 'prediction' in q['type'] and q['reference'] in ('direct', 'indirect')),
    ('intent', lambda q: 'intent' in q['category'] and q['reference'] in ('direct', 'indirect')),
])
SUBSETS_EXTENDED = OrderedDict([
    ('EgoTaskQA', {
        'files': [os.path.join(EGOTASKQA, 'qa', s, 'train_qas.json') for s in ('direct', 'indirect')],
        'subsets': _EGOTASKQA_KEEP,
    }),
    ('ProcObject-10K', SUBSETS['ProcObject-10K']),
    ('EgoPlan-Bench', {
        'file': os.path.join(EGOPLAN, 'EgoPlan_IT.json'),
        'subsets': OrderedDict([('egoplan', lambda q: True)]),
    }),
])
# questions of the direct split's held-out sets, never written by --extended
EXCLUDE_EGOTASKQA = [os.path.join(EGOTASKQA, 'qa', 'direct', f) for f in ('test_qas.json', 'val_qas.json')]
# EgoPlan-Bench evaluation samples, matched by (video_id, current_observation_frame)
EXCLUDE_EGOPLAN = [os.path.join(EGOPLAN, f) for f in ('EgoPlan_validation.json', 'EgoPlan_test.json')]


def egoplan_path(q):
    v = q['video_id']
    if len(v) == 36:
        return os.path.join(EGO4D_VIDEOS, v + '.mp4'), 'Ego4D'
    return os.path.join(EPIC_FRAMES, v.split('_')[0],
                        'rgb_frames', v), 'EPIC-KITCHENS'


# ProcObject-10K video_path prefix -> local prefix under PROCOBJECT
LOCAL_LAYOUT = (('videos/captaincook4d/', 'videos/captain_cook_4d/'),
                ('videos/holoassist/videos/', 'videos/holoassist/'),
                ('videos/coin/', 'videos/coin/'),
                ('videos/egoper/videos/', 'videos/EgoPER/'))


def procobject_path(p):
    for old, new in LOCAL_LAYOUT:
        if p.startswith(old):
            return os.path.join(PROCOBJECT, new + p[len(old):])
    return os.path.join(PROCOBJECT, p)


def record(dataset, q, qa_types, annotation_file):
    if dataset == 'EgoTaskQA':
        rid, path, source = q['question_id'], os.path.join(
            EGOTASKQA, 'qa_videos_h264', q['interval'].replace('|', '_') + '.mp4'), 'LEMMA'
        meta = OrderedDict((k, v) for k, v in q.items() if k not in ('question', 'answer'))
    elif dataset == 'EgoPlan-Bench':
        rid = q['sample_id']
        path, source = egoplan_path(q)
        meta = OrderedDict((k, v) for k, v in q.items() if k not in ('question', 'answer'))
        q = dict(q, answer=q.get('answer'))
    else:
        rid, path, source = q['id'], procobject_path(q['video_path']), q['source']
        meta = OrderedDict((k if k != 'video_path' else 'video_path_original', v) for k, v in q.items()
                           if k not in ('question', 'answer', 'source'))
    meta['annotation_file'] = annotation_file
    return OrderedDict([('id', '{}/{}'.format(dataset, rid)), ('dataset', dataset), ('video_path', path),
                        ('source', source), ('question', q['question']), ('answer', q['answer']),
                        ('qa_type', qa_types), ('meta_info', meta)])


def check_video(path):
    if os.path.isdir(path):  # a frame directory (EPIC-KITCHENS)
        return None if any(n.endswith('.jpg') for n in os.listdir(path)) else 'frame directory without .jpg'
    if not os.path.isfile(path):
        return 'file not found'
    cap = cv2.VideoCapture(path)
    try:
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) if cap.isOpened() else 0
    finally:
        cap.release()
    return None if n > 0 else 'unreadable (OpenCV: no frames)'


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    out, counts = [], Counter()
    subsets, seen, exclude = (SUBSETS_EXTENDED if args.extended else SUBSETS), set(), set()
    if args.extended:
        for fn in EXCLUDE_EGOTASKQA:
            with open(fn) as f:
                exclude.update(('EgoTaskQA', q['question_id']) for q in json.load(f))
        for fn in EXCLUDE_EGOPLAN:
            with open(fn) as f:
                exclude.update(('EgoPlan-Bench', q['video_id'], q['current_observation_frame']) for q in json.load(f))
    for dataset, spec in subsets.items():
        for fn in spec.get('files', [spec.get('file')]):
            with open(fn) as f:
                data = json.load(f)
            for q in data:
                types = [name for name, keep in spec['subsets'].items() if keep(q)]
                if types:
                    r = record(dataset, q, types, fn)
                    if args.extended:
                        key = (dataset, r['id'])
                        if ((dataset == 'EgoTaskQA' and (dataset, q.get('question_id')) in exclude) or
                                (dataset == 'EgoPlan-Bench' and
                                 (dataset, q['video_id'], q['current_observation_frame']) in exclude)):
                            counts['{}:excluded_heldout'.format(dataset)] += 1
                            continue
                        if key in seen:
                            counts['{}:duplicate_skipped'.format(dataset)] += 1
                            continue
                        seen.add(key)
                    out.append(r)
                    counts[dataset] += 1
                    counts.update('{}:{}'.format(dataset, t) for t in types)
                    if args.extended:
                        counts['{}:from:{}'.format(dataset, fn)] += 1
    assert len({r['id'] for r in out}) == len(out), 'duplicate ids'

    videos = sorted({r['video_path'] for r in out})
    with ThreadPoolExecutor(args.workers) as pool:
        problem = dict(zip(videos, pool.map(check_video, videos)))
    for r in out:
        r['meta_info']['video_available'] = problem[r['video_path']] is None
    missing = [v for v in videos if problem[v]]
    per_video = Counter(r['video_path'] for r in out)
    info = {r['video_path']: (r['dataset'], r['source']) for r in out}

    ann = os.path.join(args.out_dir, 'train_annotations.json')
    with open(ann, 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    with open(os.path.join(args.out_dir, 'missing_videos.txt'), 'w') as f:
        for v in missing:
            f.write('{}\t{}\t{}\t{}\t{}\n'.format(v, *info[v], per_video[v], problem[v]))
    summary = OrderedDict([
        ('questions', len(out)), ('by_subset', dict(counts)),
        ('videos', len(videos)), ('missing_videos', len(missing)),
        ('questions_with_missing_video', sum(per_video[v] for v in missing)),
        ('missing_by_source', dict(Counter('{}:{}'.format(*info[v]) for v in missing))),
        ('missing_reasons', dict(Counter(problem[v] for v in missing)))])
    with open(os.path.join(args.out_dir, 'train_annotations_summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    print('->', ann)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out_dir', default=None,
                   help='output folder (default: the folder of train_annotations in configs/paths.yaml)')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--extended', action='store_true',
                   help='SUBSETS_EXTENDED: EgoTaskQA direct+indirect, ProcObject-10K, EgoPlan-IT')
    args = p.parse_args()
    args.out_dir = args.out_dir or os.path.dirname(path('train_annotations'))
    main(args)
