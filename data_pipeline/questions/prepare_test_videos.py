"""The videos and questions of the test-set grounding GT, from test_annotations.json
(build_test_annotations.py), in the layout of prepare_train_videos.py so that run_train_gt.py runs on it.

One pipeline video per distinct clip, named by a stem that is also its file name in <root>/videos/; clips
are cut and re-encoded as prepare_train_videos.cut does (15 fps, at most 480 pixels high, libx264 crf 18,
no audio), and every time in the GT is then relative to the clip start:
  EgoTaskQA       the interval video itself (qa_videos_h264, 15 fps), symlinked: <interval '|' -> '_'>.mp4
  ProcObject-10K  [clip_start, clip_end] of the source video, stem as the train set's (clip_stem)
  EgoTempo        [clip_start, clip_end] of the Ego4D video (clip_id), stem et_<video_uid>_<start>-<end>
  EgoPlan-Bench2  one clip per question: [task_start_frame, current_observation_frame] of the Ego4D video
                  (frames at the video's own frame rate), the observation frame included; at least
                  prepare_train_videos.EGOPLAN_MIN_SEC long (the seconds before the observation frame).
                  stem ep2_<sample_id>
  HourVideo,      left out (--long_datasets): their clips are the whole Ego4D video (HourVideo, about an hour)
  VidEgoThink     or a prefix of it (VidEgoThink, median 9 min, up to 98 min), too long for SAM 2.1 tracking
                  as it runs (SAM2 keeps every frame of the clip in host memory); listed in prepare_skipped.txt

Writes (as prepare_train_videos.py, with test_ names):
  <root>/videos/<stem>.mp4
  <root>/videos.json            stem -> dataset, source, source video, clip_sec, fps / frames / size, question ids
  <root>/test_questions.json    one entry per question: question_id (id with '/' -> '_'), id, dataset, qa_type,
                                type (EgoTaskQA's own type list, ProcObject counterfact -> counterfactual,
                                else qa_type), question, answer, video (stem), video_path
  <root>/prepare_failed.txt, prepare_skipped.txt

Usage (default --annotations: test_annotations_raw in configs/paths.yaml, the test_annotations.json
of build_test_annotations.py):
    python data_pipeline/questions/prepare_test_videos.py --root $TEST_GT_ROOT
"""
import argparse
import json
import os
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor

from prepare_train_videos import EGOPLAN_MIN_SEC, PO_TYPES, clip_stem, cut, probe
from egospark_paths import path   # the repo root is on sys.path through prepare_train_videos

LONG = ['HourVideo', 'VidEgoThink']


def main(args):
    os.makedirs(os.path.join(args.root, 'videos'), exist_ok=True)
    with open(args.annotations) as f:
        ann = [r for r in json.load(f) if r['meta_info']['video_available']]
    skipped = [r for r in ann if r['dataset'] in args.long_datasets]
    ann = [r for r in ann if r['dataset'] not in args.long_datasets]
    fps_of = {}
    for r in ann:
        if r['dataset'] == 'EgoPlan-Bench2' and r['video_path'] not in fps_of:
            fps_of[r['video_path']] = None
    with ThreadPoolExecutor(args.workers) as pool:
        for p, info in zip(list(fps_of), pool.map(probe, list(fps_of))):
            fps_of[p] = info['fps']
    videos, qs, jobs = OrderedDict(), [], {}
    for r in ann:
        m, types = r['meta_info'], list(r['qa_type'])
        if r['dataset'] == 'EgoTaskQA':
            stem, clip, types = m['interval'].replace('|', '_'), None, list(m['type'])
        elif r['dataset'] == 'ProcObject-10K':
            stem, clip, types = clip_stem(r), [m['clip_start'], m['clip_end']], PO_TYPES[m['qa_type']]
        elif r['dataset'] == 'EgoTempo':
            clip = [m['clip_start'], m['clip_end']]
            stem = 'et_{}_{:.3f}-{:.3f}'.format(m['video_uid'], *clip)
        elif r['dataset'] == 'EgoPlan-Bench2':
            fps = fps_of[r['video_path']]
            end = (m['current_observation_frame'] + 1) / fps
            clip = [round(max(0.0, min(m['task_start_frame'] / fps, end - EGOPLAN_MIN_SEC)), 3), round(end, 3)]
            stem = 'ep2_{}'.format(r['id'].split('/', 1)[1])
        else:
            raise ValueError(r['dataset'])
        if clip is not None:
            jobs[stem] = (r['video_path'], clip[0], clip[1], os.path.join(args.root, 'videos', stem + '.mp4'))
        v = videos.setdefault(stem, OrderedDict([('dataset', r['dataset']), ('source', r['source']),
                                                 ('source_video', r['video_path']), ('clip_sec', clip),
                                                 ('question_ids', [])]))
        v['question_ids'].append(r['id'])
        qs.append(OrderedDict([('question_id', r['id'].replace('/', '_')), ('id', r['id']), ('dataset', r['dataset']),
                               ('qa_type', r['qa_type']), ('type', types), ('question', r['question']),
                               ('answer', r['answer']), ('video', stem),
                               ('video_path', os.path.join(args.root, 'videos', stem + '.mp4'))]))
    for stem, v in videos.items():
        if v['dataset'] == 'EgoTaskQA':
            link = os.path.join(args.root, 'videos', stem + '.mp4')
            if not os.path.lexists(link):
                os.symlink(v['source_video'], link)
    with ThreadPoolExecutor(args.workers) as pool:
        failed = {s: e for s, e in zip(jobs, pool.map(cut, jobs.values())) if e}
    for stem, v in videos.items():
        if stem not in failed:
            v.update(probe(os.path.join(args.root, 'videos', stem + '.mp4')))
    videos = OrderedDict((s, v) for s, v in videos.items() if s not in failed)
    qs = [q for q in qs if q['video'] not in failed]
    for name, obj in (('videos.json', videos), ('test_questions.json', qs)):
        with open(os.path.join(args.root, name), 'w') as f:
            json.dump(obj, f, indent=1, ensure_ascii=False)
    with open(os.path.join(args.root, 'prepare_failed.txt'), 'w') as f:
        for s, e in failed.items():
            f.write('{}\t{}\t{}\n'.format(s, jobs[s][0], e))
    with open(os.path.join(args.root, 'prepare_skipped.txt'), 'w') as f:
        for r in skipped:
            f.write('{}\t{}\tlong video, not prepared\n'.format(r['id'], r['video_path']))
    print('questions {} | videos {} {} | failed clips {} | skipped questions {} {}'.format(
        len(qs), len(videos), dict(Counter(v['dataset'] for v in videos.values())), len(failed), len(skipped),
        dict(Counter(r['dataset'] for r in skipped))))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--annotations', default=None, help='default: test_annotations_raw in configs/paths.yaml')
    p.add_argument('--long_datasets', nargs='*', default=LONG,
                   help='datasets left out (clips too long for SAM 2.1 tracking)')
    p.add_argument('--workers', type=int, default=32)
    args = p.parse_args()
    args.annotations = args.annotations or path('test_annotations_raw')
    main(args)
