"""The videos and questions of the training split's grounding GT, from train_annotations.json
(build_train_annotations.py), in the layout run_train_gt.py runs on.

Only questions whose video is available (meta_info.video_available) are used. One pipeline video
per distinct clip, named by a stem that is also its file name in <root>/videos/:
  EgoTaskQA       the interval video itself (qa_videos_h264, 15 fps), symlinked:
                  <interval with '|' -> '_'>.mp4, the stem the test split uses
  ProcObject-10K  the question's clip [clip_start, clip_end] of the source video, cut and
                  re-encoded to 15 fps (the frame rate the pipeline runs at: the EgoTaskQA videos
                  are 15 fps and the captioning samples at --target_fps 15) and to at most 480
                  pixels high (libx264, crf 18, no audio). Questions on the same clip share it.
                  Times in the GT are then relative to clip_start, as the ProcObject evidence is.
                  stem: po_<source>_<video path below the source root, '/' -> '-'>_<start>-<end>
  EgoPlan-Bench   (EgoPlan-IT, build_train_annotations.py --extended) one clip per (video_id,
                  task_goal): from the earliest task_progress start_frame to the latest
                  current_observation_frame of the goal's questions, so every question of the goal
                  (its progress up to its observation frame) is a prefix of the clip; at least
                  EGOPLAN_MIN_SEC long (a goal whose questions have no progress: the seconds before
                  the observation frame). Cut from the EPIC-KITCHENS frame directory (60 fps
                  rgb_frames) and encoded like ProcObject (15 fps, <= 480 high).
                  stem: ep_<video_id>_<first frame>-<last frame>
                  The question entry also has clip_sec: [start of its progress, its observation
                  frame] in seconds relative to the clip (the part of the clip the question sees).

Writes:
  <root>/videos/<stem>.mp4
  <root>/videos.json            stem -> dataset, source, source video, clip, fps / frames / size,
                                question ids
  <root>/train_questions.json   one entry per question: question_id (the annotation id with '/'
                                -> '_'), id, dataset, qa_type, type (the key-unit question types:
                                EgoTaskQA's own type list; ProcObject counterfact ->
                                counterfactual, mistake -> mistake), question, answer, video
                                (stem), video_path
  <root>/prepare_failed.txt     clips that could not be cut (also left out of the two jsons)
  --out_suffix S writes videos{S}.json, train_questions{S}.json, prepare_failed{S}.txt instead
  (run_train_gt.py --videos_json / --questions_json), leaving the existing ones as they are

Usage (default --annotations: train_annotations in configs/paths.yaml):
    python data_pipeline/questions/prepare_train_videos.py --root $TRAIN_GT_ROOT
    python data_pipeline/questions/prepare_train_videos.py --root DIR --ids EgoTaskQA/15441 ProcObject-10K/8929   # a few
"""
import argparse
import json
import os
import re
import subprocess
import sys
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))  # repo root
from egospark_paths import path  # noqa: E402

FFMPEG = path('ffmpeg_bin')   # ffmpeg with libx264: a name on PATH or a full path
FPS = 15
MAX_HEIGHT = 480
PO_TYPES = {'counterfact': ['counterfactual'], 'mistake': ['mistake']}
EPIC_FPS = 60          # EPIC-KITCHENS rgb_frames
EGOPLAN_MIN_SEC = 2.0


def egoplan_clips(ann):
    """(video_id, task_goal) -> [first frame, last frame] over the goal's questions"""
    span = {}
    for r in ann:
        if r['dataset'] != 'EgoPlan-Bench':
            continue
        m = r['meta_info']
        obs = m['current_observation_frame']
        start = min([t['start_frame'] for t in m['task_progress_metadata']] + [obs])
        a, b = span.get((m['video_id'], m['task_goal']), (start, obs))
        span[(m['video_id'], m['task_goal'])] = (min(a, start), max(b, obs))
    pad = int(round(EGOPLAN_MIN_SEC * EPIC_FPS))
    return {k: (max(1, min(a, b - pad)), b) for k, (a, b) in span.items()}


def clip_stem(r):
    m = r['meta_info']
    rel = re.sub(r'^videos/[^/]+/(videos/)?', '', m['video_path_original'])
    rel = re.sub(r'[^A-Za-z0-9._-]+', '-', os.path.splitext(rel)[0])
    return 'po_{}_{}_{:.3f}-{:.3f}'.format(r['source'], rel, m['clip_start'], m['clip_end'])


def probe(path):
    cap = cv2.VideoCapture(path)
    try:
        return {'fps': cap.get(cv2.CAP_PROP_FPS), 'frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    finally:
        cap.release()


def cut(job):
    src, start, end, out = job[:4]
    if os.path.exists(out):
        return None
    tmp = out + '.tmp.mp4'
    vf = "fps={},scale=-2:'min(ih,{})'".format(FPS, MAX_HEIGHT)
    if len(job) > 4:                                         # a frame directory: frames first..last
        first, last = job[4]
        src_args = ['-framerate', str(EPIC_FPS), '-start_number', str(first),
                    '-i', os.path.join(src, 'frame_%010d.jpg')]
        vf = 'trim=end_frame={},'.format(last - first + 1) + vf
    else:
        src_args = ['-ss', '{:.3f}'.format(start), '-to', '{:.3f}'.format(end), '-i', src]
    cmd = [FFMPEG, '-nostdin', '-loglevel', 'error', '-y'] + src_args + [
           '-vf', vf,
           '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p', '-an', tmp]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode or not os.path.exists(tmp):
        return 'ffmpeg: ' + (r.stderr.strip()[-300:] or 'no output')
    info = probe(tmp)
    expect = (end - start) * FPS
    if info['frames'] <= 0 or abs(info['frames'] - expect) > max(3, 0.02 * expect):
        os.remove(tmp)
        return 'frame count {} for {:.1f} s'.format(info['frames'], end - start)
    os.replace(tmp, out)
    return None


def main(args):
    os.makedirs(os.path.join(args.root, 'videos'), exist_ok=True)
    with open(args.annotations) as f:
        ann = [r for r in json.load(f) if r['meta_info']['video_available']]
    if args.ids:
        ann = [r for r in ann if r['id'] in set(args.ids)]
    videos, qs, jobs = OrderedDict(), [], {}
    ep_clips = egoplan_clips(ann)
    for r in ann:
        q_clip = None
        if r['dataset'] == 'EgoTaskQA':
            stem = r['meta_info']['interval'].replace('|', '_')
            clip, types = None, list(r['meta_info']['type'])
        elif r['dataset'] == 'EgoPlan-Bench':
            m = r['meta_info']
            a, b = ep_clips[(m['video_id'], m['task_goal'])]
            stem = 'ep_{}_{}-{}'.format(m['video_id'], a, b)
            clip, types = [(a - 1) / EPIC_FPS, b / EPIC_FPS], ['egoplan']
            qa = min([t['start_frame'] for t in m['task_progress_metadata']] + [m['current_observation_frame']])
            q_clip = [round((qa - a) / EPIC_FPS, 3), round((m['current_observation_frame'] - a + 1) / EPIC_FPS, 3)]
            jobs[stem] = (r['video_path'], clip[0], clip[1], os.path.join(args.root, 'videos', stem + '.mp4'), (a, b))
        else:
            stem = clip_stem(r)
            clip, types = [r['meta_info']['clip_start'], r['meta_info']['clip_end']], PO_TYPES[r['meta_info']['qa_type']]
            jobs[stem] = (r['video_path'], clip[0], clip[1], os.path.join(args.root, 'videos', stem + '.mp4'))
        v = videos.setdefault(stem, OrderedDict([('dataset', r['dataset']), ('source', r['source']),
                                                 ('source_video', r['video_path']), ('clip_sec', clip),
                                                 ('question_ids', [])]))
        v['question_ids'].append(r['id'])
        qs.append(OrderedDict([('question_id', r['id'].replace('/', '_')), ('id', r['id']), ('dataset', r['dataset']),
                               ('qa_type', r['qa_type']), ('type', types), ('question', r['question']),
                               ('answer', r['answer']), ('video', stem),
                               ('video_path', os.path.join(args.root, 'videos', stem + '.mp4'))]))
        if q_clip is not None:
            qs[-1]['clip_sec'] = q_clip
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
    for name, obj in (('videos{}.json', videos), ('train_questions{}.json', qs)):
        with open(os.path.join(args.root, name.format(args.out_suffix)), 'w') as f:
            json.dump(obj, f, indent=1, ensure_ascii=False)
    with open(os.path.join(args.root, 'prepare_failed{}.txt'.format(args.out_suffix)), 'w') as f:
        for s, e in failed.items():
            f.write('{}\t{}\t{}\n'.format(s, jobs[s][0], e))
    print('questions {} | videos {} (EgoTaskQA {}, ProcObject clips {}) | failed clips {}'.format(
        len(qs), len(videos), sum(v['dataset'] == 'EgoTaskQA' for v in videos.values()),
        sum(v['dataset'] == 'ProcObject-10K' for v in videos.values()), len(failed)))
    if any(v['dataset'] == 'EgoPlan-Bench' for v in videos.values()):
        print('EgoPlan clips {}'.format(sum(v['dataset'] == 'EgoPlan-Bench' for v in videos.values())))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--annotations', default=None, help='default: train_annotations in configs/paths.yaml')
    p.add_argument('--ids', nargs='*', default=[], help='only these annotation ids (smoke tests)')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--out_suffix', default='', help="videos{S}.json, train_questions{S}.json, prepare_failed{S}.txt")
    args = p.parse_args()
    args.annotations = args.annotations or path('train_annotations')
    main(args)
