"""EgoPlan-Bench per-question clips, made from the grouped clips after tracking.

prepare_train_videos.py cuts one EgoPlan clip per (video_id, task_goal), from the earliest progress start
to the latest observation frame, and tracking (HOI-DETR keyframes -> SAM 2.1 -> dedup -> identity fix) runs
on that grouped clip. From GEBD on, EgoPlan is processed per question: each question sees only its own
window, clip_sec = [progress start, observation frame] relative to the grouped clip. This script cuts that
window out of the grouped clip:

  videos/epq_<question_id>.mp4                       frames [A, B) of videos/<grouped stem>.mp4
  hoi_keyframes/epq_<question_id>.json               the grouped clip's HOI keyframes inside [A, B), shifted
  <TRACK>_dedup_v2_idfix/epq_<question_id>_sam2_tracks.json   the grouped clip's identity-fixed tracks inside
                                                              [A, B), shifted

A = round(start * fps), B = round(end * fps) + 1 (the observation frame included), clipped to the clip.
Frame indices in the new jsons start at 0 on frame A; `egoplan_question_slice` records A, B and the source.
Track ids are the grouped clip's (dedup / identity fix saw the whole grouped clip, frames after B included).

It also writes the inputs of the later stages (run_train_gt.py --stages gebd / caption final merge key):
  --out_videos_json     the non-EgoPlan videos of --videos_json that have identity-fixed tracks + one entry per
                        question
  --out_questions_json  their questions; an EgoPlan question's video is its epq_ stem, clip_sec [0, (B-A)/fps]

Usage:
    python data_pipeline/questions/egoplan_question_clips.py --root $TRAIN_GT_ROOT \
        --videos_json $TRAIN_GT_ROOT/videos_extended.json \
        --questions_json $TRAIN_GT_ROOT/train_questions_extended.json \
        --out_videos_json $TRAIN_GT_ROOT/videos_stage2.json \
        --out_questions_json $TRAIN_GT_ROOT/train_questions_stage2.json
"""
import argparse
import json
import os
import subprocess
import sys
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor

import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))  # repo root
from egospark_paths import path  # noqa: E402

FFMPEG = path('ffmpeg_bin')   # ffmpeg with libx264: a name on PATH or a full path
TRACK = 'sam2_v1_hungarian_iou_mnon_qr_iou0p75'
DATASET = 'EgoPlan-Bench'


def stem_of(qid):
    return 'epq_' + str(qid).replace('/', '_')


def frame_count(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def cut_video(src, out, a, b):
    """frames [a, b) of src, frame exact (trim on decoded frames), same fps"""
    if os.path.exists(out):
        return None
    tmp = out + '.tmp.mp4'
    cmd = [FFMPEG, '-nostdin', '-loglevel', 'error', '-y', '-i', src,
           '-vf', 'trim=start_frame={}:end_frame={},setpts=PTS-STARTPTS'.format(a, b),
           '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p', '-an', tmp]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode or not os.path.exists(tmp):
        return 'ffmpeg: ' + (r.stderr.strip()[-300:] or 'no output')
    n = frame_count(tmp)
    if n != b - a:
        os.remove(tmp)
        return 'frame count {} != {}'.format(n, b - a)
    os.replace(tmp, out)
    return None


def slice_hoi(src, out, video, a, b, fps, info):
    with open(src) as f:
        d = json.load(f)
    kfs = []
    for kf in d['keyframes']:
        fi = int(kf['frame_idx'])
        if a <= fi < b:
            kf = dict(kf)
            kf['frame_idx'] = fi - a
            kf['timestamp_sec'] = round((fi - a) / fps, 6)
            kfs.append(kf)
    for i, kf in enumerate(kfs):
        kf['keyframe_idx'] = i
    d['video_path'] = video
    d['num_frames'] = d['num_frames_reported'] = b - a
    d['duration'] = round((b - a) / fps, 6)
    d['keyframes'] = kfs
    d['egoplan_question_slice'] = info
    with open(out, 'w') as f:
        json.dump(d, f)


def slice_tracks(src, out, video, hoi, a, b, fps, info):
    with open(src) as f:
        d = json.load(f)
    frames, used = [], set()
    for fr in d['frames']:
        fi = int(fr['frame_idx'])
        if a <= fi < b:
            fr = dict(fr)
            fr['frame_idx'] = fi - a
            fr['timestamp_sec'] = round((fi - a) / fps, 6)
            frames.append(fr)
            used.update(t['track_id'] for t in fr['tracks'] if t.get('active') and t.get('bbox'))
    assoc = []
    for ka in d.get('keyframe_associations', []):
        fi = int(ka['frame_idx'])
        if a <= fi < b:
            ka = dict(ka)
            ka['frame_idx'] = fi - a
            ka['timestamp_sec'] = round((fi - a) / fps, 6)
            assoc.append(ka)
    for i, ka in enumerate(assoc):
        ka['keyframe_idx'] = i
    reg = OrderedDict()
    for tid, r in d['track_registry'].items():
        if tid in used:
            r = dict(r)
            r['created_frame_idx'] = max(0, int(r.get('created_frame_idx', 0)) - a)
            reg[tid] = r
    d['video_path'], d['hoi_json'] = video, hoi
    d['num_frames'] = b - a
    d['frames'], d['keyframe_associations'], d['track_registry'] = frames, assoc, reg
    d['clip'] = OrderedDict([('enabled', False), ('start_sec', None), ('end_sec', None), ('start_frame', 0),
                             ('end_frame', b - a), ('num_frames', b - a), ('frame_index_space', 'clip_relative'),
                             ('note', 'per-question slice of a grouped EgoPlan clip, see egoplan_question_slice')])
    d['egoplan_question_slice'] = info
    with open(out, 'w') as f:
        json.dump(d, f)


def make_one(root, group, gmeta, q, args):
    """-> (status, video meta or None, question or None)"""
    idfix_dir = os.path.join(root, TRACK + '_dedup_v2_idfix')
    src_mp4 = os.path.join(root, 'videos', group + '.mp4')
    src_tr = os.path.join(idfix_dir, group + '_sam2_tracks.json')
    src_hoi = os.path.join(root, 'hoi_keyframes', group + '.json')
    if not (os.path.exists(src_tr) and os.path.exists(src_hoi) and os.path.exists(src_mp4)):
        return 'no_tracks', None, None
    fps, n = float(gmeta['fps']), int(gmeta['frames'])
    s, e = q['clip_sec']
    a, b = max(0, int(round(s * fps))), min(n, int(round(e * fps)) + 1)
    if b - a < args.min_frames:
        return 'too_short', None, None
    stem = stem_of(q['question_id'])
    mp4 = os.path.join(root, 'videos', stem + '.mp4')
    hoi = os.path.join(root, 'hoi_keyframes', stem + '.json')
    tr = os.path.join(idfix_dir, stem + '_sam2_tracks.json')
    info = OrderedDict([('question_id', q['question_id']), ('source_clip', group), ('source_start_frame', a),
                        ('source_end_frame', b), ('source_clip_sec', [s, e]), ('fps', fps)])
    err = cut_video(src_mp4, mp4, a, b)
    if err:
        return 'cut_failed: ' + err, None, None
    if args.force or not os.path.exists(hoi):
        slice_hoi(src_hoi, hoi, mp4, a, b, fps, info)
    if args.force or not os.path.exists(tr):
        slice_tracks(src_tr, tr, mp4, hoi, a, b, fps, info)
    vm = OrderedDict([('stem', stem), ('dataset', DATASET), ('source', gmeta.get('source')),
                      ('source_video', gmeta.get('source_video')), ('source_clip', group),
                      ('source_start_frame', a), ('source_end_frame', b), ('clip_sec', [0.0, round((b - a) / fps, 3)]),
                      ('question_ids', [q['question_id']]), ('fps', fps), ('frames', b - a),
                      ('width', gmeta.get('width')), ('height', gmeta.get('height'))])
    nq = dict(q)
    nq.update(video=stem, video_path=mp4, clip_sec=[0.0, round((b - a) / fps, 3)],
              source_clip=group, source_clip_sec=[s, e])
    return 'ok', vm, nq


def main(args):
    root = args.root
    with open(args.videos_json) as f:
        videos = json.load(f)
    with open(args.questions_json) as f:
        qs = json.load(f)
    exclude = set()
    for path in args.exclude_lists:
        with open(path) as f:
            exclude.update(l.strip() for l in f if l.strip())
    idfix_dir = os.path.join(root, TRACK + '_dedup_v2_idfix')
    tracked = lambda v: os.path.exists(os.path.join(idfix_dir, v + '_sam2_tracks.json'))
    jobs = [(q['video'], videos[q['video']], q) for q in qs
            if q['dataset'] == DATASET and q['video'] in videos and q['video'] not in exclude]
    status, out_v, out_q = Counter(), OrderedDict(), []
    with ThreadPoolExecutor(args.workers) as ex:
        for st, vm, nq in ex.map(lambda j: make_one(root, j[0], j[1], j[2], args), jobs):
            status[st.split(':')[0]] += 1
            if st.startswith('cut_failed'):
                print(st)
            if vm:
                out_v[vm['stem']] = vm
                out_q.append(nq)
    keep = OrderedDict((v, m) for v, m in videos.items()
                       if m['dataset'] != DATASET and v not in exclude and tracked(v))
    keep_q = [q for q in qs if q['dataset'] != DATASET and q['video'] in keep]
    keep.update(out_v)
    with open(args.out_videos_json, 'w') as f:
        json.dump(keep, f, indent=1, ensure_ascii=False)
    with open(args.out_questions_json, 'w') as f:
        json.dump(keep_q + out_q, f, indent=1, ensure_ascii=False)
    print(json.dumps(OrderedDict([('egoplan_questions', dict(status)), ('videos_out', len(keep)),
                                  ('by_dataset', dict(Counter(m['dataset'] for m in keep.values()))),
                                  ('questions_out', len(keep_q) + len(out_q))]), indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--videos_json', required=True, help='prepare_train_videos.py output (grouped EgoPlan clips)')
    p.add_argument('--questions_json', required=True)
    p.add_argument('--out_videos_json', required=True)
    p.add_argument('--out_questions_json', required=True)
    p.add_argument('--exclude_lists', nargs='*', default=[], help='files of stems to leave out (one per line)')
    p.add_argument('--min_frames', type=int, default=2, help='shorter windows are skipped')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--force', action='store_true', help='rewrite the sliced jsons (videos are kept)')
    main(p.parse_args())
