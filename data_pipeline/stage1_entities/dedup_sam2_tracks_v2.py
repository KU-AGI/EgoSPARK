#!/usr/bin/env python
"""
dedup_sam2_tracks_v2.py -- remove duplicate SAM2 track records frame by frame.

dedup_sam2_tracks.py (v1) decides per track PAIR over the whole video: the
mean box IoU over every co-active frame and the mean DINOv2 similarity, and
on a duplicate it drops the shorter track entirely. Two tracks that coincide
for only part of their lives average below the gate and are kept, and a
dropped track takes its non-duplicate frames with it. On manually checked
videos v1 missed most visually confirmed duplicate pairs and deleted many
frames that overlapped no other track.

v2 decides per FRAME, on the masks:

    duplicate frame   two tracks of the same entity type, both active, whose
                      masks have IoU >= --mask_iou_thr (0.7). IoU >= 0.7
                      also bounds the area ratio to <= 1/0.7, so a small
                      object inside a larger one (a cup in a sink, a lid on a
                      pot) never qualifies.
    duplicate episode a run of duplicate frames of one pair, gaps of at most
                      --max_gap frames bridged, with at least
                      --min_dup_frames duplicate frames. Shorter runs are
                      left alone.
    removal           on each duplicate frame of an episode one record of the
                      pair is removed; the frame's other records are kept.
                      Frames outside the episodes are never touched, so a
                      track is only lost when every one of its frames was a
                      duplicate.
    survivor          on a frame, the duplicate pairs form groups (three
                      tracks on one hand are one group); one track per group
                      survives. Runs of consecutive frames with the same
                      group are decided once: the member whose box agrees
                      best with the HOI-DETR detections of its entity type
                      (mean best box IoU over the HOI keyframes of the run;
                      over the track's whole life when the run has none)
                      survives; within --score_tie of each other, the
                      longer-lived track, then the smaller id.
    alias             every removed record is logged as (track, frame ->
                      survivor), compressed to frame ranges, so a caption
                      or GT that names the removed id can be resolved to the
                      surviving box.

DINOv2 is not used: on a frame where two masks share >= 70% of their pixels
the mask-isolated crops are nearly the same image, so the feature adds no
evidence, and with v1's 0.75 gate it rejected some confirmed duplicate
pairs while rejecting no different-object pair.

Not handled here (left to human review): hand tracks nested in an arm track
(mask IoU low), a track switching to another entity, and one object split
over tracks that never co-exist.

Track ids are the raw SAM2 ids (the same space as the v1 input). Nothing is
modified in place: the input directory is read-only and the rewritten jsons
go to --output_dir.

run_train_gt.py runs this per video with its default settings.

Usage
-----
    # default --tracks_dir: <train_gt_root>/sam2_v1_hungarian_iou_mnon_qr_iou0p75
    # (configs/paths.yaml), default --output_dir: the same with _dedup_v2
    python dedup_sam2_tracks_v2.py                          # all videos, defaults
    python dedup_sam2_tracks_v2.py \\
        --tracks_dir <root>/sam2_v1_hungarian_iou_mnon_qr_iou0p75 \\
        --output_dir <root>/sam2_v1_hungarian_iou_mnon_qr_iou0p75_dedup_v2
    python dedup_sam2_tracks_v2.py --video 27l-21-3-1_P1_0_622
    python dedup_sam2_tracks_v2.py --mask_iou_thr 0.75 --min_dup_frames 3
    python dedup_sam2_tracks_v2.py --dry_run                # report only
    python dedup_sam2_tracks_v2.py --save_video             # + survivors mp4
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

import dedup_sam2_tracks as V1
from egospark_paths import path   # the repo root is on sys.path through dedup_sam2_tracks

# input / output folders under train_gt_root of configs/paths.yaml
DEFAULT_TRACKS_SUBDIR = V1.DEFAULT_TRACKS_SUBDIR
DEFAULT_OUTPUT_SUBDIR = DEFAULT_TRACKS_SUBDIR + '_dedup_v2'

DEFAULT_MASK_IOU_THR = 0.7           # inclusive
DEFAULT_MIN_DUP_FRAMES = 5
DEFAULT_MAX_GAP = 1
DEFAULT_SCORE_TIE = 0.05


# --------------------------------------------------------------------------- #
# per-frame duplicates
# --------------------------------------------------------------------------- #
def boxes_intersect(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def duplicate_frames(M, meta, entity, args):
    """(a, b) -> {frame: mask IoU} for every frame where the pair's mask IoU >= thr."""
    dup = defaultdict(dict)
    for fr in meta['frames']:
        f = int(fr['frame_idx'])
        recs = [r for r in fr['tracks'] if r['active'] and r['bbox'] and r.get('mask')]
        masks = {}
        for i, a in enumerate(recs):
            for b in recs[i + 1:]:
                ta, tb = a['track_id'], b['track_id']
                if entity.get(ta) != entity.get(tb) or not boxes_intersect(a['bbox'], b['bbox']):
                    continue
                for r in (a, b):
                    if r['track_id'] not in masks:
                        masks[r['track_id']] = M.rle_decode(r['mask']).astype(bool)
                ma, mb = masks[ta], masks[tb]
                inter = np.logical_and(ma, mb).sum()
                union = ma.sum() + mb.sum() - inter
                if union and inter / union >= args.mask_iou_thr:
                    dup[tuple(sorted((ta, tb)))][f] = float(inter / union)
    return dup


def episodes(dup, args):
    """runs of duplicate frames per pair (gaps <= max_gap), >= min_dup_frames frames"""
    out = []
    for pair, fs in dup.items():
        fs = sorted(fs)
        cur = [fs[0]]
        for x in fs[1:] + [None]:
            if x is not None and x - cur[-1] <= args.max_gap + 1:
                cur.append(x)
                continue
            if len(cur) >= args.min_dup_frames:
                out.append({'tracks': list(pair), 'start_frame': cur[0], 'end_frame': cur[-1],
                            'num_duplicate_frames': len(cur), 'frames': cur,
                            'mean_mask_iou': float(np.mean([dup[pair][f] for f in cur]))})
            if x is not None:
                cur = [x]
    return out


# --------------------------------------------------------------------------- #
# survivor choice
# --------------------------------------------------------------------------- #
def detector_agreement(M, meta, active, entity):
    """track -> {keyframe: best box IoU with a same-type detection}"""
    out = defaultdict(dict)
    for k in meta.get('keyframe_associations') or []:
        f = int(k['frame_idx'])
        dets = k.get('detections') or []
        for t, boxes in active.items():
            if f in boxes:
                ds = [d['bbox'] for d in dets if d.get('entity_type') == entity.get(t)]
                out[t][f] = max([M.bbox_iou(boxes[f], d) for d in ds], default=0.0)
    return out


def group_runs(by_frame, max_gap):
    """frame -> groups (frozensets) => runs of consecutive frames with the same group"""
    runs, open_ = [], {}
    for f in sorted(by_frame):
        for g in by_frame[f]:
            r = open_.get(g)
            if r is not None and f - r['frames'][-1] <= max_gap + 1:
                r['frames'].append(f)
            else:
                r = {'members': g, 'frames': [f]}
                open_[g] = r
                runs.append(r)
    return runs


def choose_survivor(members, frames, agree, life, args):
    lo, hi = frames[0], frames[-1]
    scores = {}
    for t in members:
        inside = [v for f, v in agree[t].items() if lo <= f <= hi]
        if inside:
            scores[t], src = float(np.mean(inside)), 'run'
        else:
            scores[t], src = (float(np.mean(list(agree[t].values()))) if agree[t] else 0.0), 'life'
    best = max(scores.values())
    tied = [t for t in members if best - scores[t] < args.score_tie]
    keep = sorted(tied, key=lambda t: (-life[t], t))[0]
    return keep, scores


def resolve(eps, agree, life, args):
    """(track, frame) -> survivor, and the decided runs"""
    edges = defaultdict(list)
    for e in eps:
        for f in e['frames']:
            edges[f].append(tuple(e['tracks']))
    by_frame = {}
    for f, es in edges.items():
        parent = {}

        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for a, b in es:
            parent[find(a)] = find(b)
        groups = defaultdict(set)
        for t in list(parent):
            groups[find(t)].add(t)
        by_frame[f] = [frozenset(g) for g in groups.values()]
    removed, decisions = {}, []
    for r in group_runs(by_frame, args.max_gap):
        keep, scores = choose_survivor(sorted(r['members']), r['frames'], agree, life, args)
        for f in r['frames']:
            for t in r['members']:
                if t != keep:
                    removed[(t, f)] = keep
        decisions.append({'members': sorted(r['members']), 'kept_track_id': keep,
                          'start_frame': r['frames'][0], 'end_frame': r['frames'][-1],
                          'num_frames': len(r['frames']),
                          'detector_agreement': {t: round(s, 4) for t, s in scores.items()}})
    return removed, decisions


def alias_ranges(removed):
    """track -> [[first, last, survivor], ...] over consecutive removed frames"""
    per = defaultdict(list)
    for (t, f), s in sorted(removed.items()):
        per[t].append((f, s))
    out = {}
    for t, lst in per.items():
        rng = []
        for f, s in lst:
            if rng and rng[-1][2] == s and f - rng[-1][1] == 1:
                rng[-1][1] = f
            else:
                rng.append([f, f, s])
        out[t] = rng
    return out


# --------------------------------------------------------------------------- #
# per video
# --------------------------------------------------------------------------- #
def process_video(path, M, args):
    stem = os.path.basename(path).replace('_sam2_tracks.json', '')
    meta = json.load(open(path))
    entity = {t: r['entity_type'] for t, r in meta['track_registry'].items()}
    active = defaultdict(dict)
    for fr in meta['frames']:
        for r in fr['tracks']:
            if r['active'] and r['bbox']:
                active[r['track_id']][int(fr['frame_idx'])] = r['bbox']
    life = {t: len(v) for t, v in active.items()}

    dup = duplicate_frames(M, meta, entity, args)
    eps = episodes(dup, args)
    agree = detector_agreement(M, meta, active, entity)
    removed, decisions = resolve(eps, agree, life, args)

    frames, n_masks = [], 0
    for fr in meta['frames']:
        f = int(fr['frame_idx'])
        keep = [t for t in fr['tracks'] if (t['track_id'], f) not in removed]
        n_masks += sum(1 for t in keep if t.get('mask'))
        e = dict(fr)
        e['tracks'] = keep
        frames.append(e)
    left = defaultdict(int)
    for fr in frames:
        for t in fr['tracks']:
            if t['active'] and t['bbox']:
                left[t['track_id']] += 1
    emptied = sorted(t for t in active if left[t] == 0)

    out = dict(meta)
    out['frames'] = frames
    out['track_registry'] = {k: v for k, v in meta['track_registry'].items() if k not in emptied}
    if isinstance(out.get('mask_export'), dict) and out['mask_export'].get('enabled'):
        out['mask_export'] = dict(out['mask_export'], num_masks=n_masks)
    aliases = alias_ranges(removed)
    out['post_processing'] = {
        'type': 'sam2_track_dedup_v2',
        'source_tracking_json': os.path.abspath(path),
        'scope': 'per frame; every same-entity-type pair of active tracks whose boxes intersect',
        'duplicate_frame_rule': 'mask IoU >= %s' % args.mask_iou_thr,
        'episode_rule': '>= %d duplicate frames of one pair, gaps <= %d frames bridged'
                        % (args.min_dup_frames, args.max_gap),
        'removal': 'one record per duplicate group on each duplicate frame of an episode; '
                   'no other frame is touched',
        'survivor_rule': 'highest mean best box IoU with same-type HOI detections over the '
                         'keyframes of the run (whole life if none); within %s -> longer-lived, '
                         'then smaller id' % args.score_tie,
        'mask_iou_threshold': args.mask_iou_thr,
        'min_duplicate_frames': args.min_dup_frames,
        'max_gap': args.max_gap,
        'score_tie': args.score_tie,
        'dinov2': None,
        'keyframe_associations_note': 'left exactly as the tracker wrote it',
        'num_tracks_before': len(meta['track_registry']),
        'num_tracks_after': len(out['track_registry']),
        'tracks_emptied': emptied,
        'num_records_removed': len(removed),
        'num_records_removed_by_track': {t: sum(b - a + 1 for a, b, _ in r) for t, r in aliases.items()},
        'alias': aliases,
        'alias_format': 'removed track -> [[first_frame, last_frame, surviving track], ...]; '
                        'the removed record on those frames is replaced by the survivor\'s',
        'duplicate_episodes': [{k: v for k, v in e.items() if k != 'frames'} for e in eps],
        'survivor_decisions': decisions,
    }

    print('=' * 72)
    print(stem)
    print('  tracks          : %d -> %d  (emptied %s)' % (len(meta['track_registry']),
                                                       len(out['track_registry']), emptied or '-'))
    print('  episodes        : %d over %d pairs' % (len(eps), len({tuple(e['tracks']) for e in eps})))
    print('  records removed : %d' % len(removed))
    for t, r in sorted(aliases.items()):
        print('    %s  %s' % (t, ', '.join('%d-%d->%s' % tuple(x) for x in r[:6])
                              + (' ...' if len(r) > 6 else '')))
    if args.dry_run:
        print('  [dry run] nothing written')
        return len(meta['track_registry']), len(out['track_registry']), len(removed)
    os.makedirs(args.output_dir, exist_ok=True)
    dst = os.path.join(args.output_dir, os.path.basename(path))
    if args.save_video:
        vis_dir = os.path.join(args.output_dir, 'visualization')
        os.makedirs(vis_dir, exist_ok=True)
        vis = os.path.join(vis_dir, '%s_sam2_tracks_dedup_v2.mp4' % stem)
        n = V1.render_surviving_tracks(M, out, vis, out['track_registry'], len(emptied))
        out['post_processing']['visualization'] = {'saved': True, 'path': os.path.abspath(vis),
                                                   'fps': float(meta['native_fps']), 'num_frames': n,
                                                   'drawn': 'surviving records only'}
    else:
        out['post_processing']['visualization'] = {'saved': False}
    with open(dst, 'w') as f:
        json.dump(out, f)
    print('  wrote           : %s' % dst)
    return len(meta['track_registry']), len(out['track_registry']), len(removed)


# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tracks_dir', default=None,
                   help='read-only raw SAM2 tracks (default: <train_gt_root>/%s)' % DEFAULT_TRACKS_SUBDIR)
    p.add_argument('--output_dir', default=None,
                   help='rewritten jsons go here (default: <train_gt_root>/%s)' % DEFAULT_OUTPUT_SUBDIR)
    p.add_argument('--video', default=None, help='one video stem; default every *_sam2_tracks.json')
    p.add_argument('--mask_iou_thr', type=float, default=DEFAULT_MASK_IOU_THR,
                   help='duplicate frame: mask IoU >= this (default: %(default)s)')
    p.add_argument('--min_dup_frames', type=int, default=DEFAULT_MIN_DUP_FRAMES,
                   help='episode: at least this many duplicate frames (default: %(default)s)')
    p.add_argument('--max_gap', type=int, default=DEFAULT_MAX_GAP,
                   help='non-duplicate frames bridged inside an episode (default: %(default)s)')
    p.add_argument('--score_tie', type=float, default=DEFAULT_SCORE_TIE,
                   help='detector agreements closer than this are a tie (default: %(default)s)')
    p.add_argument('--save_video', action='store_true',
                   help='also write <output_dir>/visualization/<stem>_sam2_tracks_dedup_v2.mp4')
    p.add_argument('--ffmpeg', default=None)
    p.add_argument('--dry_run', action='store_true', help='report and write nothing')
    p.add_argument('--caption_module', default=V1.CAPTION_MODULE,
                   help='source of rle_decode / bbox_iou (default: %(default)s)')
    return p.parse_args()


def main():
    args = parse_args()
    args.tracks_dir = args.tracks_dir or path('train_gt_root', DEFAULT_TRACKS_SUBDIR)
    args.output_dir = args.output_dir or path('train_gt_root', DEFAULT_OUTPUT_SUBDIR)
    if os.path.abspath(args.output_dir) == os.path.abspath(args.tracks_dir):
        raise SystemExit('--output_dir must differ from --tracks_dir')
    if args.save_video and not args.dry_run:
        V1.ensure_ffmpeg_on_path(args.ffmpeg)
    M = V1.load_caption_module(args.caption_module)
    if args.video:
        paths = [os.path.join(args.tracks_dir, '%s_sam2_tracks.json' % args.video)]
        if not os.path.isfile(paths[0]):
            raise FileNotFoundError(paths[0])
    else:
        paths = sorted(glob.glob(os.path.join(args.tracks_dir, '*_sam2_tracks.json')))
        if not paths:
            raise FileNotFoundError('no *_sam2_tracks.json under %s' % args.tracks_dir)
    print('input dir  : %s' % os.path.abspath(args.tracks_dir))
    print('output dir : %s' % os.path.abspath(args.output_dir))
    print('rule       : mask IoU >= %s on >= %d frames (gaps <= %d), per frame'
          % (args.mask_iou_thr, args.min_dup_frames, args.max_gap))
    print('videos     : %d' % len(paths))
    before = after = recs = 0
    for p in paths:
        b, a, n = process_video(p, M, args)
        before += b; after += a; recs += n
    print('=' * 72)
    print('total tracks %d -> %d, records removed %d' % (before, after, recs))


if __name__ == '__main__':
    main()
