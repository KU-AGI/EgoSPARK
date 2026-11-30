#!/usr/bin/env python
"""
dedup_sam2_tracks.py -- collapse duplicate SAM2 trajectories, video-wide.

SAM2 sometimes carries two (or more) tracks for the same physical object:
a detection that failed the association IoU gate opens a second track, and
from then on both are propagated side by side, often with near-identical
boxes. Nothing downstream removes them -- caption_segments_with_tracks.py's
identity resolution only ever compares a newly selected track against the
representatives of earlier SEGMENTS, so two duplicates that are always
selected together are never even compared.

This pass runs once per video, over the whole timeline:

    for every unordered pair of raw tracks of the SAME entity type
        frames where BOTH are active           (video-wide, not per segment)
        trajectory IoU  = mean bbox IoU over those frames
        DINOv2 sim      = mean cosine of mask-isolated CLS features
        duplicate  <=>  traj_iou > 0.75  AND  dinov2 > 0.80

    duplicates are grouped, and each group keeps the single track with the
    longest video-wide active duration; the others are dropped.

This pass replaces the per-segment identity resolution that used to live
in caption_segments_with_tracks.py Step 2; the appearance comparison moved
here with it, since this is now its only user. FrameReader, bbox_iou and
rle_decode are still imported from that file rather than copied, so the
frame decoding and geometry stay shared.

Nothing is modified in place: the input directory is read-only and the
rewritten jsons go to --output_dir.

The pipeline (run_train_gt.py) runs dedup_sam2_tracks_v2.py, which imports
its shared helpers from this file.

Usage
-----
    # default --tracks_dir: <train_gt_root>/sam2_v1_hungarian_iou_mnon_qr_iou0p75
    # (configs/paths.yaml), default --output_dir: the same with _dedup
    python dedup_sam2_tracks.py                       # all videos, defaults
    python dedup_sam2_tracks.py --video 28k-21-2-2_P1_0_454
    python dedup_sam2_tracks.py --traj_iou_thr 0.8 --dino_thr 0.85
    python dedup_sam2_tracks.py --dry_run             # report, write nothing
"""

import argparse
import glob
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))  # repo root
from egospark_paths import path, REPO  # noqa: E402

# --------------------------------------------------------------------------- #
# defaults
# --------------------------------------------------------------------------- #
# input / output folders under train_gt_root of configs/paths.yaml
DEFAULT_TRACKS_SUBDIR = 'sam2_v1_hungarian_iou_mnon_qr_iou0p75'
DEFAULT_OUTPUT_SUBDIR = DEFAULT_TRACKS_SUBDIR + '_dedup'
CAPTION_MODULE = os.path.join(REPO, 'data_pipeline', 'stage2_event_units',
                              'caption_segments_with_tracks.py')

DEFAULT_TRAJ_IOU_THR = 0.75          # strictly greater
DEFAULT_DINO_THR = 0.80              # strictly greater

# Same BGR colours and overlay style as track_hoi_sam2_v1.py's own
# --save_video, so the before/after videos can be compared frame by frame.
COL_HAND = (32, 50, 220)
COL_OBJECT = (10, 194, 255)


# --------------------------------------------------------------------------- #
# visualization
# --------------------------------------------------------------------------- #
def ensure_ffmpeg_on_path(explicit=None):
    """
    open_h264_writer() spawns a bare 'ffmpeg'. Resolve it in order:
    --ffmpeg, PATH, this interpreter's own bin/, then any sibling conda
    env's bin/. Whatever is found is prepended to PATH.
    """
    def _use(path):
        os.environ['PATH'] = (os.path.dirname(path) + os.pathsep
                              + os.environ.get('PATH', ''))
        print('[INFO] using ffmpeg: %s' % path)

    if explicit:
        if not (os.path.isfile(explicit) and os.access(explicit, os.X_OK)):
            raise RuntimeError("--ffmpeg %r is not an executable file" % explicit)
        _use(explicit)
        return
    if shutil.which('ffmpeg'):
        return
    bindir = os.path.dirname(os.path.abspath(sys.executable))
    envsdir = os.path.dirname(os.path.dirname(bindir))
    for cand in [os.path.join(bindir, 'ffmpeg')] + sorted(
            glob.glob(os.path.join(envsdir, '*', 'bin', 'ffmpeg'))):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            _use(cand)
            return
    raise RuntimeError(
        '--save_video requires ffmpeg, which was not found on PATH, in %s, '
        'or in any env under %s. Pass --ffmpeg <path>.' % (bindir, envsdir))


def open_h264_writer(out_path, fps, width, height):
    """FFmpeg process fed raw BGR frames on stdin."""
    cmd = ['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
           '-f', 'rawvideo', '-pix_fmt', 'bgr24',
           '-s:v', '%dx%d' % (width, height), '-r', str(fps), '-i', 'pipe:0',
           '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '20',
           '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p',
           '-movflags', '+faststart', out_path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _text(img, s, org, color, scale, thick):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0),
                thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_DUPLEX, scale, color,
                thick, cv2.LINE_AA)


def render_surviving_tracks(M, meta, out_path, kept_registry, n_removed):
    """
    The post-processed track set drawn over the source video.

    Only the survivors are drawn -- that is the whole point of the pass --
    so the removed duplicates simply stop appearing. The style mirrors
    track_hoi_sam2_v1.py's --save_video (same colours, mask tint, box and
    id label) so the two mp4s line up for a side-by-side look.
    """
    per_frame_tracks = {int(fr['frame_idx']): fr['tracks'] for fr in meta['frames']}
    cap = cv2.VideoCapture(meta['video_path'])
    if not cap.isOpened():
        raise RuntimeError('cannot open %s' % meta['video_path'])
    fps = float(meta['native_fps'])
    h, w = meta['height'], meta['width']
    sc = max(0.4, min(h, w) / 900.0)
    th = max(1, int(round(sc * 1.2)))
    writer, written, frame_idx = None, 0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if writer is None:
                writer = open_h264_writer(out_path, fps,
                                          frame.shape[1], frame.shape[0])
            n_here = 0
            for rec in sorted(per_frame_tracks.get(frame_idx, []),
                              key=lambda r: r['track_id']):
                tid = rec['track_id']
                if tid not in kept_registry or not rec['active'] or not rec['bbox']:
                    continue
                n_here += 1
                col = (COL_HAND if kept_registry[tid]['entity_type'] == 'hand'
                       else COL_OBJECT)
                rle = rec.get('mask')
                if rle:
                    m = M.rle_decode(rle)
                    frame[m] = (0.6 * frame[m] + 0.4 * np.array(col)).astype(np.uint8)
                x1, y1, x2, y2 = [int(round(v)) for v in rec['bbox']]
                cv2.rectangle(frame, (x1, y1), (x2, y2), col,
                              max(1, int(round(2 * sc))))
                _text(frame, tid, (x1, max(int(14 * sc), y1 - int(5 * sc))),
                      col, sc * 0.75, th)
            _text(frame, 'frame=%d  kept tracks active=%d' % (frame_idx, n_here),
                  (int(8 * sc), int(22 * sc)), (255, 255, 255), sc * 0.7, th)
            _text(frame, 'dedup: %d tracks kept, %d removed'
                  % (len(kept_registry), n_removed),
                  (int(8 * sc), int(44 * sc)), (180, 255, 180), sc * 0.6, th)
            writer.stdin.write(frame.tobytes())
            written += 1
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.stdin.close()
            rc = writer.wait()
            if rc != 0:
                raise RuntimeError('FFmpeg failed with exit code %s' % rc)
    return written


def load_caption_module(path=CAPTION_MODULE):
    """
    Import caption_segments_with_tracks.py for its comparison primitives.

    Borrowing them keeps this pass byte-identical to Step 2's notion of
    "same entity": the DINOv2 crop convention in particular (mask-isolated,
    ImageNet-mean background, L2-normalised CLS) is easy to reimplement
    slightly differently and get quietly different numbers.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError('cannot import comparison helpers: %s' % path)
    spec = importlib.util.spec_from_file_location('cswt', path)
    mod = importlib.util.module_from_spec(spec)
    saved, sys.argv = sys.argv, [os.path.basename(path)]
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = saved
    return mod


# --------------------------------------------------------------------------- #
# appearance comparison
# --------------------------------------------------------------------------- #
class DinoEncoder:
    """
    DINOv2 CLS features of mask-isolated track crops, cached per
    (frame_idx, raw_track_id) so a track appearing in several pairs is
    encoded once.
    """

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, model_name, device='cuda:0', size=224, rle_decode=None):
        self.device = device
        self.size = size
        self.rle_decode = rle_decode
        self.model = torch.hub.load('facebookresearch/dinov2', model_name,
                                    verbose=False).to(device).eval()
        self.cache = {}

    def _crop(self, frame_bgr, rec):
        x1, y1, x2, y2 = [int(round(v)) for v in rec['bbox']]
        H, W = frame_bgr.shape[:2]
        x1 = max(0, min(x1, W)); x2 = max(0, min(x2, W))
        y1 = max(0, min(y1, H)); y2 = max(0, min(y2, H))
        if x2 - x1 < 2 or y2 - y1 < 2:
            return None
        crop = frame_bgr[y1:y2, x1:x2, ::-1].astype(np.float32) / 255.0   # RGB
        rle = rec.get('mask')
        if rle:
            # Outside the SAM mask the crop is filled with the ImageNet
            # channel means, NOT black: after normalisation that background
            # sits at ~0 instead of the large negative signal pure black
            # would produce, so the feature describes the tracked object
            # rather than the shape of its own cut-out.
            m = self.rle_decode(rle)[y1:y2, x1:x2]
            crop = np.where(m[..., None], crop, self.MEAN[None, None, :])
        return crop

    @torch.no_grad()
    def feature(self, frame_bgr, frame_idx, track_id, rec):
        key = (frame_idx, track_id)
        if key in self.cache:
            return self.cache[key]
        crop = self._crop(frame_bgr, rec)
        if crop is None:
            self.cache[key] = None
            return None
        img = Image.fromarray((crop * 255).astype(np.uint8)).resize(
            (self.size, self.size), Image.BICUBIC)
        arr = (np.asarray(img, dtype=np.float32) / 255.0 - self.MEAN) / self.STD
        x = torch.from_numpy(arr).permute(2, 0, 1)[None].to(self.device)
        z = self.model(x).float().reshape(-1)
        z = z / (z.norm() + 1e-8)
        z = z.cpu().numpy()
        self.cache[key] = z
        return z


def compute_dinov2_similarity(encoder, reader, per_frame, frames, a, b):
    """
    Mean cosine similarity over the given frames.

    Returns the similarity together with the number of frames it was
    actually computed on: a frame can fail to decode or produce a
    degenerate crop, so that count is not always len(frames).
    """
    if not frames or encoder is None:
        return {'dinov2_similarity': None, 'dinov2_num_valid_frames': 0}
    sims = []
    for f in frames:
        img = reader.bgr(f)
        if img is None:
            continue
        za = encoder.feature(img, f, a, per_frame[f][a])
        zb = encoder.feature(img, f, b, per_frame[f][b])
        if za is None or zb is None:
            continue
        sims.append(float(np.dot(za, zb)))
    return {'dinov2_similarity': float(np.mean(sims)) if sims else None,
            'dinov2_num_valid_frames': len(sims)}


# --------------------------------------------------------------------------- #
# per-video work
# --------------------------------------------------------------------------- #
def build_active_index(meta):
    """frame_idx -> {track_id: record} and track_id -> sorted active frames."""
    per_frame, active = {}, defaultdict(list)
    for fr in meta['frames']:
        f = int(fr['frame_idx'])
        rec = {t['track_id']: t for t in fr['tracks'] if t['active'] and t['bbox']}
        if rec:
            per_frame[f] = rec
            for tid in rec:
                active[tid].append(f)
    return per_frame, {t: sorted(v) for t, v in active.items()}


def subsample(frames, cap):
    """Evenly spaced, deterministic, endpoints included."""
    if cap <= 0 or len(frames) <= cap:
        return list(frames)
    idx = np.unique(np.round(np.linspace(0, len(frames) - 1, cap)).astype(int))
    return [frames[i] for i in idx]


def compare_pairs(M, meta, per_frame, active, entity, encoder, reader, args):
    """Every same-type pair that shares at least one active frame."""
    tids = sorted(active)
    rows = []
    for i in range(len(tids)):
        for j in range(i + 1, len(tids)):
            a, b = tids[i], tids[j]
            if entity.get(a) != entity.get(b):
                continue
            shared = sorted(set(active[a]) & set(active[b]))
            if not shared:
                continue
            ious = [M.bbox_iou(per_frame[f][a]['bbox'], per_frame[f][b]['bbox'])
                    for f in shared]
            traj_iou = float(np.mean(ious))
            row = {
                'track_a': a, 'track_b': b, 'entity_type': entity.get(a),
                'num_shared_active_frames': len(shared),
                'active_frames_a': len(active[a]),
                'active_frames_b': len(active[b]),
                'trajectory_mean_iou': traj_iou,
                'trajectory_median_iou': float(np.median(ious)),
                'trajectory_min_iou': float(np.min(ious)),
                'trajectory_max_iou': float(np.max(ious)),
                'dinov2_similarity': None,
                'dinov2_num_valid_frames': 0,
                'dinov2_frames_requested': 0,
                'duplicate': False,
                'skip_reason': None,
            }
            # DINOv2 is the expensive half, and a pair that already fails the
            # geometry gate can never be a duplicate, so it is not encoded.
            if traj_iou <= args.traj_iou_thr:
                row['skip_reason'] = 'trajectory_mean_iou below threshold'
            elif encoder is None:
                row['skip_reason'] = 'dinov2 disabled'
            else:
                used = subsample(shared, args.dino_max_frames)
                row['dinov2_frames_requested'] = len(used)
                row.update(compute_dinov2_similarity(
                    encoder, reader, per_frame, used, a, b))
                sim = row['dinov2_similarity']
                row['duplicate'] = bool(sim is not None and sim > args.dino_thr)
                if sim is None:
                    row['skip_reason'] = 'no valid dinov2 frame'
            rows.append(row)
    return rows


def group_duplicates(rows, active, registry):
    """
    Union-find over the duplicate pairs, then one survivor per group.

    Grouping rather than deleting pair by pair: with A~B and A~C, removing
    the shorter of each pair independently can leave two tracks that are
    both duplicates of a third. A connected component collapses to exactly
    one trajectory, which is the point of this pass. Groups that are only
    transitively connected (A~B, B~C, but A and C never compared or below
    threshold) are reported so the chain is visible.
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    dup = [r for r in rows if r['duplicate']]
    for r in dup:
        union(r['track_a'], r['track_b'])
    # every compared pair, so a group can report how much overlap its
    # members actually had without a lookup back into `pairs`
    shared = {frozenset((r['track_a'], r['track_b'])): r['num_shared_active_frames']
              for r in rows}

    members = defaultdict(set)
    for t in list(parent):
        members[find(t)].add(t)

    direct = {frozenset((r['track_a'], r['track_b'])) for r in dup}
    groups, removed = [], {}
    for root, mem in members.items():
        mem = sorted(mem)
        if len(mem) < 2:
            continue
        # longest video-wide active duration wins; ties broken by the
        # earlier creation frame, then by id, so the choice is deterministic
        def key(t):
            return (-len(active.get(t, [])),
                    registry.get(t, {}).get('created_frame_idx', 1 << 30), t)
        ordered = sorted(mem, key=key)
        keep, drop = ordered[0], ordered[1:]
        n_pairs = sum(1 for a in range(len(mem)) for b in range(a + 1, len(mem))
                      if frozenset((mem[a], mem[b])) in direct)
        n_possible = len(mem) * (len(mem) - 1) // 2
        groups.append({
            'members': mem,
            'kept_track_id': keep,
            'removed_track_ids': drop,
            'active_frames': {t: len(active.get(t, [])) for t in mem},
            'created_frame_idx': {t: registry.get(t, {}).get('created_frame_idx')
                                  for t in mem},
            # frames on which both members were active. 'a|b' keys because
            # JSON has no tuple key; 0 means the two never overlapped and
            # are only in this group transitively.
            'num_shared_active_frames': {
                '%s|%s' % (mem[x], mem[y]):
                    shared.get(frozenset((mem[x], mem[y])), 0)
                for x in range(len(mem)) for y in range(x + 1, len(mem))},
            # the pair that actually decided each removal
            'num_shared_active_frames_with_kept': {
                t: shared.get(frozenset((t, keep)), 0) for t in drop},
            'direct_duplicate_pairs': n_pairs,
            'possible_pairs': n_possible,
            'fully_connected': n_pairs == n_possible,
        })
        for t in drop:
            removed[t] = keep
    return groups, removed


def rewrite_meta(meta, removed, rows, groups, args, stats):
    """Input json minus the removed tracks, plus a post_processing record."""
    out = dict(meta)
    frames = []
    n_masks = 0
    for fr in meta['frames']:
        keep = [t for t in fr['tracks'] if t['track_id'] not in removed]
        # every original frame entry is preserved, even when it ends up
        # empty, so the frame timeline downstream checks against is intact
        n_masks += sum(1 for t in keep if t.get('mask'))
        e = dict(fr)
        e['tracks'] = keep
        frames.append(e)
    out['frames'] = frames
    out['track_registry'] = {k: v for k, v in meta['track_registry'].items()
                             if k not in removed}
    if isinstance(out.get('mask_export'), dict) and out['mask_export'].get('enabled'):
        me = dict(out['mask_export'])
        me['num_masks'] = n_masks
        out['mask_export'] = me
    out['post_processing'] = {
        'type': 'sam2_track_dedup_v1',
        'source_tracking_json': stats['source'],
        'scope': 'whole video; every same-entity-type raw track pair that '
                 'shares at least one active frame',
        'duplicate_rule': 'trajectory_mean_iou > %s AND dinov2_similarity > %s'
                          % (args.traj_iou_thr, args.dino_thr),
        'trajectory_iou_threshold': args.traj_iou_thr,
        'dinov2_threshold': args.dino_thr,
        'dinov2_model': None if args.no_dino else args.dino_model,
        'dinov2_max_frames_per_pair': args.dino_max_frames,
        'survivor_rule': 'longest video-wide active duration; ties go to the '
                         'earlier created_frame_idx, then to the smaller id',
        'grouping': 'connected components over the duplicate pairs',
        'comparison_helpers_from': CAPTION_MODULE,
        'keyframe_associations_note':
            'left exactly as the tracker wrote it; it is a log of the '
            'association run and may still name removed track ids',
        'num_tracks_before': stats['n_before'],
        'num_tracks_after': stats['n_after'],
        'num_tracks_removed': len(removed),
        'removed_track_to_kept': removed,
        'duplicate_groups': groups,
        'pairs_compared': len(rows),
        'pairs': rows,
    }
    return out


def process_video(path, M, args):
    stem = os.path.basename(path).replace('_sam2_tracks.json', '')
    meta = json.load(open(path))
    per_frame, active = build_active_index(meta)
    entity = {t: r['entity_type'] for t, r in meta['track_registry'].items()}

    encoder = reader = None
    try:
        if not args.no_dino:
            encoder = DinoEncoder(args.dino_model, device=args.device,
                                  rle_decode=M.rle_decode)
            reader = M.FrameReader(meta['video_path'])
        rows = compare_pairs(M, meta, per_frame, active, entity,
                             encoder, reader, args)
    finally:
        if reader is not None and hasattr(reader, 'release'):
            reader.release()

    groups, removed = group_duplicates(rows, active, meta['track_registry'])
    n_before = len(meta['track_registry'])
    stats = {'source': os.path.abspath(path), 'n_before': n_before,
             'n_after': n_before - len(removed)}
    out = rewrite_meta(meta, removed, rows, groups, args, stats)

    print('=' * 72)
    print('%s' % stem)
    print('  tracks            : %d -> %d  (removed %d)'
          % (n_before, stats['n_after'], len(removed)))
    print('  same-type pairs   : %d compared, %d duplicates'
          % (len(rows), sum(1 for r in rows if r['duplicate'])))
    for g in groups:
        print('    group %s  keep %s  drop %s   active frames %s%s'
              % (g['members'], g['kept_track_id'], g['removed_track_ids'],
                 [g['active_frames'][t] for t in g['members']],
                 '' if g['fully_connected'] else '   [transitive only]'))
        print('      shared active frames with %s: %s'
              % (g['kept_track_id'], g['num_shared_active_frames_with_kept']))
    near = [r for r in rows if not r['duplicate']
            and r['trajectory_mean_iou'] > args.traj_iou_thr]
    for r in near:
        print('    near-miss %s/%s  shared %d  traj %.3f  dino %s  (%s)'
              % (r['track_a'], r['track_b'], r['num_shared_active_frames'],
                 r['trajectory_mean_iou'],
                 'n/a' if r['dinov2_similarity'] is None
                 else '%.3f' % r['dinov2_similarity'], r['skip_reason'] or '-'))

    if args.dry_run:
        print('  [dry run] nothing written')
        return stats, len(removed)
    os.makedirs(args.output_dir, exist_ok=True)
    dst = os.path.join(args.output_dir, os.path.basename(path))
    with open(dst, 'w') as f:
        json.dump(out, f)
    print('  wrote             : %s' % dst)

    if args.save_video:
        vis_dir = os.path.join(args.output_dir, 'visualization')
        os.makedirs(vis_dir, exist_ok=True)
        vis = os.path.join(vis_dir, '%s_sam2_tracks_dedup.mp4' % stem)
        n = render_surviving_tracks(M, out, vis, out['track_registry'],
                                    len(removed))
        out['post_processing']['visualization'] = {
            'saved': True, 'path': os.path.abspath(vis),
            'fps': float(meta['native_fps']), 'num_frames': n,
            'drawn': 'surviving tracks only'}
        with open(dst, 'w') as f:          # rewrite with the vis record
            json.dump(out, f)
        print('  visualization     : %s  (%d frames)' % (vis, n))
    else:
        out['post_processing']['visualization'] = {'saved': False}
    return stats, len(removed)


# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tracks_dir', default=None,
                   help='read-only input directory (default: '
                        '<train_gt_root>/%s)' % DEFAULT_TRACKS_SUBDIR)
    p.add_argument('--output_dir', default=None,
                   help='rewritten jsons go here (default: '
                        '<train_gt_root>/%s)' % DEFAULT_OUTPUT_SUBDIR)
    p.add_argument('--video', default=None,
                   help='one video stem; default is every *_sam2_tracks.json')
    p.add_argument('--traj_iou_thr', type=float, default=DEFAULT_TRAJ_IOU_THR,
                   help='duplicate needs trajectory_mean_iou STRICTLY above '
                        'this (default: %(default)s)')
    p.add_argument('--dino_thr', type=float, default=DEFAULT_DINO_THR,
                   help='...and dinov2_similarity STRICTLY above this '
                        '(default: %(default)s)')
    p.add_argument('--dino_max_frames', type=int, default=0,
                   help='cap on shared frames encoded per pair, evenly '
                        'spaced; 0 = use all (default: %(default)s)')
    p.add_argument('--dino_model', default='dinov2_vitl14_reg')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--no_dino', action='store_true', default=False,
                   help='skip DINOv2; no pair can then be a duplicate, so '
                        'this only reports the trajectory IoUs')
    p.add_argument('--save_video', action='store_true', default=False,
                   help='also write <output_dir>/visualization/<stem>_sam2_'
                        'tracks_dedup.mp4: the source video with the '
                        'SURVIVING tracks drawn, same style as '
                        'track_hoi_sam2_v1.py --save_video')
    p.add_argument('--ffmpeg', default=None,
                   help='explicit ffmpeg binary for --save_video (default: '
                        'PATH, then this interpreter\'s env, then siblings)')
    p.add_argument('--dry_run', action='store_true', default=False,
                   help='report and write nothing')
    p.add_argument('--caption_module', default=CAPTION_MODULE,
                   help='source of the shared comparison helpers')
    return p.parse_args()


def main():
    args = parse_args()
    args.tracks_dir = args.tracks_dir or path('train_gt_root', DEFAULT_TRACKS_SUBDIR)
    args.output_dir = args.output_dir or path('train_gt_root', DEFAULT_OUTPUT_SUBDIR)
    if args.save_video and not args.dry_run:
        ensure_ffmpeg_on_path(args.ffmpeg)
    M = load_caption_module(args.caption_module)

    if args.video:
        paths = [os.path.join(args.tracks_dir, '%s_sam2_tracks.json' % args.video)]
        if not os.path.isfile(paths[0]):
            raise FileNotFoundError(paths[0])
    else:
        paths = sorted(glob.glob(os.path.join(args.tracks_dir,
                                              '*_sam2_tracks.json')))
        if not paths:
            raise FileNotFoundError('no *_sam2_tracks.json under %s'
                                    % args.tracks_dir)

    print('input dir  : %s' % os.path.abspath(args.tracks_dir))
    print('output dir : %s' % os.path.abspath(args.output_dir))
    print('rule       : trajectory_mean_iou > %s AND dinov2_similarity > %s'
          % (args.traj_iou_thr, args.dino_thr))
    print('videos     : %d' % len(paths))

    before = after = removed = 0
    for p in paths:
        st, n = process_video(p, M, args)
        before += st['n_before']; after += st['n_after']; removed += n
    print('=' * 72)
    print('total tracks %d -> %d  (removed %d)' % (before, after, removed))


if __name__ == '__main__':
    main()
