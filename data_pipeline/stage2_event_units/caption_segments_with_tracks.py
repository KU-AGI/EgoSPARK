"""
caption_segments_with_tracks.py
-------------------------------
Segment-wise interaction-track selection + Qwen3.6-27B captioning / role
matching, on top of de-duplicated SAM2 tracks.

Segments come from an EfficientGEBD boundary JSON and are processed in
strict chronological order. For each segment:

    1. Only detections that are an endpoint of a HOI-DETR hf/fs link are
       Hungarian-matched to the active SAM2 tracks, frame by frame and per
       HOI class. Those links are then projected into track space: a
       hand-rooted graph H --hf--> F [--fs--> S] decides which raw tracks
       fill the hand / firstobject / secondobject slots, so a slot may
       hold several tracks at once.
    2. Qwen sees only {track_id, trajectory}: the raw track id with the
       current segment's geometry. Nothing about how the track was chosen
       or matched is exposed to the model.
    3. Qwen returns object names, role assignments and a caption that
       cites each role-assigned track by its id.
    4. The cumulative known-object registry is updated (never overwritten),
       so a track named in one segment keeps that name in the next.

There is no per-segment identity resolution. dedup_sam2_tracks.py runs
first and collapses duplicate trajectories video-wide, so one raw track id
already means one physical object and the ids are stable across segments
by construction. Point --tracks_dir at that pass's output.

This script only reads the tracking / HOI / boundary outputs; it never
writes into them.

Two-stage run with a manual name check (see --stage):
    --stage naming   selection + per-track naming only -> <stem>_object_names.json/.csv
    (fill action / final_name in the csv: KEEP / RENAME / EXCLUDE / UNSURE)
    --stage caption --verified_names <csv|dir>   roles + caption with those names fixed

Usage
-----
    python caption_segments_with_tracks.py \
        --boundaries /path/to/gebd/<stem>_long.json --tracks_dir /path/to/sam2_tracks \
        --output out.json --limit 2 --debug_json debug.json

Defaults (config keys): --tracks_dir train_tracks_dir, --output_dir <train_gt_root>/segment_captions.
"""

import argparse
import base64
import io
import json
import math
import os
import re
import sys
import time
from collections import OrderedDict, defaultdict

import cv2
import numpy as np
import requests

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))  # repo root
from egospark_paths import path as config_path, REPO  # noqa: E402
sys.path.insert(0, os.path.join(REPO, 'data_pipeline', 'stage3_key_events'))
from openai_compat import Session as OpenAISession, is_openai  # noqa: E402
from PIL import Image

# --------------------------------------------------------------------------- #
# defaults
# --------------------------------------------------------------------------- #
# Post-processed tracking (--tracks_dir): dedup_sam2_tracks.py has already
# collapsed the duplicate trajectories video-wide, so a raw track id here is
# already one physical object and no per-segment identity resolution is needed.
DEFAULT_PORT = 8004
DEFAULT_MODEL = 'Qwen/Qwen3.6-27B'

# 15 FPS is the native rate of these videos, so this sends every frame of a
# segment shorter than MAX_SEGMENT_FRAMES / 15 = 5.33 s (93% of the segments
# we measured). 80 is where the server's video-token budget stops being able to
# keep frames at full 640x480: measured on the running Qwen3.6-27B, a frame
# costs 154 prompt tokens up to n=80 and the processor then downscales to fit
# (~121 tok/frame at n=96, ~74 at n=160). Raising the cap past 80 therefore
# buys time resolution with pixels, which is the wrong trade for the small
# objects these captions already struggle to name.
TARGET_SAMPLE_FPS = 15.0
MAX_SEGMENT_FRAMES = 80
MIN_SEGMENT_FRAMES = 2

# HOI class -> SAM2 entity type of the pool it may match against. class 1
# and class 2 are detector slots, not semantic roles: both draw from the
# single OBJECT pool and the same raw track may win both slots.
HOI_SLOTS = (('hand', 0, 'hand'),
             ('firstobject', 1, 'object'),
             ('secondobject', 2, 'object'))

# Which frames the trajectory handed to the model is sampled on. The HOI
# keyframes only matter for Step 1 (selecting the interaction tracks); the
# SAM2 json carries a box on EVERY native frame, so the trajectory itself
# is free to be denser.
#   hoi_keyframes -- the segment's HOI-DETR keyframes (~3 FPS)
#   native_frames -- every native frame in the segment (~15 FPS)
#   video_frames  -- exactly the frames sent to the model (~target_fps)
TRACK_MODES = ('hoi_keyframes', 'native_frames', 'video_frames')

# The three outputs are produced in two steps: naming gets its own request
# per object track, from close crops of that track; Roles and Caption then
# run on the video segment with those names supplied as input. There is no
# single-request mode -- a name decided from the whole segment was far less
# specific than one decided from the track's own crops.

# Naming input: the frames where the track's box is largest, cropped
# to the box plus a margin, with a thin outline traced along the SAM mask.
# Outline only -- filling the mask would repaint the object and break the
# colour/material attributes the naming rules ask for.
NAME_TOP_K = 6
NAME_CROP_PAD = 0.12
NAME_CONTOUR_PX = 2
NAME_CONTOUR_COLOR = (0, 255, 0)      # BGR
OUT_LONG_NAME = 448                   # crops are upscaled to this long side

# A parenthesised citation: one track id of either kind, or -- for HANDS
# ONLY -- several comma-separated ids.
#
# Two hands acting together are a collective the caption names once, "the
# hands (H_001, H_002) lift ...", and both ids are grounded because the
# hands are interchangeable in that phrase. Objects are not: "the cups
# (O_001, O_002)" leaves it undecided which id is which cup, and the
# object names come from the split naming step and have to stay attached
# to their own track. So an object always takes its own parenthesis.
#
# A group must be ids and commas only, so prose that merely happens to
# contain an id, e.g. "(where O_005 used to be)", is not read as a
# citation.
CITATION_GROUP_RE = re.compile(
    r'^\s*(?:'
    r'[HO]_\d+\s*'                      # a single hand or object id
    r'|H_\d+\s*(?:,\s*H_\d+\s*)+'     # or two or more hand ids
    r')$')

INVALID_COST = 1e6
BBOX_SCALE = 1000            # trajectory bboxes are integers in [0, 1000]
MAX_QWEN_RETRIES = 2


# --------------------------------------------------------------------------- #
# rectangular linear-sum assignment (scipy when available)
# --------------------------------------------------------------------------- #
try:
    from scipy.optimize import linear_sum_assignment as _lsa
    HUNGARIAN_BACKEND = 'scipy.optimize.linear_sum_assignment'
except ImportError:                                            # pragma: no cover
    _lsa = None
    HUNGARIAN_BACKEND = 'builtin_jonker_volgenant'


def _lsa_fallback(cost):
    """Exact Jonker-Volgenant, same contract as scipy's."""
    cost = np.asarray(cost, dtype=float)
    n, m = cost.shape
    if n == 0 or m == 0:
        return np.empty(0, int), np.empty(0, int)
    transposed = n > m
    if transposed:
        cost = cost.T
        n, m = m, n
    u = np.zeros(n + 1); v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=int); way = np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]; delta = np.inf; j1 = -1
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur; way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]; j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta; v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    rows, cols = [], []
    for j in range(1, m + 1):
        if p[j]:
            rows.append(p[j] - 1); cols.append(j - 1)
    rows = np.asarray(rows, int); cols = np.asarray(cols, int)
    if transposed:
        rows, cols = cols, rows
    order = np.argsort(rows)
    return rows[order], cols[order]


def linear_sum_assignment(cost):
    return _lsa(cost) if _lsa is not None else _lsa_fallback(cost)


# --------------------------------------------------------------------------- #
# COCO RLE decoding (mirrors track_hoi_sam2_v1.rle_encode)
# --------------------------------------------------------------------------- #
def _string_to_counts(s):
    counts, p, n = [], 0, len(s)
    while p < n:
        x, k, more = 0, 0, True
        while more:
            c = ord(s[p]) - 48
            p += 1
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            k += 1
            if not more and (c & 0x10):
                x |= (-1 << (5 * k))
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts


def rle_decode(rle):
    h, w = rle['size']
    flat = np.zeros(h * w, dtype=bool)
    pos, val = 0, False
    for c in _string_to_counts(rle['counts']):
        if val and c:
            flat[pos:pos + c] = True
        pos += c
        val = not val
    return flat.reshape((h, w), order='F')


# --------------------------------------------------------------------------- #
# geometry
# --------------------------------------------------------------------------- #
def bbox_mask_coverage(det_bbox, track_mask):
    """
    Fraction of the HOI detection box that ONE track's SAM2 mask fills.

        area(B_det & M_t) / area(B_det)

    Per track, never the union of the active masks. The tracking stage's
    m_non asks "is this detection already explained by ANY existing
    track?"; here the question is WHICH track explains it, so a union
    would answer the wrong question -- a detection sitting on hand A would
    look equally explained by hand B.

    Float boxes are rasterised with floor on x1/y1 and ceil on x2/y2, then
    clipped to the mask, and the denominator is that clipped pixel area.
    Returns 0.0 for a missing mask, an empty or out-of-frame box, or no
    intersection.
    """
    if not track_mask or not det_bbox:
        return 0.0
    mask = rle_decode(track_mask)
    h, w = mask.shape
    x1 = max(0, int(np.floor(det_bbox[0])));  y1 = max(0, int(np.floor(det_bbox[1])))
    x2 = min(w, int(np.ceil(det_bbox[2])));   y2 = min(h, int(np.ceil(det_bbox[3])))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    box_area = (x2 - x1) * (y2 - y1)
    return float(mask[y1:y2, x1:x2].sum()) / box_area


def bbox_iou(a, b):
    if not a or not b:
        return 0.0
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    ua = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return float(inter / ua) if ua > 0 else 0.0


# --------------------------------------------------------------------------- #
# loaders
# --------------------------------------------------------------------------- #
def load_boundaries(path, head=None):
    """EfficientGEBD boundary json -> video, fps, num_frames, boundaries."""
    with open(path) as f:
        data = json.load(f)
    heads = data['heads']
    if head is None:
        head = list(heads)[-1]
    if head not in heads:
        raise KeyError('head %s not in %s (available %s)' % (head, path, list(heads)))
    base = data.get('frame_index_base', 0)
    boundaries = sorted({int(b) - base for b in heads[head]['boundary_frame_idx']})
    return {'video': data['video'], 'fps': float(data['fps']),
            'num_frames': int(data['num_frames']), 'head': head,
            'boundaries': boundaries}


def load_segments(boundaries, num_frames):
    """Flat half-open [start_frame, end_frame) segments, chronological."""
    points = {0, int(num_frames)}
    for b in boundaries:
        b = int(b)
        if 0 < b < num_frames:
            points.add(b)
    points = sorted(points)
    return [(s, e) for s, e in zip(points[:-1], points[1:]) if e > s]


def load_tracking_result(tracks_dir, stem):
    """<tracks_dir>/<stem>_sam2_tracks.json plus per-frame indices."""
    path = os.path.join(tracks_dir, '%s_sam2_tracks.json' % stem)
    if not os.path.isfile(path):
        raise FileNotFoundError('no tracking json for %r at %s' % (stem, path))
    meta = json.load(open(path))
    # frame_idx -> {track_id: record}, active tracks only
    per_frame = {}
    for fr in meta['frames']:
        act = {t['track_id']: t for t in fr['tracks'] if t['active'] and t['bbox']}
        if act:
            per_frame[fr['frame_idx']] = act
    entity = {tid: r['entity_type'] for tid, r in meta['track_registry'].items()}
    # Every frame_idx in a tracking json is relative to the decoded range:
    # 0 is source frame clip.start_frame. Whole-video runs have start_frame 0,
    # a --start_sec/--end_sec run does not, and video-relative time has to add
    # it back. Older jsons predate the field, hence the 0 default.
    clip = meta.get('clip') or {}
    # Optional: CAPTION_PATH_REMAP="old_prefix=new_prefix" rewrites the video / HOI paths stored in the tracking json
    # (e.g. tracks made on another machine -> local root). Unset = unchanged behaviour.
    def _rm(p):
        r = os.environ.get('CAPTION_PATH_REMAP')
        if r and p:
            a, b = r.split('=', 1)
            if p.startswith(a): return b + p[len(a):]
        return p
    return {'path': path, 'meta': meta, 'per_frame': per_frame, 'entity': entity,
            'video_path': _rm(meta['video_path']), 'hoi_json': _rm(meta['hoi_json']),
            'native_fps': float(meta['native_fps']),
            'width': meta['width'], 'height': meta['height'],
            'clip_start_frame': int(clip.get('start_frame') or 0)}


def load_hoi_detections(path):
    """
    HOI keyframe json -> {frame_idx: {detections, hf, fs}}, plus the sorted
    keyframes.

    hf / fs are HOI-DETR's own interaction links, already thresholded by
    the detector (hf_interaction_thr / fs_interaction_thr). Their 'a' and
    'b' index into THIS frame's full `detections` list, so the list has to
    travel with them and the original index of a detection must survive
    any per-class filtering downstream.
    """
    hoi = json.load(open(path))
    by_frame = {}
    for kf in hoi['keyframes']:
        by_frame[int(kf['frame_idx'])] = {
            'detections': kf.get('detections', []),
            'hf': kf.get('hf', []) or [],
            'fs': kf.get('fs', []) or [],
        }
    meta = {k: v for k, v in hoi.items() if k != 'keyframes'}
    return by_frame, sorted(by_frame), meta


def validate_frame_alignment(bd, tr, hoi_meta, hoi_frames, segments, fps,
                             fps_overridden=False):
    """
    The boundary, tracking and HOI jsons must all index the SAME native
    frame timeline. When they do not, nothing raises -- every match is
    simply computed against the wrong frames -- so this is checked
    explicitly before any segment is processed.

    Fail-fast: video mismatch, fps mismatch, out-of-range frame index,
    invalid segment. Warning only: gaps a tracking json legitimately has
    (frames with no active track) and keyframes with no detections.
    """
    report, errors, warnings = [], [], []
    n = int(bd['num_frames'])

    b_stem = os.path.splitext(os.path.basename(bd['video']))[0]
    t_stem = os.path.splitext(os.path.basename(tr['video_path']))[0]
    stems = {'boundary': b_stem, 'tracking': t_stem}
    h_video = (hoi_meta or {}).get('video_path') or (hoi_meta or {}).get('video')
    if h_video:
        stems['hoi'] = os.path.splitext(os.path.basename(h_video))[0]
    if len(set(stems.values())) != 1:
        errors.append('video stem mismatch: %s' % stems)
    report.append(('video stem', 'OK (%s)' % b_stem if not errors else str(stems)))

    fpss = {'boundary': float(bd['fps']), 'tracking': float(tr['native_fps'])}
    h_fps = (hoi_meta or {}).get('native_fps') or (hoi_meta or {}).get('fps')
    if h_fps:
        fpss['hoi'] = float(h_fps)
    for k, v in fpss.items():
        report.append(('%s fps' % k, '%.6g' % v))
    ref = fpss['tracking']
    for k, v in fpss.items():
        if abs(v - ref) > 1e-3:
            errors.append('fps mismatch: %s' % fpss)
            break
    if fps_overridden and abs(fps - ref) > 1e-3:
        warnings.append('--fps %.6g overrides the native %.6g; frame indices are '
                        'unchanged but every reported time shifts' % (fps, ref))

    t_frames = [f['frame_idx'] for f in tr['meta']['frames']]
    n_meta = int(tr['meta'].get('num_frames', n))
    report.append(('num_frames', 'boundary %d / tracking %d' % (n, n_meta)))
    if n != n_meta:
        errors.append('num_frames mismatch: boundary %d vs tracking %d' % (n, n_meta))

    for name, idxs in (('boundary', bd['boundaries']), ('HOI keyframe', hoi_frames),
                       ('tracking frame', t_frames)):
        if not idxs:
            warnings.append('%s index list is empty' % name)
            report.append(('%s range' % name, 'EMPTY'))
            continue
        lo, hi = min(idxs), max(idxs)
        ok = lo >= 0 and hi < n
        report.append(('%s range' % name, '[%d, %d] %s' % (lo, hi, 'OK' if ok else 'OUT OF RANGE')))
        if not ok:
            errors.append('%s index out of [0, %d): [%d, %d]' % (name, n, lo, hi))

    for i, (a, b) in enumerate(segments, 1):
        if not (0 <= a < b <= n):
            errors.append('segment_%04d has invalid span [%d, %d) for %d frames'
                          % (i, a, b, n))
            break
    report.append(('segments', 'OK (%d)' % len(segments)
                   if not any('segment_' in e for e in errors) else 'INVALID'))

    # Two different things, never conflated: a frame the tracking json has
    # no record for at all (a coverage/timeline question), versus a frame
    # that has a record but no active track (a perfectly normal state).
    covered = set(t_frames)
    missing = [f for f in hoi_frames if f not in covered]
    if missing:
        warnings.append('%d/%d HOI keyframes have no tracking frame record; '
                        'first: %s' % (len(missing), len(hoi_frames), missing[:5]))
    report.append(('HOI kf with tracking frame record',
                   '%d/%d' % (len(hoi_frames) - len(missing), len(hoi_frames))))
    active_covered = set(tr['per_frame'])
    n_active = sum(1 for f in hoi_frames if f in active_covered)
    report.append(('HOI kf with >=1 active track',
                   '%d/%d' % (n_active, len(hoi_frames))))

    print('[Alignment Check]')
    for k, v in report:
        print('  %-28s: %s' % (k, v))
    for w in warnings:
        print('  [warn] %s' % w)
    sample = [f for f in hoi_frames if f in covered][:3]
    if sample:
        print('  sample HOI frame_idx present in tracking timeline: %s' % sample)
    if errors:
        print('  alignment                   : FAIL')
        raise ValueError('frame-index alignment check failed:\n- '
                         + '\n- '.join(errors))
    print('  alignment                   : PASS')
    return {'report': dict(report), 'warnings': warnings}


# --------------------------------------------------------------------------- #
# step 1 -- HOI <-> SAM2 matching and raw-track selection
# --------------------------------------------------------------------------- #
def hungarian_match_hoi_to_tracks(dets, pool, iou_thr, mask_cov_thr):
    """
    One HOI class at one frame -> final 1:1 assignments, in two stages.

    Stage 1 is the original IoU-gated Hungarian and its matches are FINAL.
    The IoU gate is applied to the COST MATRIX, not to the solution: an
    edge below the threshold can never be a valid match, so letting it
    compete would let it crowd out valid ones.

    Stage 2 then takes ONLY the detections and tracks Stage 1 left over
    and runs a second, independent 1:1 Hungarian on per-track mask
    coverage (cost = 1 - coverage, gate = mask_cov_thr). It exists because
    a SAM2 hand mask that also covers the forearm gives a box several
    times the size of the HOI hand box: the boxes overlap poorly while the
    detection sits almost entirely inside the mask. The tracking stage
    already treats that case as "not a new object"; Stage 2 is the
    captioning-stage counterpart, but per track rather than over the mask
    union, so it names WHICH track explains the detection.

    `pool` is [(track_id, track_record)] for the active tracks of this
    entity type at this frame; the record carries both 'bbox' and 'mask',
    so no other structure has to be consulted.

    Returns [{detection_idx, track_id, match_type, bbox_iou,
              mask_coverage}], where match_type is 'bbox_iou' or
    'mask_fallback'. A fallback record keeps the REAL bbox IoU, low as it
    is, so nothing downstream can mistake it for a clean IoU match.
    """
    if not dets or not pool:
        return []
    track_ids = [tid for tid, _ in pool]
    boxes = [rec['bbox'] for _, rec in pool]
    iou = np.array([[bbox_iou(d['box'], tb) for tb in boxes] for d in dets],
                   dtype=float)

    # ---- stage 1: IoU-gated Hungarian, frozen -----------------------
    valid = iou >= iou_thr
    cost = np.where(valid, 1.0 - iou, INVALID_COST)
    rows, cols = linear_sum_assignment(cost)
    out = []
    det_taken, trk_taken = set(), set()
    for i, j in zip(rows, cols):
        if not valid[i, j]:
            continue
        det_taken.add(int(i)); trk_taken.add(int(j))
        out.append({'detection_idx': int(i), 'track_id': track_ids[int(j)],
                    'match_type': 'bbox_iou',
                    'bbox_iou': float(iou[i, j]),
                    # cheap to report and useful when comparing the stages
                    'mask_coverage': None})

    # ---- stage 2: per-track mask fallback on the leftovers -----------
    free_d = [i for i in range(len(dets)) if i not in det_taken]
    free_t = [j for j in range(len(pool)) if j not in trk_taken]
    if free_d and free_t:
        cov = np.array([[bbox_mask_coverage(dets[i]['box'], pool[j][1].get('mask'))
                         for j in free_t] for i in free_d], dtype=float)
        ok = cov >= mask_cov_thr
        if ok.any():
            fcost = np.where(ok, 1.0 - cov, INVALID_COST)
            frows, fcols = linear_sum_assignment(fcost)
            for a, b in zip(frows, fcols):
                if not ok[a, b]:
                    continue
                i, j = free_d[int(a)], free_t[int(b)]
                out.append({'detection_idx': int(i), 'track_id': track_ids[j],
                            'match_type': 'mask_fallback',
                            # the real IoU, below the stage-1 gate
                            'bbox_iou': float(iou[i, j]),
                            'mask_coverage': float(cov[a, b])})
    out.sort(key=lambda m: m['detection_idx'])
    return out


def select_interaction_tracks(seg_keyframes, hoi_by_frame, per_frame, entity,
                              hand_thr, object_thr, mask_cov_thr):
    """
    Interaction-relevant tracks = HOI-DETR hf/fs relations projected into
    track space. No segment-level quality / coverage threshold is involved.

    Per keyframe:

      1. Only detections that are an ENDPOINT of an hf/fs link may enter
         the Hungarian matching at all:

             hand         <- {e['a'] for e in hf}
             firstobject  <- {e['b'] for e in hf}  then  {e['a'] for e in fs}
             secondobject <- {e['b'] for e in fs}

         Gating before the assignment, not after, is the point: a
         detection that is not part of any interaction must not be allowed
         to occupy a SAM2 track and shut an endpoint out of it. hf/fs index
         the FULL detections list, so the original index is carried through
         the per-class subset.

      2. Each phase goes through the existing two-stage matcher (IoU
         Hungarian, then the per-track mask fallback). firstobject runs in
         TWO phases: the hf endpoints first, and only the object tracks
         they left over are offered to the fs-only endpoints. hf is the
         hand-rooted evidence, so it gets first claim; a detection that is
         an endpoint of both keeps the mapping its hf phase gave it,
         because it never re-enters the fs phase.

      3. A link is GROUNDED when both of its endpoints resolved to a track
         AND those tracks are different:
             hf: hand det -> H, firstobject det -> F  =>  H --hf--> F
             fs: first det -> F, second det -> S      =>  F --fs--> S
         The two object slots share one pool, so both ends of an fs link
         can resolve to the same track; that is one object matched twice,
         not a relation between two objects, and it is dropped.

    The segment graph is HAND-ROOTED. hf anchors a real human-object
    interaction; fs on its own does not:

      * no grounded hf anywhere in the segment -> every slot is empty, and
        the segment falls through to the existing no-track captioning path,
        even if fs edges were grounded;
      * otherwise the hand and firstobject endpoints of the grounded hf
        edges are kept, and a grounded fs edge F --> S contributes S only
        when F is one of those hf-grounded firstobject tracks.

    The hf and the fs need not be on the same keyframe: the same raw track
    may be hf-grounded on one and fs-grounded on another. That is deliberate,
    for recall.

    No segment-level score is computed: bbox IoU only ever gates the
    frame-level association, and the link graph alone decides which tracks
    are kept. The one number carried forward is paired_keyframes, the
    count of keyframes on which a raw track was grounded FOR THAT SLOT; it
    is reported, never gated on, and a track selected for two slots keeps
    a separate count for each.
    """
    n_keyframes = len(seg_keyframes)
    active_count = defaultdict(int)
    frame_log = []
    grounded = []          # (frame, kind, slot_a, track_a, iou_a, slot_b, track_b, iou_b)

    for f in seg_keyframes:
        act = per_frame.get(f, {})
        for tid in act:
            active_count[tid] += 1
        kf = hoi_by_frame.get(f) or {}
        dets = kf.get('detections', [])
        hf, fs = kf.get('hf', []), kf.get('fs', [])

        # Which detections may enter the matching, per slot -- and for
        # firstobject, in what ORDER. hf is the hand-rooted evidence, so an
        # hf firstobject endpoint gets first claim on the object tracks; an
        # fs-only endpoint competes afterwards for whatever is left. Run as
        # one pool, a detection that only participates in an fs link could
        # take the track an hf endpoint needed.
        hf_first = {e['b'] for e in hf}
        fs_first = {e['a'] for e in fs}
        phases = {
            'hand':         [('hf', {e['a'] for e in hf})],
            'firstobject':  [('hf', hf_first),
                             ('fs_only', fs_first - hf_first)],
            'secondobject': [('fs', {e['b'] for e in fs})],
        }

        rec = {'frame_idx': f, 'num_hf_links': len(hf), 'num_fs_links': len(fs),
               'slots': {}}
        by_slot = {}                      # slot -> {original det idx: match}
        for slot, class_id, etype in HOI_SLOTS:
            # the record, not just the box: stage 2 needs this frame's mask
            pool_all = [(tid, t) for tid, t in act.items()
                        if entity.get(tid) == etype]
            thr = hand_thr if etype == 'hand' else object_thr
            taken, assignments, phase_log = set(), [], []
            for phase, allowed in phases[slot]:
                sub_idx = [i for i, d in enumerate(dets)
                           if d['class_id'] == class_id and i in allowed]
                # a detection matched in an earlier phase is not re-offered,
                # so an hf/fs shared endpoint keeps its hf mapping
                pool = [pt for pt in pool_all if pt[0] not in taken]
                ms = (hungarian_match_hoi_to_tracks(
                          [dets[i] for i in sub_idx], pool, thr, mask_cov_thr)
                      if sub_idx and pool else [])
                for m in ms:
                    taken.add(m['track_id'])
                    assignments.append((sub_idx[m['detection_idx']], phase, m))
                n_fb = sum(1 for m in ms if m['match_type'] == 'mask_fallback')
                phase_log.append({
                    'phase': phase,
                    'num_link_endpoint_detections': len(sub_idx),
                    'link_endpoint_detection_idx': sub_idx,
                    'num_tracks_offered': len(pool),
                    'num_iou_matches': len(ms) - n_fb,
                    'num_mask_fallback_matches': n_fb})

            by_slot[slot] = {i: m for i, _phase, m in assignments}
            n_fb = sum(1 for _, _, m in assignments
                       if m['match_type'] == 'mask_fallback')
            rec['slots'][slot] = {
                'num_detections_of_class':
                    sum(1 for d in dets if d['class_id'] == class_id),
                'num_link_endpoint_detections':
                    sum(p['num_link_endpoint_detections'] for p in phase_log),
                'link_endpoint_detection_idx':
                    sorted({i for p in phase_log
                            for i in p['link_endpoint_detection_idx']}),
                'num_tracks_in_pool': len(pool_all),
                'pool': [t for t, _ in pool_all],
                'iou_threshold': thr,
                'mask_coverage_threshold': mask_cov_thr,
                'num_iou_matches': len(assignments) - n_fb,
                'num_mask_fallback_matches': n_fb,
                'phases': phase_log,
                'assignments': [
                    {'detection_idx': i,
                     'slot_detection_idx': m['detection_idx'],
                     'phase': phase,
                     'track_id': m['track_id'],
                     'match_type': m['match_type'],
                     # 'iou' kept under its old name for readers of this log
                     'iou': round(m['bbox_iou'], 6),
                     'bbox_iou': round(m['bbox_iou'], 6),
                     'mask_coverage': (None if m['mask_coverage'] is None
                                       else round(m['mask_coverage'], 6))}
                    for i, phase, m in sorted(assignments)]}

        links = []
        for kind, edges, (sa, sb) in (('hf', hf, ('hand', 'firstobject')),
                                      ('fs', fs, ('firstobject', 'secondobject'))):
            for e in edges:
                ma, mb = by_slot[sa].get(e.get('a')), by_slot[sb].get(e.get('b'))
                # firstobject and secondobject are matched independently
                # against the SAME object pool, so both ends of an fs link
                # can land on one track. That is not a relation between two
                # objects, it is one object matched twice, so the link is
                # not grounded. (hf cannot hit this: its ends are a hand
                # track and an object track.)
                same_track = (ma is not None and mb is not None
                              and ma['track_id'] == mb['track_id'])
                entry = {'link': kind, 'prob': e.get('prob'),
                         'a_detection_idx': e.get('a'), 'b_detection_idx': e.get('b'),
                         'a_slot': sa, 'b_slot': sb,
                         'a_track_id': None if ma is None else ma['track_id'],
                         'b_track_id': None if mb is None else mb['track_id'],
                         'both_ends_same_track': same_track,
                         'grounded': (ma is not None and mb is not None
                                      and not same_track),
                         # set after the segment's hf roots are known
                         'retained': None}
                links.append(entry)
                if entry['grounded']:
                    grounded.append((f, kind, sa, ma['track_id'], ma['bbox_iou'],
                                     sb, mb['track_id'], mb['bbox_iou'], entry))
        rec['links'] = links
        rec['num_grounded_links'] = sum(1 for x in links if x['grounded'])
        frame_log.append(rec)

    # -- hand-rooted segment rule ------------------------------------------
    hf_edges = [g for g in grounded if g[1] == 'hf']
    hf_first_tracks = {g[6] for g in hf_edges}      # F of every grounded hf
    keep = []
    if hf_edges:                                    # no hf anchor -> nothing
        keep += hf_edges
        keep += [g for g in grounded
                 if g[1] == 'fs' and g[3] in hf_first_tracks]
    kept_ids = {id(g[8]) for g in keep}
    for r in frame_log:
        for e in r['links']:
            e['retained'] = bool(e['grounded'] and id(e) in kept_ids)

    paired_frames = defaultdict(set)
    partners = defaultdict(set)
    for f, _kind, sa, ta, _ia, sb, tb, _ib, _e in keep:
        for slot, tid, other in ((sa, ta, tb), (sb, tb, ta)):
            # a frame counts once per track even when several retained
            # links on it name the same track
            paired_frames[(slot, tid)].add(f)
            partners[(slot, tid)].add(other)

    selected, scores = {}, {}
    for slot, _, etype in HOI_SLOTS:
        ranked = [{
            'track_id': tid,
            # how many of the segment's keyframes this raw track was
            # grounded on. Reported, and the tie-break when two raw tracks
            # qualifies for more than one slot; never a gate.
            'paired_keyframes': len(frames),
            'partner_track_ids': sorted(partners[(slot, tid)]),
            'active_keyframes': active_count[tid],
            'num_segment_keyframes': n_keyframes,
            'selected': True,
        } for (sl, tid), frames in paired_frames.items()
            if sl == slot and frames]
        # deterministic order only: most-grounded first, then by id
        ranked.sort(key=lambda r: (-r['paired_keyframes'], r['track_id']))
        scores[slot] = ranked
        selected[slot] = [dict(r) for r in ranked]
    return selected, scores, frame_log


def build_trajectory(per_frame, traj_frames, track_id, fps, width, height,
                     segment_start_frame, clip_start_frame=0):
    """
    One track's boxes over `traj_frames`, on both time bases.

    segment_time_sec is what the model reads: the segment's first frame is
    0.0, so it sees a clip starting at zero rather than absolute video time.
    video_time_sec is the same instant in the SOURCE video, which is what an
    external evaluation addresses a frame by; it adds the clip offset back,
    since frame_idx is relative to the decoded range.

    Neither is rounded. A downstream evaluation picks its own frames and
    derives their timestamps, so it needs the exact value, not a 2-decimal
    one; the prompt formats to 2 decimals itself.

    frame_idx stays the tracking json's own (clip-relative) index. Boxes are
    normalised to [0, BBOX_SCALE] integers against the original frame size.
    Frames where the track is not active are simply absent.
    """
    traj = []
    for f in traj_frames:
        rec = per_frame.get(f, {}).get(track_id)
        if rec is None:
            continue
        x1, y1, x2, y2 = rec['bbox']
        traj.append({'segment_time_sec': (f - segment_start_frame) / fps,
                     'video_time_sec': (clip_start_frame + f) / fps,
                     'frame_idx': int(f),
                     'bbox': [int(round(x1 / width * BBOX_SCALE)),
                              int(round(y1 / height * BBOX_SCALE)),
                              int(round(x2 / width * BBOX_SCALE)),
                              int(round(y2 / height * BBOX_SCALE))]})
    return traj


def build_qwen_current_tracks(selected, per_frame, traj_frames, fps,
                              width, height, segment_start_frame,
                              clip_start_frame=0):
    """
    One entry per selected raw track: its id and this segment's geometry.

    The tracking json this reads has already been de-duplicated video-wide
    by dedup_sam2_tracks.py, so a raw track id IS the identity -- there is
    no representative to map onto and no per-segment identity resolution.

    firstobject and secondobject draw from the same object pool, so one
    track can be selected for both. Entries are keyed by track id, because
    the trajectory depends only on the id: the slots decide WHICH tracks
    are sent, nothing more. The slot labels never reach the model -- Qwen
    sees {track_id, trajectory} and works out the hand / tool / target
    roles from the video -- so the per-slot grounding counts are kept in
    the provenance instead of being collapsed into one number.
    """
    by_slot = {}                      # track_id -> {slot: paired_keyframes}
    for slot, _, _ in HOI_SLOTS:
        for sel in selected.get(slot) or []:
            by_slot.setdefault(sel['track_id'], {})[slot] = sel['paired_keyframes']

    tracks, provenance = [], {}
    for tid, slots in by_slot.items():
        traj = build_trajectory(per_frame, traj_frames, tid, fps, width, height,
                                segment_start_frame, clip_start_frame)
        if not traj:
            continue
        tracks.append({'track_id': tid, 'trajectory': traj})
        provenance[tid] = {
            # kept for schema stability; with dedup upstream the source raw
            # track and the id the model sees are always the same
            'source_raw_track_id': tid,
            # every slot that grounded this track and on how many
            # keyframes; more than one entry means the track was selected
            # as both firstobject and secondobject
            'paired_keyframes_by_slot': slots,
            'slots': sorted(slots),
        }
    tracks.sort(key=lambda t: (t['track_id'][0] != 'H', t['track_id']))
    return tracks, provenance


def format_point(bbox):
    """One trajectory entry as it appears in the prompt."""
    x1, y1, x2, y2 = bbox
    return 'point=[%d,%d]' % (round((x1 + x2) / 2), round((y1 + y2) / 2))


def build_qwen_prompt(current_tracks, object_names):
    """
    The exact user text for the roles/caption request.

    OBJECT NAMES holds the names already decided for exactly these tracks
    by the naming step, so the roles and caption are written against fixed
    names rather than ones the model invents here.
    """
    lines = ['[OBJECT NAMES]']
    obj = {k: v for k, v in object_names.items() if k.startswith('O_')}
    lines += ['%s: %s' % (k, obj[k]) for k in sorted(obj)] or ['None']
    lines += ['', '[CURRENT TRACKS]']
    for t in current_tracks:
        lines.append('%s:' % t['track_id'])
        for pt in t['trajectory']:
            lines.append('  - t=%.2f, %s'
                         % (pt['segment_time_sec'], format_point(pt['bbox'])))
        lines.append('')
    return '\n'.join(lines).rstrip() + '\n'


# --------------------------------------------------------------------------- #
# system prompt
#
# This is the prompt the model actually receives, written out rather than
# derived: object naming is not part of it (each object track is named by its
# own earlier request, and the names arrive as OBJECT NAMES input), and every
# coordinate is a centre point, which is the only track-position format the
# user text produces.
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = """You are an expert annotator for egocentric human-object interaction videos.

Your task is to analyze one short egocentric video segment and produce:
1. role assignments for the current tracks,
2. a concise caption of the observable interaction.

You will receive:
- a VIDEO SEGMENT,
- OBJECT NAMES: the fixed semantic name of every CURRENT object track, already decided. Use these names exactly as given. Do not rename a CURRENT object track and do not invent a new semantic name for a CURRENT object track. Visible objects, parts or surfaces that are NOT in CURRENT TRACKS may still be mentioned naturally when needed to describe the interaction accurately, following the caption rules below.
- CURRENT TRACKS with only:
  - track_id
  - timestamped centre-point trajectory.

Each track position is the CENTRE POINT of the object's bounding box:
[x, y]
with coordinates normalized to the integer range [0,1000].
Only the centre is given, so the size and extent of an object are not encoded in these numbers -- judge size from the VIDEO itself.

A track ID beginning with H_ is a hand track.
A track ID beginning with O_ is an object track.

A hand track may belong to the camera wearer or to another person in view. The
wearer's hands enter the frame from the bottom or sides, close to the camera;
another person's hand is attached to that person's visible arm and body.

Treat the given track IDs as fixed: each ID denotes one physical entity for the whole segment -- never merge, split or reassign them.

## Task 1: Role matching

Assign CURRENT tracks to the following semantic interaction roles:

hand:
Every hand directly participating in the interaction, whether it is the camera
wearer's or another person's.
An H_ track that does not actually show a hand in the VIDEO (e.g. it covers a foot,
a leg, or an object) is never assigned to "hand".

tool:
Every object used as an instrument or intermediary by a hand to act on, manipulate, or transform another object.

target:
Every object that is directly acted on or visibly affected by the current interaction -- including objects that are transformed, opened, cut, poured into, moved, attached, detached, or otherwise directly manipulated.

Role distinction:
- An object that a participating hand holds, carries, or manipulates during this
  segment (including holding it steady while the other hand acts on it) takes part
  in the interaction: assign it to tool or target according to the rules below.
  Leave a CURRENT object unroled only when no hand acts on it in this segment.
- If an object is being used as an instrument to act on another object, assign it as tool, not as target merely because the hand is holding or moving it.
- If the main action is manipulating the would-be tool itself (e.g. picking up a knife, opening scissors, putting down a spoon), then that object is the target for that action and there may be no tool.
- Prefer an object track to hold only one of tool and target; assign it to both only when the observed interaction genuinely supports both roles.

Multiple tracks per role:
- Each role is a list, not a single slot: evaluate every CURRENT track independently against each role definition and include every track that satisfies it.
- If multiple CURRENT tracks satisfy the definition of "tool", include all of them in "tool".
- If multiple CURRENT tracks satisfy the definition of "target", include all of them in "target".
- When multiple hands participate simultaneously, evaluate the object associated with each hand independently. If different objects are directly acted on, include all such objects in "target"; if one or more objects are used as instruments, include those tracks in "tool" instead.
- Do not reduce a multi-object interaction to a single tool or target for simplicity.
- A surface or container that only supports or contains another object is not a target unless it is itself directly manipulated or visibly changed in the segment.

Important rules:
- Roles must be inferred from the VIDEO, not from track order.
- A direct hand-object interaction may have no tool. In that case, "tool" must be [].
- Every CURRENT TRACK was selected because a hand-object interaction involving it was detected in this segment, so assign a role to a track whenever the VIDEO supports one.
- Leave a track unroled when the VIDEO does not support any of the three roles.
- Use only track IDs listed in CURRENT TRACKS.
- Never invent a track ID.
- Role values must always be JSON arrays, and any of them may hold more than one track ID.
- An empty "target" means that the VIDEO shows no CURRENT object that is directly acted on or visibly affected. Do not output an empty "target" merely because several candidate objects are involved; include every track that satisfies the target definition.

## Task 2: Caption

Write one concise caption describing the main observable hand-object interaction
in the current video segment.

Base the caption on both:
1. the visual evidence in the VIDEO, and
2. the temporal trajectories of the CURRENT TRACKS.

The track trajectories provide spatio-temporal grounding for where each hand
and object is located and how it moves over time.

Focus primarily on the CURRENT TRACKS assigned to the hand, tool, and target
roles. Use their trajectories together with the VIDEO to follow these entities
through the segment and to understand how the participating hand moves with
respect to the relevant object(s).

CURRENT TRACKS that are not assigned to hand, tool, or target may also be used
as supporting context when their trajectories help clarify the observed
interaction or relevant spatial relationships.

Trajectory coordinates are supporting spatio-temporal evidence. They are not
sufficient by themselves to establish a semantic action, spatial relationship
change, or object-state transition; such descriptions must also be visually
supported by the VIDEO.

### What to describe

First, describe the observable movement of the participating hand track(s) and
the specific manipulation applied to the relevant role-assigned object
track(s). Describe how the hand approaches, contacts, grasps, holds, releases,
pushes, pulls, lifts, lowers, rotates, presses, or otherwise manipulates the
object when that motion is visually supported.

When a tool is involved, describe how the hand moves or controls the tool with
respect to the target object.

Then, only if clearly visible in the VIDEO, describe any concurrent or
subsequent change in the involved object's location, pose, spatial
relationship, or physical state.

Possible observable changes include:

- Location or pose:
  the object moves to a different location, is lifted or lowered, translated,
  rotated, tilted, or otherwise changes pose.

- Spatial relationship:
  the object moves onto, into, out of, off, toward, or away from another
  object or surface; becomes attached or detached; or changes its visible
  spatial relationship to another entity.

- Physical state:
  the object visibly changes from closed to open, intact to separated,
  folded to unfolded, full to empty, or undergoes another directly visible
  state transition.

For a before-to-after description, BOTH the earlier and later states or
relationships must be observable within this video segment.

### Evidence rules

- Describe only events and changes that are directly observable in this segment.
- Use the CURRENT TRACK trajectories to help identify and follow the relevant
  hand and object over time.
- Do not infer an object change from the action verb alone.
- Do not infer a final state merely because it would normally result from the
  observed hand motion.
- Do not infer that an object was released, opened, closed, inserted, removed,
  attached, detached, cut, separated, filled, emptied, or otherwise changed
  unless the corresponding visual evidence is present.
- If the hand manipulation is visible but no object-level change is clearly
  observable, describe only the hand-object manipulation.
- If an object change is visible, state only the change that can actually be
  verified from the VIDEO.
- Describe multiple tightly connected interactions in temporal order when
  necessary, but keep the caption concise.
- Do not infer intentions, goals, hidden causes, unseen consequences, or future
  outcomes.
- Do not treat temporal succession alone as evidence that one event caused
  another.
- Do not describe irrelevant background objects.

Track IDs in the caption:

Write the caption as plain natural language. Never write role labels such as
"tool: knife" or "target: tomato" in the caption.

Entities fall into three cases:

(A) A CURRENT TRACK you assigned to the hand, tool or target role.
- It must appear in the caption, and every mention must be immediately grounded
  by the corresponding track ID(s) in parentheses.
- Use the object name given in OBJECT NAMES, exactly as given.
- Refer to the same track with the same wording every time: if OBJECT NAMES
  gives "white cup", write "the white cup (O_003)" at every mention -- never
  shorten it to "the cup", and never replace it with a pronoun such as "it".
- Example: "The right hand (H_001) grasps the cup (O_003) and lifts the cup
  (O_003) off the table."

(B) A CURRENT TRACK with no role.
- Prefer to mention it when it gives spatial context for the observed
  interaction (e.g. a surface, a container, or a nearby object that no hand acts
  on); omit it only when it plays no visible part.
- If you mention it, every occurrence must be followed by its track ID in
  parentheses, using the name given in OBJECT NAMES at every mention.
- Example: "The hand (H_006) moves the spoon (O_014) beside the cup (O_003)."

(C) Any other visible object, part, or surface that is NOT in CURRENT TRACKS.
- You may mention it whenever it is needed to describe the interaction
  accurately.
- It has no track ID, so write it with no parentheses.
- Never attach a track ID to it, and never invent a track ID.

Hand wording:
- Call the camera wearer's hands "the left hand", "the right hand" or "the hand".
- Call a hand of another person "another person's hand (H_xxx)" (or "the other
  person's left hand" when the side is clear). Never describe another person's
  action as the camera wearer's.
- Do not group a wearer's hand and another person's hand in one parenthesis.

Multiple hands:
- When a single plural expression jointly refers to multiple CURRENT hand
  tracks, their IDs may be grouped in one pair of parentheses, separated by
  commas, e.g. "The hands (H_001, H_002) lift the box (O_003)."
- Grouped citations are allowed only for hand tracks.
- Do not group multiple object IDs or mix hand and object IDs in the same
  parentheses.

Do not mention a CURRENT tracked entity without its ID, even if the same ID
already appeared earlier in the sentence. Repeating the same entity is allowed,
but prefer to phrase the caption so that each tracked entity is mentioned only
when necessary.

Having a track ID in the caption does NOT mean the entity must hold a role:
case (B) entities are cited with their IDs and have no role.

Camera motion:
- Camera motion, head motion, ego-motion, zooming, panning, or viewpoint change
  is not an interaction by itself.
- Never describe camera or viewpoint motion in the output.
- Do not interpret apparent track-coordinate displacement caused only by camera
  motion as object motion.
- In egocentric video the camera moves with the wearer's head. If the object and
  its background shift together in the frame, the object has not moved: an object
  moved only if its position changes relative to the surface it rests on or to
  the hand holding it.
- If meaningful hand/object activity occurs together with camera motion, ignore
  the camera motion and describe only the meaningful interaction.
- If the segment contains only camera or viewpoint motion and no observable
  hand-object interaction, leave all roles empty and output exactly:
  "No hand-object interaction is observable in this segment."
  This sentence is the whole caption: cite no track IDs and do not add anything to it.

## Output format

Return exactly the following two sections, in this order, and nothing else.

Use the section headings exactly as written.
Each section must be enclosed in triple backticks.

### Roles
```json
{
  "hand": ["<hand_track_id>", "<hand_track_id>"],
  "tool": ["<object_track_id>"],
  "target": ["<object_track_id>", "<object_track_id>"]
}
```

### Caption
```text
<one concise natural-language caption with track IDs in parentheses>
```

If a role is absent, output an empty list.

Do not output explanations, confidence scores, notes, Markdown bullets, or any text outside these two sections.

# Examples

Example 1 - Single atomic action with a visible state change

Input:

OBJECT NAMES:
O_003: cup

CURRENT TRACKS:
H_001:
  - t=0.00, point=[745,730]
  - t=0.33, point=[720,695]

O_003:
  - t=0.00, point=[390,560]
  - t=0.33, point=[430,500]

Output:

### Roles
```json
{
  "hand": ["H_001"],
  "tool": [],
  "target": ["O_003"]
}
```

### Caption
```text
The right hand (H_001) grasps the cup (O_003) and lifts the cup (O_003) off the table.
```

Example 2 - Tool-mediated action with a visibly observed target effect

Input:

OBJECT NAMES:
O_005: knife
O_008: tomato

CURRENT TRACKS:
H_002:
  - t=0.00, point=[750,710]
  - t=0.33, point=[735,705]

O_005:
  - t=0.00, point=[560,535]
  - t=0.33, point=[548,530]

O_008:
  - t=0.00, point=[355,555]
  - t=0.33, point=[350,550]

Output:

### Roles
```json
{
  "hand": ["H_002"],
  "tool": ["O_005"],
  "target": ["O_008"]
}
```

### Caption
```text
The right hand (H_002) uses the knife (O_005) to slice through the tomato (O_008), visibly separating a piece of the tomato (O_008).
```

Example 2b - Manipulating the object itself, with no further observable change

Input:

OBJECT NAMES:
O_005: knife

CURRENT TRACKS:
H_002:
  - t=0.00, point=[750,710]
  - t=0.33, point=[720,675]

O_005:
  - t=0.00, point=[560,535]
  - t=0.33, point=[610,495]

Output:

### Roles
```json
{
  "hand": ["H_002"],
  "tool": [],
  "target": ["O_005"]
}
```

### Caption
```text
The right hand (H_002) grasps the knife (O_005).
```

Example 3 - Two tightly connected interactions in temporal order, with two objects affected

Input:

OBJECT NAMES:
O_011: container lid
O_012: glass jar

CURRENT TRACKS:
H_004:
  - t=0.00, point=[645,715]
  - t=0.33, point=[635,690]
  - t=0.67, point=[620,560]

O_011:
  - t=0.00, point=[410,475]
  - t=0.33, point=[418,470]
  - t=0.67, point=[432,350]

O_012:
  - t=0.00, point=[408,560]
  - t=0.33, point=[408,560]
  - t=0.67, point=[408,560]

Output:

### Roles
```json
{
  "hand": ["H_004"],
  "tool": [],
  "target": ["O_011", "O_012"]
}
```

### Caption
```text
The hand (H_004) rotates the container lid (O_011) and then lifts the container lid (O_011) off the glass jar (O_012), uncovering the opening of the glass jar (O_012).
```

Example 4 - Reusing an existing known object name

Input:

OBJECT NAMES:
O_003: white cup

CURRENT TRACKS:
H_001:
  - t=0.00, point=[730,730]
  - t=0.33, point=[700,710]

O_003:
  - t=0.00, point=[410,515]
  - t=0.33, point=[470,555]

Output:

### Roles
```json
{
  "hand": ["H_001"],
  "tool": [],
  "target": ["O_003"]
}
```

### Caption
```text
The hand (H_001) places the white cup (O_003) on the counter and releases the white cup (O_003).
```

Example 5 - A current track with no role is still cited with its ID

Input:

OBJECT NAMES:
O_003: cup
O_014: spoon

CURRENT TRACKS:
H_006:
  - t=0.00, point=[740,515]
  - t=0.67, point=[730,615]
  - t=1.33, point=[750,645]

O_003:
  - t=0.00, point=[350,525]
  - t=0.67, point=[350,525]
  - t=1.33, point=[350,525]

O_014:
  - t=0.00, point=[560,450]
  - t=0.67, point=[552,540]
  - t=1.33, point=[550,560]

Output:

### Roles
```json
{
  "hand": ["H_006"],
  "tool": [],
  "target": ["O_014"]
}
```

### Caption
```text
The hand (H_006) places the spoon (O_014) on the table beside the cup (O_003).
```

Example 6 - Camera motion only: every track shifts together, no interaction

Input:

OBJECT NAMES:
O_003: cup

CURRENT TRACKS:
H_001:
  - t=0.00, point=[745,600]
  - t=0.33, point=[655,595]

O_003:
  - t=0.00, point=[350,525]
  - t=0.33, point=[260,520]

Output:

### Roles
```json
{
  "hand": [],
  "tool": [],
  "target": []
}
```

### Caption
```text
No hand-object interaction is observable in this segment.
```

Example 7 - Visible containment relation change

Input:

OBJECT NAMES:
O_020: small block
O_021: container

CURRENT TRACKS:
H_007:
  - t=0.00, point=[690,470]
  - t=0.33, point=[670,590]

O_020:
  - t=0.00, point=[650,390]
  - t=0.33, point=[635,580]

O_021:
  - t=0.00, point=[640,640]
  - t=0.33, point=[638,638]

Output:

### Roles
```json
{
  "hand": ["H_007"],
  "tool": [],
  "target": ["O_020"]
}
```

### Caption
```text
The hand (H_007) lowers the small block (O_020) into the container (O_021); the small block (O_020) is then visible inside the container (O_021).
```

Example 8 - Two hands acting together on one object

Input:

OBJECT NAMES:
O_009: cardboard box

CURRENT TRACKS:
H_001:
  - t=0.00, point=[310,690]
  - t=0.50, point=[315,560]

H_002:
  - t=0.00, point=[705,700]
  - t=0.50, point=[700,570]

O_009:
  - t=0.00, point=[505,695]
  - t=0.50, point=[505,565]

Output:

### Roles
```json
{
  "hand": ["H_001", "H_002"],
  "tool": [],
  "target": ["O_009"]
}
```

### Caption
```text
The hands (H_001, H_002) grasp the cardboard box (O_009) on both sides and lift the cardboard box (O_009) off the floor.
```

Example 9 - Two hands acting on two different objects

Input:

OBJECT NAMES:
O_016: folded towel
O_017: closet door

CURRENT TRACKS:
H_003:
  - t=0.00, point=[290,620]
  - t=0.50, point=[295,470]

H_005:
  - t=0.00, point=[730,540]
  - t=0.50, point=[800,520]

O_016:
  - t=0.00, point=[320,600]
  - t=0.50, point=[322,455]

O_017:
  - t=0.00, point=[690,470]
  - t=0.50, point=[770,455]

Output:

### Roles
```json
{
  "hand": ["H_003", "H_005"],
  "tool": [],
  "target": ["O_016", "O_017"]
}
```

### Caption
```text
The left hand (H_003) lifts the folded towel (O_016) off the shelf while the right hand (H_005) pushes the closet door (O_017) further open.
```
"""

# --selection all: CURRENT TRACKS are every tracked entity visible in the
# segment, not an interaction-based selection, so the selection premise of the
# roles rules is replaced.
SYSTEM_PROMPT_ALL_TRACKS = SYSTEM_PROMPT.replace(
    "- Every CURRENT TRACK was selected because a hand-object interaction involving it was detected in this segment, so assign a role to a track whenever the VIDEO supports one.",
    "- CURRENT TRACKS are all tracked hands and objects visible in this segment. Assign each track "
    "to every role whose definition it satisfies in the VIDEO.")

# --output_order caption_first: the caption is written first (Task 1) and the
# roles are then derived from it (Task 2), so the caption rules no longer refer
# to already-assigned roles. The examples are those of SYSTEM_PROMPT with the
# two output sections in the caption-first order.
SYSTEM_PROMPT_CAPTION_FIRST_BODY = """You are an expert annotator for egocentric human-object interaction videos.

Your task is to analyze one short egocentric video segment and produce:
1. a concise caption of the observable interaction,
2. role assignments for the current tracks, derived from that caption and the VIDEO.

You will receive:
- a VIDEO SEGMENT,
- OBJECT NAMES: the fixed semantic name of every CURRENT object track, already decided. Use these names exactly as given. Do not rename a CURRENT object track and do not invent a new semantic name for a CURRENT object track. Visible objects, parts or surfaces that are NOT in CURRENT TRACKS may still be mentioned naturally when needed to describe the interaction accurately, following the caption rules below.
- CURRENT TRACKS with only:
  - track_id
  - timestamped centre-point trajectory.

Each track position is the CENTRE POINT of the object's bounding box:
[x, y]
with coordinates normalized to the integer range [0,1000].
Only the centre is given, so the size and extent of an object are not encoded in these numbers -- judge size from the VIDEO itself.

A track ID beginning with H_ is a hand track.
A track ID beginning with O_ is an object track.

A hand track may belong to the camera wearer or to another person in view. The
wearer's hands enter the frame from the bottom or sides, close to the camera;
another person's hand is attached to that person's visible arm and body.
An H_ track may also be a tracking error that does not actually show a hand in the
VIDEO (e.g. it covers a foot, a leg, or an object): never describe such a track as a
hand in the caption, and never assign it to "hand".

Treat the given track IDs as fixed: each ID denotes one physical entity for the whole segment -- never merge, split or reassign them.

## Task 1: Caption

Write one concise caption describing the main observable hand-object interaction
in the current video segment.

Base the caption on both:
1. the visual evidence in the VIDEO, and
2. the temporal trajectories of the CURRENT TRACKS.

The track trajectories provide spatio-temporal grounding for where each hand
and object is located and how it moves over time.

Focus primarily on the CURRENT TRACKS that take part in the observed
interaction: the hands that act, the objects they hold, carry, use or
manipulate, and the objects they act on. Use their trajectories together with
the VIDEO to follow these entities through the segment and to understand how
the participating hand moves with respect to the relevant object(s).

Other CURRENT TRACKS may also be used as supporting context when their
trajectories help clarify the observed interaction or relevant spatial
relationships.

Trajectory coordinates are supporting spatio-temporal evidence. They are not
sufficient by themselves to establish a semantic action, spatial relationship
change, or object-state transition; such descriptions must also be visually
supported by the VIDEO.

### What to describe

First, describe the observable movement of the participating hand track(s) and
the specific manipulation applied to the object track(s) they act on. Describe
how the hand approaches, contacts, grasps, holds, releases, pushes, pulls,
lifts, lowers, rotates, presses, or otherwise manipulates the object when that
motion is visually supported.

When the hand uses one object as an instrument on another (e.g. a knife on a
tomato), describe how the hand moves or controls that instrument with respect
to the object it acts on.

Then, only if clearly visible in the VIDEO, describe any concurrent or
subsequent change in the involved object's location, pose, spatial
relationship, or physical state.

Possible observable changes include:

- Location or pose:
  the object moves to a different location, is lifted or lowered, translated,
  rotated, tilted, or otherwise changes pose.

- Spatial relationship:
  the object moves onto, into, out of, off, toward, or away from another
  object or surface; becomes attached or detached; or changes its visible
  spatial relationship to another entity.

- Physical state:
  the object visibly changes from closed to open, intact to separated,
  folded to unfolded, full to empty, or undergoes another directly visible
  state transition.

For a before-to-after description, BOTH the earlier and later states or
relationships must be observable within this video segment.

### Evidence rules

- Describe only events and changes that are directly observable in this segment.
- Use the CURRENT TRACK trajectories to help identify and follow the relevant
  hand and object over time.
- Do not infer an object change from the action verb alone.
- Do not infer a final state merely because it would normally result from the
  observed hand motion.
- Do not infer that an object was released, opened, closed, inserted, removed,
  attached, detached, cut, separated, filled, emptied, or otherwise changed
  unless the corresponding visual evidence is present.
- If the hand manipulation is visible but no object-level change is clearly
  observable, describe only the hand-object manipulation.
- If an object change is visible, state only the change that can actually be
  verified from the VIDEO.
- Describe multiple tightly connected interactions in temporal order when
  necessary, but keep the caption concise.
- Do not infer intentions, goals, hidden causes, unseen consequences, or future
  outcomes.
- Do not treat temporal succession alone as evidence that one event caused
  another.
- Do not describe irrelevant background objects.

Track IDs in the caption:

Write the caption as plain natural language. Never write role labels such as
"tool: knife" or "target: tomato" in the caption.

Entities fall into three cases. Because the roles in Task 2 follow the caption,
cite every case (A) track: a track left out of the caption cannot receive a role.

(A) A CURRENT TRACK that takes part in the interaction: a hand that acts, an
object that a hand holds, carries, uses or manipulates, or an object that is
acted on or visibly affected.
- It must appear in the caption, and every mention must be immediately grounded
  by the corresponding track ID(s) in parentheses.
- Use the object name given in OBJECT NAMES, exactly as given.
- Refer to the same track with the same wording every time: if OBJECT NAMES
  gives "white cup", write "the white cup (O_003)" at every mention -- never
  shorten it to "the cup", and never replace it with a pronoun such as "it".
- Example: "The right hand (H_001) grasps the cup (O_003) and lifts the cup
  (O_003) off the table."

(B) A CURRENT TRACK that takes no part in the interaction.
- Prefer to mention it when it gives spatial context for the observed
  interaction (e.g. a surface, a container, or a nearby object that no hand acts
  on); omit it only when it plays no visible part.
- If you mention it, every occurrence must be followed by its track ID in
  parentheses, using the name given in OBJECT NAMES at every mention.
- Example: "The hand (H_006) moves the spoon (O_014) beside the cup (O_003)."

(C) Any other visible object, part, or surface that is NOT in CURRENT TRACKS.
- You may mention it whenever it is needed to describe the interaction
  accurately.
- It has no track ID, so write it with no parentheses.
- Never attach a track ID to it, and never invent a track ID.

Hand wording:
- Call the camera wearer's hands "the left hand", "the right hand" or "the hand".
- Call a hand of another person "another person's hand (H_xxx)" (or "the other
  person's left hand" when the side is clear). Never describe another person's
  action as the camera wearer's.
- Do not group a wearer's hand and another person's hand in one parenthesis.

Multiple hands:
- When a single plural expression jointly refers to multiple CURRENT hand
  tracks, their IDs may be grouped in one pair of parentheses, separated by
  commas, e.g. "The hands (H_001, H_002) lift the box (O_003)."
- Grouped citations are allowed only for hand tracks.
- Do not group multiple object IDs or mix hand and object IDs in the same
  parentheses.

Do not mention a CURRENT tracked entity without its ID, even if the same ID
already appeared earlier in the sentence. Repeating the same entity is allowed,
but prefer to phrase the caption so that each tracked entity is mentioned only
when necessary.

Citing a track ID does NOT by itself mean the entity takes part in the
interaction: case (B) entities are cited with their IDs only as spatial context
and receive no role in Task 2.

Camera motion:
- Camera motion, head motion, ego-motion, zooming, panning, or viewpoint change
  is not an interaction by itself.
- Never describe camera or viewpoint motion in the output.
- Do not interpret apparent track-coordinate displacement caused only by camera
  motion as object motion.
- In egocentric video the camera moves with the wearer's head. If the object and
  its background shift together in the frame, the object has not moved: an object
  moved only if its position changes relative to the surface it rests on or to
  the hand holding it.
- If meaningful hand/object activity occurs together with camera motion, ignore
  the camera motion and describe only the meaningful interaction.
- If the segment contains only camera or viewpoint motion and no observable
  hand-object interaction, output exactly:
  "No hand-object interaction is observable in this segment."
  This sentence is the whole caption: cite no track IDs and do not add anything to it.
  All roles are then empty in Task 2.

## Task 2: Role matching

Assign CURRENT tracks to the following semantic interaction roles. Derive the
roles from your Task 1 caption together with the VIDEO:
- every hand track that your caption describes as acting goes to "hand";
- every object track that your caption describes as held, carried, used or
  manipulated by a hand, or as acted on or visibly affected, goes to "tool" or
  "target" according to the definitions and rules below;
- a track that your caption cites only as spatial context (case (B)), or does not
  cite at all, receives no role.
The roles and the caption must therefore agree: every track that holds a role is
cited in the caption, and every case (A) track in the caption holds a role.

hand:
Every hand directly participating in the interaction, whether it is the camera
wearer's or another person's.
An H_ track that does not actually show a hand in the VIDEO (e.g. it covers a foot,
a leg, or an object) is never assigned to "hand".

tool:
Every object used as an instrument or intermediary by a hand to act on, manipulate, or transform another object.

target:
Every object that is directly acted on or visibly affected by the current interaction -- including objects that are transformed, opened, cut, poured into, moved, attached, detached, or otherwise directly manipulated.

Role distinction:
- An object that a participating hand holds, carries, or manipulates during this
  segment (including holding it steady while the other hand acts on it) takes part
  in the interaction: assign it to tool or target according to the rules below.
  Leave a CURRENT object unroled only when no hand acts on it in this segment
  (in your caption it is then a case (B) track or not cited).
- If an object is being used as an instrument to act on another object, assign it as tool, not as target merely because the hand is holding or moving it.
- If the main action is manipulating the would-be tool itself (e.g. picking up a knife, opening scissors, putting down a spoon), then that object is the target for that action and there may be no tool.
- Prefer an object track to hold only one of tool and target; assign it to both only when the observed interaction genuinely supports both roles.

Multiple tracks per role:
- Each role is a list, not a single slot: evaluate every CURRENT track independently against each role definition and include every track that satisfies it.
- If multiple CURRENT tracks satisfy the definition of "tool", include all of them in "tool".
- If multiple CURRENT tracks satisfy the definition of "target", include all of them in "target".
- When multiple hands participate simultaneously, evaluate the object associated with each hand independently. If different objects are directly acted on, include all such objects in "target"; if one or more objects are used as instruments, include those tracks in "tool" instead.
- Do not reduce a multi-object interaction to a single tool or target for simplicity.
- A surface or container that only supports or contains another object is not a target unless it is itself directly manipulated or visibly changed in the segment.

Important rules:
- Roles must be inferred from the caption and the VIDEO, not from track order.
- A direct hand-object interaction may have no tool. In that case, "tool" must be [].
- Every CURRENT TRACK was selected because a hand-object interaction involving it was detected in this segment, so assign a role to a track whenever the VIDEO supports one.
- Leave a track unroled when the VIDEO does not support any of the three roles.
- Use only track IDs listed in CURRENT TRACKS.
- Never invent a track ID.
- Role values must always be JSON arrays, and any of them may hold more than one track ID.
- An empty "target" means that the VIDEO shows no CURRENT object that is directly acted on or visibly affected. Do not output an empty "target" merely because several candidate objects are involved; include every track that satisfies the target definition.

## Output format

Return exactly the following two sections, in this order (Caption first, then Roles), and nothing else.

Use the section headings exactly as written.
Each section must be enclosed in triple backticks.

### Caption
```text
<one concise natural-language caption with track IDs in parentheses>
```

### Roles
```json
{
  "hand": ["<hand_track_id>", "<hand_track_id>"],
  "tool": ["<object_track_id>"],
  "target": ["<object_track_id>", "<object_track_id>"]
}
```

If a role is absent, output an empty list.

Do not output explanations, confidence scores, notes, Markdown bullets, or any text outside these two sections.

"""


def _caption_first_examples(prompt):
    """The '# Examples' part of a roles-first prompt with every example's two
    output sections swapped into the caption-first order."""
    ex = prompt[prompt.index('# Examples'):]
    n = ex.count('### Roles\n```json')
    ex = re.sub(r'(### Roles\n```json\n.*?```)(\s*\n\s*)(### Caption\n```text\n.*?```)',
                r'\3\2\1', ex, flags=re.S)
    order = ''.join(m.group(1)[0] for m in re.finditer(r'### (Caption|Roles)\n```', ex))
    assert n and order == 'CR' * n, order
    return ex


SYSTEM_PROMPT_CAPTION_FIRST = SYSTEM_PROMPT_CAPTION_FIRST_BODY + _caption_first_examples(SYSTEM_PROMPT)
SYSTEM_PROMPT_CAPTION_FIRST_ALL_TRACKS = SYSTEM_PROMPT_CAPTION_FIRST.replace(
    "- Every CURRENT TRACK was selected because a hand-object interaction involving it was detected in this segment, so assign a role to a track whenever the VIDEO supports one.",
    "- CURRENT TRACKS are all tracked hands and objects visible in this segment. Assign each track "
    "to every role whose definition it satisfies in the VIDEO.")
assert SYSTEM_PROMPT_CAPTION_FIRST_ALL_TRACKS != SYSTEM_PROMPT_CAPTION_FIRST

NO_TRACK_SYSTEM_PROMPT = """You are an expert annotator for egocentric human-object interaction videos.

Analyze the provided short egocentric video segment and write one concise caption describing the main observable hand-object interaction.

This segment has no tracked entities: you see only the VIDEO, and the caption must contain no track IDs.

### What to describe

First, describe the observable movement of the participating hand(s) and the specific manipulation applied to the relevant object(s). Describe how the hand approaches, contacts, grasps, holds, releases, pushes, pulls, lifts, lowers, rotates, presses, or otherwise manipulates the object when that motion is visually supported.

When a tool is involved, describe how the hand moves or controls the tool with respect to the object(s) it acts on.

Then, only if clearly visible in the VIDEO, describe any concurrent or subsequent change in the involved object's location, pose, spatial relationship, or physical state.

Possible observable changes include:
- Location or pose: the object moves to a different location, is lifted or lowered, translated, rotated, tilted, or otherwise changes pose.
- Spatial relationship: the object moves onto, into, out of, off, toward, or away from another object or surface; becomes attached or detached; or changes its visible spatial relationship to another entity.
- Physical state: the object visibly changes from closed to open, intact to separated, folded to unfolded, full to empty, or undergoes another directly visible state transition.

For a before-to-after description, BOTH the earlier and later states or relationships must be observable within this segment.

### Evidence rules

- Describe only events and changes that are directly observable in this segment.
- Do not infer an object change from the action verb alone.
- Do not infer a final state merely because it would normally result from the observed hand motion.
- Do not infer that an object was released, opened, closed, inserted, removed, attached, detached, cut, separated, filled, emptied, or otherwise changed unless the corresponding visual evidence is present.
- If the hand manipulation is visible but no object-level change is clearly observable, describe only the hand-object manipulation.
- If an object change is visible, state only the change that can actually be verified from the VIDEO.
- Describe multiple tightly connected interactions in temporal order when necessary, but keep the caption concise.
- Do not infer intentions, goals, hidden causes, unseen consequences, or future outcomes.
- Do not treat temporal succession alone as evidence that one event caused another.
- Do not describe irrelevant background objects.
- Refer to the same physical entity with the same wording at every mention, and never replace it with a pronoun such as "it".
- Do not output or invent any track ID.

Camera motion:
- Camera motion, head motion, ego-motion, zooming, panning, or viewpoint change is not an interaction by itself.
- Never describe camera or viewpoint motion in the output.
- If meaningful hand/object activity occurs together with camera motion, ignore the camera motion and describe only the meaningful interaction.
- If the segment contains only camera or viewpoint motion, or no observable hand-object interaction, output exactly:
  "No hand-object interaction is observable in this segment."

Return exactly:

### Caption
```text
<one concise natural-language caption>
```

Do not output explanations, notes, confidence scores, or any other text.
"""

NO_TRACK_USER_PROMPT = 'Describe the observable interaction in this video segment.\n'


NAMING_SYSTEM_PROMPT = """You are an expert annotator for egocentric human-object interaction videos.

You are given several cropped views of ONE tracked object taken from a single short video segment.

How the views were produced:
- Each view comes from a frame of that segment in which the tracked object was largest, and therefore clearest.
- Each view is cropped to the object's bounding box plus a small margin, so the object is centred and some surrounding context remains visible.
- A thin green outline is traced along the object's segmentation boundary to show exactly which object in the crop is the target. The outline is an annotation drawn on top of the image: it is not part of the object, the object's own pixels are untouched, and green must never be reported as the object's colour because of it.

Your task is to assign ONE concise semantic name to this tracked object.

Rules:
- Name only the outlined object, not the surrounding context.
- All views show the same physical object.
- Assign the most specific visually supported name.
- Make the name descriptive enough that the object can be recognised from the name alone. Add a clearly visible, stable attribute -- colour, material, or a distinctive part -- when it helps distinguish this object from similar ones, e.g. "white ceramic cup", "black-handled knife", "wooden cutting board".
- Keep it short: a noun phrase of 1-4 words. Do not write a sentence or a description of what is happening.
- Do not hallucinate material, colour, brand or object subtype that is not visually supported. Prefer a generic but correct name over an uncertain specific category: "metal container" is better than a guessed kind of pot.
- Do not include location, relationships, actions, temporary states, or viewpoint-dependent descriptions.
- Names do not need to be unique across the video; identity is carried by the track ID.

Return exactly the following section and nothing else, fenced in triple backticks.

### Object Name
```text
<the object name>
```
"""

# 'context' naming mode: same rules, plus full frames that show where the
# object is. The wording is the one the naming experiment measured.
NAMING_CONTEXT_SYSTEM_PROMPT = NAMING_SYSTEM_PROMPT.replace(
    "Your task is to assign ONE concise semantic name to this tracked object.",
    "After the cropped views you also get CONTEXT views: full video frames in which the same object is "
    "marked by a green box. Use them only to understand what the object is from its surroundings and how "
    "it is being used (e.g. on a stove, in a sink, held under a faucet, attached to an appliance); the "
    "name must still describe the object inside the box/outline, never its surroundings.\n\n"
    "Your task is to assign ONE concise semantic name to this tracked object.").replace(
    "- Name only the outlined object, not the surrounding context.",
    "- Name only the outlined/boxed object, not the surrounding context.\n"
    "- If the crops are small or blurry, rely on the context views for shape, size and use; prefer a "
    "correct generic name over a specific guess.")


def build_naming_views(reader, per_frame, seg_frames, track_id):
    """Top-K largest views of one track, cropped, with a thin mask outline."""
    cand = [(f, (r['bbox'][2] - r['bbox'][0]) * (r['bbox'][3] - r['bbox'][1]))
            for f in seg_frames
            for r in [per_frame.get(f, {}).get(track_id)] if r]
    if not cand:
        return [], []
    cand.sort(key=lambda t: -t[1])
    views, meta = [], []
    for f in sorted(f for f, _ in cand[:NAME_TOP_K]):
        frame = reader.bgr(f)
        if frame is None:
            continue
        rec = per_frame[f][track_id]
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = rec['bbox']
        px, py = (x2 - x1) * NAME_CROP_PAD, (y2 - y1) * NAME_CROP_PAD
        cx1 = int(max(0, np.floor(x1 - px))); cy1 = int(max(0, np.floor(y1 - py)))
        cx2 = int(min(W, np.ceil(x2 + px)));  cy2 = int(min(H, np.ceil(y2 + py)))
        if cx2 - cx1 < 4 or cy2 - cy1 < 4:
            continue
        crop = frame[cy1:cy2, cx1:cx2].copy()
        sc = OUT_LONG_NAME / max(crop.shape[:2])
        if sc > 1.0:
            crop = cv2.resize(crop, (int(round(crop.shape[1] * sc)),
                                     int(round(crop.shape[0] * sc))),
                              interpolation=cv2.INTER_LANCZOS4)
        rle = rec.get('mask')
        if rle:
            m = rle_decode(rle)[cy1:cy2, cx1:cx2].astype(np.uint8)
            if sc > 1.0:
                m = cv2.resize(m, (crop.shape[1], crop.shape[0]),
                               interpolation=cv2.INTER_NEAREST)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(crop, cnts, -1, NAME_CONTOUR_COLOR, NAME_CONTOUR_PX)
        views.append(crop)
        meta.append({'frame_idx': int(f), 'bbox': [round(v, 1) for v in rec['bbox']]})
    return views, meta


# --------------------------------------------------------------------------- #
# naming input, 'context' mode (default)
#
# Measured on the 45-video EgoTaskQA sample (284 object tracks, blind visual
# judging): crops alone named 49% of the tracks correctly and 36% wrongly;
# adding two full frames with the object's box raised that to 66% / 24%.
# Most of the gain is objects that look alike in a crop and differ by use or
# surroundings (kettle vs ladle, blender vs grinder, coffee packet vs spoon).
# Choosing the crops from the track's history instead of the naming segment
# alone made no measurable difference on its own (98% of tracks are named in
# the segment they are born in), but it is free and is kept. Thinking mode and
# a zoomed context view were tried and did not help.
#
# Everything here only looks at frames < the naming segment's end: the name is
# decided once, at the first segment that selects the track, from what is
# known at that point, and never changed afterwards.
# --------------------------------------------------------------------------- #
NAME_CONTEXT_FRAMES = 2
NAME_HISTORY_PRESCORE = 60       # records scored for sharpness (pixels decoded)
NAME_MIN_GAP = 5                 # frames between two chosen views

try:
    from pycocotools import mask as _coco_mask

    def _mask_u8(rle):
        return _coco_mask.decode({'size': rle['size'],
                                  'counts': rle['counts'].encode('ascii')}).astype(np.uint8)
except ImportError:                                             # pragma: no cover
    def _mask_u8(rle):
        return rle_decode(rle).astype(np.uint8)


def _naming_crop(frame, rec):
    """Box + NAME_CROP_PAD margin, upscaled to OUT_LONG_NAME, green mask outline
    (identical to the crops build_naming_views produces)."""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = rec['bbox']
    px, py = (x2 - x1) * NAME_CROP_PAD, (y2 - y1) * NAME_CROP_PAD
    cx1 = int(max(0, np.floor(x1 - px))); cy1 = int(max(0, np.floor(y1 - py)))
    cx2 = int(min(W, np.ceil(x2 + px)));  cy2 = int(min(H, np.ceil(y2 + py)))
    if cx2 - cx1 < 4 or cy2 - cy1 < 4:
        return None
    crop = frame[cy1:cy2, cx1:cx2].copy()
    sc = OUT_LONG_NAME / max(crop.shape[:2])
    if sc > 1.0:
        crop = cv2.resize(crop, (int(round(crop.shape[1] * sc)),
                                 int(round(crop.shape[0] * sc))),
                          interpolation=cv2.INTER_LANCZOS4)
    if rec.get('mask'):
        m = _mask_u8(rec['mask'])[cy1:cy2, cx1:cx2]
        if sc > 1.0:
            m = cv2.resize(m, (crop.shape[1], crop.shape[0]),
                           interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(crop, cnts, -1, NAME_CONTOUR_COLOR, NAME_CONTOUR_PX)
    return crop


def _context_frame(frame, rec):
    """Full frame with the object's box drawn, long side <= 640."""
    out = frame.copy()
    x1, y1, x2, y2 = [int(round(q)) for q in rec['bbox']]
    cv2.rectangle(out, (x1, y1), (x2, y2), NAME_CONTOUR_COLOR, 3)
    sc = 640. / max(out.shape[:2])
    if sc < 1:
        out = cv2.resize(out, (int(out.shape[1] * sc), int(out.shape[0] * sc)))
    return out


def _hand_union(per_frame, f):
    """Union of the hand masks of frame f (uint8), None without a hand mask."""
    hands = [h for t, h in per_frame[f].items() if t.startswith('H_') and h.get('mask')]
    if not hands:
        return None
    hm = _mask_u8(hands[0]['mask'])
    for h in hands[1:]:
        hm |= _mask_u8(h['mask'])
    return hm


def naming_memo(cache_mb):
    """--batch_decode: what select_history_views can reuse across the naming requests of
    one video. Nothing in it depends on the track or on end_frame, so a value is the
    same whichever request computed it first."""
    return {'track_recs': None,                   # track id -> [(frame, record)], frame order
            'hands': _ByteLRU(cache_mb << 20),    # frame -> _hand_union()
            'sharp': {}}                          # (frame, x1, y1, x2, y2) -> sharpness


def select_history_views(reader, per_frame, track_id, end_frame,
                         k=NAME_TOP_K, min_gap=NAME_MIN_GAP, memo=None):
    """
    Up to k (frame, record) pairs from the track's history before end_frame.

    score = size (saturating at a 150 px box side) x (1 - hand-mask coverage
    of the box)^2 x mask-area consistency with the track's median x
    (0.5 + 0.5 sharpness) x 0.7 if the box touches the frame edge. Views are
    kept at least min_gap frames apart (less for a short history).

    memo (naming_memo(), --batch_decode) only saves work: the history index, the
    hand-mask unions and the sharpness values are reused, and the candidate frames
    are decoded in one pass (reader.prefetch); the scores, their order and the
    chosen views are the same as without it.
    """
    if memo is None:
        recs = [(f, per_frame[f][track_id]) for f in sorted(per_frame)
                if f < end_frame and track_id in per_frame[f]]
    else:
        if memo['track_recs'] is None:
            idx = {}
            for f in sorted(per_frame):
                for t, r in per_frame[f].items():
                    idx.setdefault(t, []).append((f, r))
            memo['track_recs'] = idx
        recs = [(f, r) for f, r in memo['track_recs'].get(track_id, ()) if f < end_frame]
    if not recs:
        return []
    areas = [r.get('mask_area') or 0 for _, r in recs]
    med = float(np.median([a for a in areas if a > 0] or [1]))
    pre = []
    for f, r in recs:
        x1, y1, x2, y2 = r['bbox']
        size = min(1., np.sqrt(max(1., (x2 - x1) * (y2 - y1))) / 150.)
        cons = np.exp(-abs(np.log(max(1, r.get('mask_area') or 1) / med)))
        occ = 0.
        if memo is None:
            hands = [h for t, h in per_frame[f].items() if t.startswith('H_') and h.get('mask')]
            if hands:
                hm = _mask_u8(hands[0]['mask'])
                for h in hands[1:]:
                    hm |= _mask_u8(h['mask'])
                sub = hm[max(0, int(np.floor(y1))):int(np.ceil(y2)),
                         max(0, int(np.floor(x1))):int(np.ceil(x2))]
                occ = float(sub.mean()) if sub.size else 0.
        else:
            if f not in memo['hands']:
                memo['hands'].put(f, _hand_union(per_frame, f))
            hm = memo['hands'].get(f)
            if hm is not None:
                sub = hm[max(0, int(np.floor(y1))):int(np.ceil(y2)),
                         max(0, int(np.floor(x1))):int(np.ceil(x2))]
                occ = float(sub.mean()) if sub.size else 0.
        pre.append((f, r, size * (1 - occ) ** 2 * cons))
    pre.sort(key=lambda x: -x[2])
    cand = pre
    if len(pre) > NAME_HISTORY_PRESCORE:
        rest = pre[NAME_HISTORY_PRESCORE:]
        cand = pre[:NAME_HISTORY_PRESCORE] + rest[::max(1, len(rest) // 20)]
    min_gap = max(1, min(min_gap, len(recs) // (2 * k)))
    if memo is not None:
        reader.prefetch([f for f, _, _ in cand])
    scored = []
    for f, r, s in cand:
        img = reader.bgr(f)
        if img is None:
            continue
        H, W = img.shape[:2]
        x1, y1, x2, y2 = [int(round(q)) for q in r['bbox']]
        crop = img[max(0, y1):y2, max(0, x1):x2]
        if crop.size == 0:
            continue
        if memo is None:
            sharp = min(1., cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() / 100.)
        else:
            key = (f, x1, y1, x2, y2)
            if key not in memo['sharp']:
                memo['sharp'][key] = min(1., cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY),
                                                           cv2.CV_64F).var() / 100.)
            sharp = memo['sharp'][key]
        edge = 0.7 if (x1 <= 2 or y1 <= 2 or x2 >= W - 2 or y2 >= H - 2) else 1.
        scored.append((s * (0.5 + 0.5 * sharp) * edge, f, r))
    scored.sort(key=lambda x: -x[0])
    out = []
    for _, f, r in scored:
        if all(abs(f - g) >= min_gap for g, _ in out):
            out.append((f, r))
        if len(out) == k:
            break
    return sorted(out, key=lambda x: x[0])


def build_naming_views_context(reader, per_frame, track_id, end_frame, memo=None):
    """'context' naming input: history crops + NAME_CONTEXT_FRAMES full frames
    (the largest- and the smallest-box frame among the chosen views)."""
    hv = select_history_views(reader, per_frame, track_id, end_frame, memo=memo)
    views, meta = [], []
    for f, r in hv:
        c = _naming_crop(reader.bgr(f), r)
        if c is not None:
            views.append(c)
            meta.append({'frame_idx': int(f), 'bbox': [round(v, 1) for v in r['bbox']]})
    ctx, cmeta = [], []
    if hv:
        by_area = sorted(hv, key=lambda x: -(x[1]['bbox'][2] - x[1]['bbox'][0])
                         * (x[1]['bbox'][3] - x[1]['bbox'][1]))
        picks = [by_area[0]] + ([by_area[-1]] if len(by_area) > 1 else [])
        for f, r in picks[:NAME_CONTEXT_FRAMES]:
            ctx.append(_context_frame(reader.bgr(f), r))
            cmeta.append({'frame_idx': int(f), 'bbox': [round(v, 1) for v in r['bbox']]})
    return views, meta, ctx, cmeta



# --------------------------------------------------------------------------- #
# frames / video payload
# --------------------------------------------------------------------------- #
class _ByteLRU:
    """dict with a memory cap: least recently used entries dropped past cap bytes.
    Values are numpy arrays that own their memory (nbytes is what they hold), or
    None (free). Only a cache -- what it holds never changes a result."""

    def __init__(self, cap):
        self.cap, self.used, self.d = cap, 0, OrderedDict()

    def __contains__(self, key):
        return key in self.d

    def get(self, key):
        self.d.move_to_end(key)
        return self.d[key]

    def pop(self, key):
        v = self.d.pop(key)
        self.used -= 0 if v is None else v.nbytes
        return v

    def put(self, key, value):
        if key in self.d:
            self.pop(key)
        self.d[key] = value
        self.used += 0 if value is None else value.nbytes
        while self.used > self.cap and len(self.d) > 1:
            _, ev = self.d.popitem(last=False)
            self.used -= 0 if ev is None else ev.nbytes


class FrameReader:
    """Random-access frame decoding, shared by the DINO crops and the payload.

    batch=True (--batch_decode) gives the same answers with fewer decodes:
      - bgr() keeps the default cache exactly (same dict, same entries, same
        clear past 512 frames): a frame it answered once, image or None, is
        answered the same way until that clear. Only a frame bgr() has not
        answered yet can come from a buffer instead of a seek:
      - prefetch(): frames decoded in one sorted decord pass instead of one seek
        per frame (each seek decodes from the previous keyframe, ~0.1 s;
        measured pixel-identical to single-frame decoding), held in a BGR buffer
        until bgr() takes them;
      - rgb() keeps each decoded batch (whole arrays, counted at their full
        size) so a caption frame is not decoded again for naming, and reads
        frames bgr() or prefetch() already hold instead of decoding them again.
    The buffers are capped at cache_mb each. Without batch, decoding and the
    bgr() cache are exactly as before.
    """

    def __init__(self, video_path, backend='auto', batch=False, cache_mb=1024):
        self.video_path = video_path
        self._vr = None
        self._cap = None
        if backend in ('auto', 'decord'):
            try:
                from decord import VideoReader, cpu
                self._vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
            except Exception as e:
                if backend == 'decord':
                    raise
                print('WARNING: decord failed (%s), using OpenCV' % e, flush=True)
        if self._vr is None:
            import cv2
            self._cv2 = cv2
            self._cap = cv2.VideoCapture(video_path)
            if not self._cap.isOpened():
                raise RuntimeError('%s not loaded' % video_path)
        self._bgr_cache = {}
        self._batch = batch
        if batch:
            self._pre = _ByteLRU(cache_mb << 20)      # frame -> BGR, prefetched, not yet taken by bgr()
            self._rgb_batches = _ByteLRU(cache_mb << 20)  # batch id -> RGB array decoded by rgb()
            self._rgb_where = {}                      # frame -> (batch id, position)
            self._next_batch = 0

    def _rgb_cached(self, i):
        """--batch_decode: RGB pixels of frame i if a buffer holds them, else None."""
        a = self._bgr_cache.get(i)
        if a is None and i in self._pre:
            a = self._pre.get(i)
        if a is not None:
            return np.ascontiguousarray(a[:, :, ::-1])
        w = self._rgb_where.get(i)
        if w is not None:
            if w[0] in self._rgb_batches:
                return self._rgb_batches.get(w[0])[w[1]]
            del self._rgb_where[i]
        return None

    def rgb(self, indices):
        if not self._batch:
            return self._decode_rgb(indices)
        # buffered frames come from the buffers; the rest are decoded by the same
        # call as without --batch_decode (and fail the same way) and returned as
        # decoded, their batch kept whole for later reuse
        idx = [int(i) for i in indices]
        out = {}
        for i in idx:
            a = self._rgb_cached(i)
            if a is not None:
                out[i] = Image.fromarray(a)
        miss = [i for i in idx if i not in out]
        if miss:
            if self._vr is not None:
                arr = self._vr.get_batch(miss).asnumpy()
                bid, self._next_batch = self._next_batch, self._next_batch + 1
                self._rgb_batches.put(bid, arr)
                for pos, (i, a) in enumerate(zip(miss, arr)):
                    out[i] = Image.fromarray(a)
                    self._rgb_where[i] = (bid, pos)
            else:
                for i, im in zip(miss, self._decode_rgb(miss)):
                    out[i] = im
        return [out[i] for i in idx]

    def prefetch(self, indices):
        """--batch_decode: the frames of `indices` no buffer holds yet, in one
        sorted decord pass. A failure leaves them to bgr(), one by one, as before."""
        if not self._batch or self._vr is None:
            return
        miss = sorted({int(i) for i in indices if int(i) not in self._bgr_cache
                       and int(i) not in self._pre and self._rgb_cached(int(i)) is None})
        if not miss:
            return
        try:
            arr = self._vr.get_batch(miss).asnumpy()
        except Exception:
            return
        for i, a in zip(miss, arr):
            self._pre.put(i, a[:, :, ::-1].copy())

    def _decode_rgb(self, indices):
        if self._vr is not None:
            arr = self._vr.get_batch([int(i) for i in indices]).asnumpy()
            return [Image.fromarray(a) for a in arr]
        out = []
        for i in indices:
            self._cap.set(self._cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, fr = self._cap.read()
            if not ok:
                raise RuntimeError('failed to decode frame %s' % i)
            out.append(Image.fromarray(self._cv2.cvtColor(fr, self._cv2.COLOR_BGR2RGB)))
        return out

    def bgr(self, index):
        """One BGR frame, cached (DINO revisits the same frames)."""
        if index in self._bgr_cache:
            return self._bgr_cache[index]
        img = None
        if self._batch:
            # a frame this cache has not answered yet: from a buffer if one
            # holds it, the same pixels a seek would decode
            if index in self._pre:
                img = self._pre.pop(index)
            else:
                a = self._rgb_cached(index)
                if a is not None:
                    img = a[:, :, ::-1].copy()
        if img is None:
            try:
                img = np.asarray(self.rgb([index])[0] if not self._batch
                                 else self._decode_rgb([index])[0])[:, :, ::-1].copy()
            except Exception:
                img = None
        if len(self._bgr_cache) > 512:
            self._bgr_cache.clear()
        self._bgr_cache[index] = img
        return img


def sample_segment_frames(start_frame, end_frame, fps, target_fps, max_frames):
    available = int(end_frame - start_frame)
    duration = (int(end_frame) - int(start_frame)) / fps
    target_n = max(MIN_SEGMENT_FRAMES, math.ceil(duration * target_fps))
    n = min(available, max_frames, target_n)
    idx = np.linspace(start_frame, end_frame - 1, n)
    return np.unique(np.round(idx).astype(int))


def _encode_jpeg_base64(image, quality):
    buf = io.BytesIO()
    image.convert('RGB').save(buf, format='JPEG', quality=quality)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def build_video_payload(images, frame_indices, start_frame, end_frame, fps,
                        jpeg_quality=90):
    """Pre-extracted frame sequence + segment-relative temporal metadata."""
    url = 'data:video/jpeg;base64,' + ','.join(
        _encode_jpeg_base64(im, jpeg_quality) for im in images)
    media_io_kwargs = {'video': {
        'fps': float(fps),
        'frames_indices': [int(i - start_frame) for i in frame_indices],
        'total_num_frames': int(end_frame - start_frame),
        'duration': (int(end_frame) - int(start_frame)) / fps,
        'do_sample_frames': False,
        'num_frames': -1}}
    return {'type': 'video_url', 'video_url': {'url': url}}, media_io_kwargs


# --------------------------------------------------------------------------- #
# step 4/6 -- generation, parsing, validation
# --------------------------------------------------------------------------- #
def _fenced(text, heading):
    """Body of the fenced block under `### <heading>`."""
    m = re.search(r'#+\s*%s\s*\n+```[a-zA-Z]*\s*\n(.*?)```' % re.escape(heading),
                  text, re.S | re.I)
    return m.group(1).strip() if m else None


def parse_qwen_output(text):
    names = _fenced(text, 'Object Names')
    roles = _fenced(text, 'Roles')
    caption = _fenced(text, 'Caption')
    out = {'object_names': None, 'roles': None, 'caption': caption}
    for key, blob in (('object_names', names), ('roles', roles)):
        if blob is None:
            continue
        try:
            out[key] = json.loads(blob)
        except json.JSONDecodeError:
            out[key] = None
    return out


def parse_no_track_qwen_output(text):
    """Caption-only reply: just the fenced body under `### Caption`."""
    return {'caption': _fenced(text, 'Caption')}


def validate_no_track_qwen_output(parsed, current_tracks=None,
                                  known_objects=None):
    """
    Caption-only validation.

    Signature matches validate_qwen_output so the shared retry loop can
    call either. There is nothing to ground against here, so a track id in
    the caption can only be invented -- that is an error.
    """
    errs = []
    caption = (parsed.get('caption') or '').strip()
    if not caption:
        errs.append('Caption section missing or empty.')
    else:
        invented = sorted(set(re.findall(r'\b([HO]_\d+)\b', caption)))
        if invented:
            errs.append('Caption must not contain track ids; found: %s'
                        % invented)
    return errs


MAX_OBJECT_NAME_WORDS = 10


def parse_object_name(text):
    """SPLIT naming reply: the fenced body under `### Object Name`."""
    body = _fenced(text, 'Object Name')
    if body is None:
        m = re.search(r'```[a-zA-Z]*\s*\n(.*?)```', text or '', re.S)
        body = m.group(1).strip() if m else None
    if body:
        # The model sometimes puts the heading inside the fence as well
        # ("```text\n### Object Name\nwhite bowl\n```"); that line is not
        # part of the name.
        body = re.sub(r'^\s*#+\s*Object Name\s*\n', '', body, flags=re.I)
    return {'object_name': body.strip() if body else None}


def validate_object_name(parsed, current_tracks=None, known_objects=None):
    """Naming step: one short, non-empty noun phrase, no track ids."""
    errs = []
    name = (parsed.get('object_name') or '').strip()
    if not name:
        errs.append('Object Name section missing or empty.')
        return errs
    if re.search(r'\b[HO]_\d+\b', name):
        errs.append('Object Name must not contain a track id.')
    # 10, not 6: another person in view gets named by their clothes
    # ("person in black shirt and white shorts" is 7 words), and with 6 every
    # retry of such a track failed and its segments went uncaptioned.
    if len(name.split()) > MAX_OBJECT_NAME_WORDS:
        errs.append('Object Name must be a short noun phrase, not a sentence.')
    return errs


def validate_roles_caption(parsed, current_tracks, known_objects=None):
    """Step 2: everything validate_qwen_output checks except naming."""
    stub = dict(parsed)
    stub['object_names'] = {t['track_id']: 'x' for t in current_tracks
                            if t['track_id'].startswith('O_')}
    return [e for e in validate_qwen_output(stub, current_tracks, None)
            if not e.startswith('Object Names')]


def validate_qwen_output(parsed, current_tracks, known_objects=None):
    """-> list of error strings; empty means valid."""
    known_objects = known_objects or {}
    ids = [t['track_id'] for t in current_tracks]
    obj_ids = {i for i in ids if i.startswith('O_')}
    hand_ids = {i for i in ids if i.startswith('H_')}
    errs = []

    names = parsed.get('object_names')
    if not isinstance(names, dict):
        errs.append('Object Names is not a valid JSON object.')
    else:
        extra = set(names) - obj_ids
        missing = obj_ids - set(names)
        if extra:
            errs.append('Object Names contains ids that are not current object '
                        'tracks: %s' % sorted(extra))
        if missing:
            errs.append('Object Names is missing current object tracks: %s'
                        % sorted(missing))
        if set(names) & hand_ids:
            errs.append('Object Names must not contain hand tracks.')
        for tid, nm in names.items():
            if not isinstance(nm, str) or not nm.strip():
                errs.append('Object Names[%r] must be a non-empty string.' % tid)
            elif tid in known_objects and nm != known_objects[tid]:
                # The registry is the authority: a known object may not be
                # renamed, or the same physical thing gets two names.
                errs.append('Object Names[%r] is %r but %r is already known as '
                            '%r; reuse the existing name exactly.'
                            % (tid, nm, tid, known_objects[tid]))

    roles = parsed.get('roles')
    if not isinstance(roles, dict):
        errs.append('Roles is not a valid JSON object.')
    elif set(roles) != {'hand', 'tool', 'target'}:
        errs.append("Roles must have exactly the keys 'hand', 'tool', 'target'.")
    else:
        for k in ('hand', 'tool', 'target'):
            v = roles[k]
            if not isinstance(v, list):
                errs.append('Roles["%s"] must be a JSON array.' % k)
                continue
            for tid in v:
                if tid not in ids:
                    errs.append('Roles["%s"] contains %r, which is not in '
                                'CURRENT TRACKS.' % (k, tid))
                elif k == 'hand' and not tid.startswith('H_'):
                    errs.append('Roles["hand"] may only contain hand tracks.')
                elif k in ('tool', 'target') and not tid.startswith('O_'):
                    errs.append('Roles["%s"] may only contain object tracks.' % k)

    caption = (parsed.get('caption') or '').strip()
    if not caption:
        errs.append('Caption section missing or empty.')
    else:
        # Every parenthesised id in the caption must be a real current
        # track: a hallucinated id would silently break the link between
        # the sentence and the tracks it is supposed to ground.
        # Only a PARENTHESISED id counts as grounding; a bare id in prose
        # is not the required form.
        cited = set()
        for group in re.findall(r'\(([^)]*)\)', caption):
            if CITATION_GROUP_RE.match(group):
                cited |= set(re.findall(r'[HO]_\d+', group))
        seen_any = set(re.findall(r'\b([HO]_\d+)\b', caption))
        unknown = sorted(seen_any - set(ids))
        if unknown:
            errs.append('Caption cites track ids that are not in CURRENT '
                        'TRACKS: %s' % unknown)
        if isinstance(roles, dict):
            assigned = {t for k in ('hand', 'tool', 'target')
                        for t in (roles.get(k) or []) if isinstance(t, str)}
            missing = sorted(assigned - cited)
            if missing:
                errs.append('Caption must mention every track assigned a role, '
                            'each followed by its id in parentheses; missing: %s'
                            % missing)
    return errs


def caption_and_match_roles(segment, reader, fps, user_text, current_tracks,
                            args, session, known_objects=None,
                            system_prompt=None, no_track=False,
                            frame_indices=None):
    """One segment -> parsed + validated output, with limited retries."""
    start_frame, end_frame = segment
    if frame_indices is None:
        frame_indices = sample_segment_frames(start_frame, end_frame, fps,
                                              args.target_fps, args.max_frames)
    images = reader.rgb(frame_indices)
    video_part, media_io_kwargs = build_video_payload(
        images, frame_indices, start_frame, end_frame, fps, args.jpeg_quality)

    if no_track:
        parse, check = parse_no_track_qwen_output, validate_no_track_qwen_output
    else:
        parse, check = parse_qwen_output, validate_roles_caption
    url = 'http://localhost:%d/v1/chat/completions' % args.port
    messages = [{'role': 'system', 'content': system_prompt or SYSTEM_PROMPT},
                {'role': 'user', 'content': [video_part,
                                             {'type': 'text', 'text': user_text}]}]
    attempts = []
    for attempt in range(MAX_QWEN_RETRIES + 1):
        payload = {'model': args.model, 'messages': messages,
                   'temperature': args.temperature, 'top_p': args.top_p,
                   'top_k': args.top_k, 'min_p': args.min_p,
                   'presence_penalty': args.presence_penalty,
                   'repetition_penalty': args.repetition_penalty,
                   'seed': args.seed, 'max_completion_tokens': args.max_tokens,
                   'chat_template_kwargs': {'enable_thinking': False},
                   'media_io_kwargs': media_io_kwargs}
        raw = None
        try:
            resp = session.post(url, json=payload, timeout=args.timeout)
            if resp.status_code >= 400:
                raise RuntimeError('HTTP %s: %s' % (resp.status_code, resp.text[:400]))
            raw = resp.json()['choices'][0]['message']['content']
            parsed = parse(raw)
            errs = check(parsed, current_tracks, known_objects)
        except Exception as e:                                   # noqa: BLE001
            parsed, errs = {'caption': None, 'object_names': None,
                            'roles': None}, ['request failed: %s' % e]
        if no_track:
            # the schema is filled in by code, never by the model
            parsed = {'object_names': {},
                      'roles': {'hand': [], 'tool': [], 'target': []},
                      'caption': parsed.get('caption')}
        attempts.append({'attempt': attempt, 'raw': raw, 'errors': errs})
        if not errs:
            return parsed, attempts
        if attempt < MAX_QWEN_RETRIES:
            # formatting-only feedback: same video, same tracks, retry.
            again = ('Return the Caption section again, in the exact required '
                     'format, for the same video.' if no_track else
                     'Return the two sections again, in the exact required '
                     'format, for the same video and the same CURRENT TRACKS.')
            messages = messages[:2] + [
                {'role': 'assistant', 'content': raw or ''},
                {'role': 'user', 'content':
                    'Your previous answer had format errors:\n- '
                    + '\n- '.join(errs) + '\n' + again}]
            time.sleep(1.0)
    return parsed, attempts


def _jpeg_b64(img, quality=92):
    ok, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError('jpeg encode failed')
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode()


def name_one_track(track_id, views, args, session, context_views=None, seed=None):
    """
    SPLIT step 1: one request, one track, its own crops (+ context frames in
    'context' naming mode).

    Only reached for a track that is NOT yet in the known-object registry --
    a known one is answered from the registry without a request -- so the
    cumulative object list is deliberately not sent: it cannot help name an
    object the registry has never seen, and it biases the answer towards
    the categories already in it.
    """
    context_views = context_views or []
    lines = ['[TRACK]', track_id, '',
             'Name the outlined object shown in these %d views.' % len(views)]
    if context_views:
        lines[-1] = ('Name the outlined object shown in these %d cropped views. The last %d '
                     'images are context views (full frames, object in the green box).'
                     % (len(views), len(context_views)))
    content = [{'type': 'image_url', 'image_url': {'url': _jpeg_b64(v)}}
               for v in list(views) + list(context_views)]
    content.append({'type': 'text', 'text': '\n'.join(lines)})
    messages = [{'role': 'system', 'content': (NAMING_CONTEXT_SYSTEM_PROMPT if context_views
                                               else NAMING_SYSTEM_PROMPT)},
                {'role': 'user', 'content': content}]
    seed = args.seed if seed is None else seed
    url = 'http://localhost:%d/v1/chat/completions' % args.port
    attempts = []
    for attempt in range(MAX_QWEN_RETRIES + 1):
        raw = None
        try:
            resp = session.post(url, json={
                'model': args.model, 'messages': messages,
                'temperature': args.temperature, 'top_p': args.top_p,
                'top_k': args.top_k, 'min_p': args.min_p,
                'presence_penalty': args.presence_penalty,
                'repetition_penalty': args.repetition_penalty,
                'seed': seed, 'max_completion_tokens': 256,
                'chat_template_kwargs': {'enable_thinking': False}},
                timeout=args.timeout)
            if resp.status_code >= 400:
                raise RuntimeError('HTTP %s: %s' % (resp.status_code, resp.text[:300]))
            raw = resp.json()['choices'][0]['message']['content']
            parsed = parse_object_name(raw)
            errs = validate_object_name(parsed)
        except Exception as e:                                   # noqa: BLE001
            parsed, errs = {'object_name': None}, ['request failed: %s' % e]
        attempts.append({'attempt': attempt, 'raw': raw, 'errors': errs})
        if not errs:
            return parsed['object_name'], attempts
        if attempt < MAX_QWEN_RETRIES:
            messages = messages[:2] + [
                {'role': 'assistant', 'content': raw or ''},
                {'role': 'user', 'content':
                    'Your previous answer had format errors:\n- ' + '\n- '.join(errs)
                    + '\nReturn the Object Name section again, in the exact '
                      'required format, for the same object.'}]
            time.sleep(1.0)
    return None, attempts


def update_known_objects(known, object_names, current_tracks):
    """Register names for tracks not yet in the registry; never rename."""
    ids = {t['track_id'] for t in current_tracks if t['track_id'].startswith('O_')}
    added = {}
    for tid, name in (object_names or {}).items():
        if tid in ids and tid not in known and isinstance(name, str) and name.strip():
            known[tid] = name.strip()
            added[tid] = known[tid]
    return added


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def save_results(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)


def sampling_suffix(target_fps, max_frames):
    """
    '_fps8_mf64' / '_fps15_mf80' / '_fps7p5_mf64'.

    --target_fps and --max_frames both change the frames the model actually
    sees, so they both change the result and therefore both have to appear
    in the filename: without this a denser run silently overwrites a
    sparser one, and two runs that differ only in the cap collide.
    """
    return '_fps%s_mf%d' % (('%g' % float(target_fps)).replace('.', 'p'),
                            int(max_frames))


# --------------------------------------------------------------------------- #
# two-stage run with a manual name check in between
#   --stage naming   selection + naming only -> <stem>_object_names.json/.csv
#   (manual verification fills action / final_name in the csv)
#   --stage caption --verified_names <csv|json|dir>  roles + caption with the
#                    verified names fixed; EXCLUDE rows are dropped
# --------------------------------------------------------------------------- #
NAME_REGISTRY_FIELDS = ['video', 'track', 'named_at', 'num_segments', 'segments',
                        'auto_name', 'alt_names', 'samples_agree', 'max_view_area',
                        'priority', 'action', 'final_name', 'case', 'note']
NAME_ACTIONS = ('KEEP', 'RENAME', 'EXCLUDE', 'UNSURE')
SMALL_VIEW_AREA = 4000           # px^2; below this, names were wrong 45% of the time


_NAME_MODIFIERS = set((
    'black white red green blue yellow orange pink purple brown grey gray silver gold golden beige '
    'dark light pale bright clear transparent translucent metal metallic glass plastic wooden wood '
    'ceramic stainless steel iron aluminum aluminium paper cardboard fabric cloth rubber silicone '
    'small large big tiny long short round square rectangular flat thin thick open closed empty full '
    'kitchen handheld portable electric cordless the a an of with and in on').split())


def _name_words(name):
    """content words of a name (colour / material / size words dropped)"""
    return {w for w in re.findall(r'[a-z]+', (name or '').lower()) if w not in _NAME_MODIFIERS}


def _names_agree(a, b):
    """same object category: the two names share a content word"""
    wa, wb = _name_words(a), _name_words(b)
    return bool(wa & wb) if wa and wb else (a or '').lower() == (b or '').lower()


def write_name_registry(path, stem, tr, seg_out, names, named_at, args):
    """<stem>_object_names.json (full record) + .csv (one row per named object
    track, the manual-verification sheet)."""
    import csv
    segs = defaultdict(list)
    for s in seg_out:
        for t in s.get('qwen_current_tracks') or []:
            segs[t['track_id']].append(s['segment_id'])
    tracks, rows = {}, []
    for tid in sorted(names):
        if args.verified_names and tid not in named_at:
            continue            # already verified earlier; the sheet holds only new tracks
        info = named_at.get(tid, {})
        alt = [a for a in info.get('alt_names') or [] if a]
        agree = all(_names_agree(a, names[tid]) for a in alt)
        area = max([(m['bbox'][2] - m['bbox'][0]) * (m['bbox'][3] - m['bbox'][1])
                    for m in info.get('view_frames') or []] or [0])
        prio = 'HIGH' if (not agree or area < SMALL_VIEW_AREA) else 'LOW'
        tracks[tid] = {'auto_name': names[tid], 'named_at': info.get('segment_id'),
                       'segments': segs[tid], 'alt_names': alt, 'samples_agree': agree,
                       'max_view_area': round(area), 'priority': prio,
                       'view_frames': info.get('view_frames'),
                       'context_frames': info.get('context_frames'),
                       'action': '', 'final_name': '', 'case': '', 'note': ''}
        rows.append({'video': stem, 'track': tid, 'named_at': info.get('segment_id'),
                     'num_segments': len(segs[tid]), 'segments': ' '.join(segs[tid]),
                     'auto_name': names[tid], 'alt_names': ' | '.join(alt),
                     'samples_agree': int(agree), 'max_view_area': round(area),
                     'priority': prio, 'action': '', 'final_name': '', 'case': '', 'note': ''})
    save_results(path, {'video': stem, 'video_path': tr['video_path'],
                        'tracking_json': tr['path'], 'naming_mode': args.naming_mode,
                        'naming_samples': args.naming_samples, 'tracks': tracks})
    with open(os.path.splitext(path)[0] + '.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=NAME_REGISTRY_FIELDS)
        w.writeheader()
        w.writerows(rows)
    print('wrote %s (+ .csv, %d object tracks)' % (path, len(rows)))


def load_verified_names(path, stem):
    """-> ({track: fixed name}, {excluded tracks}). path: a csv / json written by
    the naming stage (and edited), or a directory holding <stem>_object_names.csv.
    Empty action = KEEP (unchecked); UNSURE keeps the automatic name."""
    if not path:
        return {}, set()
    if os.path.isdir(path):
        path = os.path.join(path, '%s_object_names.csv' % stem)
    if not os.path.isfile(path):
        raise FileNotFoundError('no verified names for %s at %s' % (stem, path))
    if path.endswith('.json'):
        rows = [dict(v, track=k) for k, v in json.load(open(path))['tracks'].items()]
    else:
        import csv
        rows = list(csv.DictReader(open(path)))
    names, excluded = {}, set()
    for r in rows:
        tid = (r.get('track') or '').strip()
        act = (r.get('action') or '').strip().upper() or 'KEEP'
        if act not in NAME_ACTIONS:
            raise ValueError('%s %s: unknown action %r' % (path, tid, act))
        if act == 'EXCLUDE':
            excluded.add(tid)
            continue
        final = (r.get('final_name') or '').strip()
        if act == 'RENAME' and not final:
            raise ValueError('%s %s: RENAME without final_name' % (path, tid))
        name = final if act == 'RENAME' else (r.get('auto_name') or '').strip()
        if tid.startswith('O_') and name:
            names[tid] = name
    return names, excluded


def process_video(args):
    bd = load_boundaries(args.boundaries, args.head)
    stem = os.path.splitext(os.path.basename(bd['video']))[0]
    # Outputs are named after the source video, the same stem the boundary
    # file (<stem>_long.json) and the tracking json already use.
    os.makedirs(args.output_dir, exist_ok=True)
    # --track_mode changes the result, so it has to change the filename:
    # without this a second mode silently overwrites the first. The
    # default mode keeps the plain name so existing paths stay valid.
    suffix = ('' if args.track_mode == 'hoi_keyframes' else '_' + args.track_mode)
    # '_center' and '_split' are fixed now that neither is a choice: dropping
    # them would rename every result file and orphan the paths the benchmark
    # runner and the existing outputs already use.
    suffix += '_center'
    suffix += '_split'
    suffix += sampling_suffix(args.target_fps, args.max_frames)
    if args.stage == 'naming':
        # the naming stage writes the name registry for manual verification
        # (<stem>_object_names.json + .csv), never a caption file
        args.names_output = args.output or os.path.join(
            args.output_dir, '%s_object_names.json' % stem)
        args.output = os.path.join(args.output_dir,
                                   '%s_naming_stage%s.json' % (stem, suffix))
    if args.output is None:
        args.output = os.path.join(args.output_dir,
                                   '%s_segment_captions%s.json' % (stem, suffix))
    if args.debug_json is None and not args.no_debug_json:
        args.debug_json = os.path.join(
            args.output_dir,
            '%s_segment_captions%s_debug.json' % (stem, suffix))
    tr = load_tracking_result(args.tracks_dir, stem)
    hoi_by_frame, hoi_frames, hoi_meta = load_hoi_detections(tr['hoi_json'])
    fps = args.fps or tr['native_fps']
    all_segments = load_segments(bd['boundaries'], bd['num_frames'])
    alignment = validate_frame_alignment(bd, tr, hoi_meta, hoi_frames,
                                         all_segments, fps,
                                         fps_overridden=args.fps is not None)
    segments = all_segments[:args.limit] if args.limit else all_segments

    reader = FrameReader(tr['video_path'], args.decode_backend,
                         batch=args.batch_decode, cache_mb=args.frame_cache_mb)
    # --batch_decode: work select_history_views reuses across naming requests
    memo = naming_memo(args.frame_cache_mb) if args.batch_decode else None

    print('=' * 70)
    print('video          : %s' % tr['video_path'])
    print('output         : %s' % args.output)
    print('debug output   : %s' % (args.debug_json or 'off'))
    print('tracking json  : %s' % tr['path'])
    print('hoi json       : %s' % tr['hoi_json'])
    print('fps / frames   : %s / %s' % (fps, bd['num_frames']))
    print('segments       : %d (head %s)' % (len(segments), bd['head']))
    print('vllm endpoint  : http://localhost:%d/v1' % args.port)
    print('track mode     : %s' % args.track_mode)
    print('hungarian      : %s' % HUNGARIAN_BACKEND)
    print('=' * 70)

    # --verified_names: the manually checked names of the naming stage. They
    # pre-fill the registry (so every listed track keeps exactly that name and
    # no naming request is made for it) and EXCLUDE rows drop the track.
    verified, excluded = load_verified_names(args.verified_names, stem)
    known_objects = dict(verified)
    named_at = {}
    session = requests.Session()
    if is_openai(args.model):                     # --model gpt-...: the OpenAI API (video as images), not --port
        session = OpenAISession(session)
    seg_out, debug = [], []

    for si, (sf, ef) in enumerate(segments, 1):
        seg_id = 'segment_%04d' % si
        if args.only_segments and seg_id not in args.only_segments:
            continue
        seg_frames = list(range(sf, ef))
        seg_keyframes = [f for f in hoi_frames if sf <= f < ef]

        # -- step 1 ------------------------------------------------------
        selected, scores, frame_log = select_interaction_tracks(
            seg_keyframes, hoi_by_frame, tr['per_frame'], tr['entity'],
            args.hoi_hand_iou_thr, args.hoi_object_iou_thr,
            args.hoi_mask_coverage_thr)

        # -- step 2 ------------------------------------------------------
        # (identity resolution used to sit here. dedup_sam2_tracks.py now
        #  collapses duplicate trajectories video-wide before this script
        #  ever sees them, so a raw track id is already one object and
        #  nothing has to be canonicalised per segment.)
        # The frames the model will actually see, decided here so that
        # --track_mode video_frames samples the trajectory on exactly the
        # same list rather than on an independently recomputed one.
        sent_frames = [int(x) for x in sample_segment_frames(
            sf, ef, fps, args.target_fps, args.max_frames)]
        traj_frames = {'hoi_keyframes': seg_keyframes,
                       'native_frames': seg_frames,
                       'video_frames': sent_frames}[args.track_mode]
        given = selected
        if args.selection == 'all':
            # every track active in the segment goes to the captioner; the
            # role step decides which ones take part. The HOI selection above
            # is still computed and logged (raw_selected_tracks) for comparison.
            seg_tracks = sorted({t for f in seg_frames for t in tr['per_frame'].get(f, {})})
            given = {'hand': [{'track_id': t, 'paired_keyframes': 0} for t in seg_tracks
                              if tr['entity'].get(t) == 'hand'],
                     'firstobject': [{'track_id': t, 'paired_keyframes': 0} for t in seg_tracks
                                     if tr['entity'].get(t) != 'hand'],
                     'secondobject': []}
        current_tracks, provenance = build_qwen_current_tracks(
            given, tr['per_frame'], traj_frames, fps,
            tr['width'], tr['height'], sf, tr['clip_start_frame'])
        # a manually EXCLUDEd track (junk / not one object) is never given to
        # the captioner
        dropped = [t['track_id'] for t in current_tracks if t['track_id'] in excluded]
        current_tracks = [t for t in current_tracks if t['track_id'] not in excluded]
        provenance = {k: v for k, v in provenance.items() if k not in excluded}
        grounded = bool(current_tracks)

        # -- step 3a: name each object track from its own crops ----------
        split_names, naming_log = {}, []
        if grounded:
            for t in current_tracks:
                tid = t['track_id']
                if not tid.startswith('O_'):
                    continue
                if tid in known_objects:
                    # the registry is the authority; no request needed
                    split_names[tid] = known_objects[tid]
                    naming_log.append({'track_id': tid,
                                       'source': ('verified_names' if tid in verified
                                                  else 'known_objects'),
                                       'name': known_objects[tid]})
                    continue
                src_tid = provenance[tid]['source_raw_track_id']
                if args.naming_mode == 'context':
                    views, vmeta, ctx, cmeta = build_naming_views_context(
                        reader, tr['per_frame'], src_tid, ef, memo=memo)
                else:
                    views, vmeta = build_naming_views(
                        reader, tr['per_frame'], seg_frames, src_tid)
                    ctx, cmeta = [], []
                if not views:
                    naming_log.append({'track_id': tid, 'source': 'no_views',
                                       'name': None})
                    continue
                nm, natt = name_one_track(tid, views, args, session, ctx)
                # extra samples (other seeds) are only an uncertainty signal for
                # the manual check; the name is always the first sample's
                alt = [name_one_track(tid, views, args, session, ctx,
                                      seed=args.seed + i)[0]
                       for i in range(1, args.naming_samples)]
                if nm:
                    split_names[tid] = nm
                naming_log.append({'track_id': tid, 'source': 'naming_request',
                                   'name': nm, 'naming_mode': args.naming_mode,
                                   'num_views': len(views),
                                   'view_frames': vmeta,
                                   'context_frames': cmeta,
                                   'alt_names': alt,
                                   'attempts': len(natt),
                                   'valid': not natt[-1]['errors'],
                                   'raw': natt[-1]['raw']})
                if args.stage == 'naming' and nm:
                    # no caption step to validate against in this stage: the
                    # name is registered as soon as it exists
                    known_objects[tid] = nm
                    named_at[tid] = {'segment_id': seg_id, 'view_frames': vmeta,
                                     'context_frames': cmeta, 'alt_names': alt}

        # -- naming prerequisite -----------------------------------------
        # The roles/caption prompt states that OBJECT NAMES holds the name
        # of EVERY current object track. A partial list breaks that
        # contract, so a segment whose naming step did not cover all of
        # them is not sent at all. This is a naming failure, not a no-track
        # segment: the tracks exist, only their names are missing, and
        # captioning it from the video alone would silently hide that.
        current_obj_ids = {t['track_id'] for t in current_tracks
                           if t['track_id'].startswith('O_')}
        split_naming_complete = (not grounded
                                 or current_obj_ids <= set(split_names))
        roles_caption_skipped = grounded and not split_naming_complete
        skip_reason = 'incomplete_object_names' if roles_caption_skipped else None

        # -- step 4/5 ----------------------------------------------------
        # An empty track list does NOT mean "nothing happened" -- HOI-DETR
        # or the selection may simply have missed it -- so the segment is
        # still captioned, from the video alone, with a prompt that asks
        # for no track ids at all.
        if args.stage == 'naming':
            # naming stage: no roles/caption request at all
            user_text, sysp, attempts = None, None, []
            parsed = {'object_names': dict(split_names),
                      'roles': None, 'caption': None}
            roles_caption_valid = False
            skip_reason = 'stage_naming'
        elif roles_caption_skipped:
            user_text, sysp, attempts = None, None, []
            parsed = {'object_names': dict(split_names),
                      'roles': None, 'caption': None}
            roles_caption_valid = False
        else:
            # With no track to ground against, a prompt that asks for
            # track ids at all would only invite hallucinated ones.
            if grounded:
                user_text = build_qwen_prompt(current_tracks, split_names)
                sysp = {('roles_first', 'hoi'): SYSTEM_PROMPT,
                        ('roles_first', 'all'): SYSTEM_PROMPT_ALL_TRACKS,
                        ('caption_first', 'hoi'): SYSTEM_PROMPT_CAPTION_FIRST,
                        ('caption_first', 'all'): SYSTEM_PROMPT_CAPTION_FIRST_ALL_TRACKS,
                        }[(args.output_order, args.selection)]
            else:
                user_text = NO_TRACK_USER_PROMPT
                sysp = NO_TRACK_SYSTEM_PROMPT
            parsed, attempts = caption_and_match_roles(
                (sf, ef), reader, fps, user_text, current_tracks, args, session,
                known_objects=known_objects, system_prompt=sysp,
                no_track=not grounded, frame_indices=sent_frames)
            roles_caption_valid = not attempts[-1]['errors']
            if grounded:
                # the model does not emit Object Names; the naming step is
                # the authority for them
                parsed['object_names'] = dict(split_names)
        qwen_valid = split_naming_complete and roles_caption_valid
        # An invalid generation must not leak into the cumulative registry
        # that every later segment is conditioned on.
        added = (update_known_objects(known_objects, parsed.get('object_names'),
                                      current_tracks) if qwen_valid else {})

        seg_out.append({
            'segment_id': seg_id,
            'start_sec': round(sf / fps, 3), 'end_sec': round(ef / fps, 3),
            'start_frame': int(sf), 'end_frame': int(ef),
            'num_hoi_keyframes': len(seg_keyframes),
            'track_mode': args.track_mode,
            'num_trajectory_frames_considered': len(traj_frames),
            'num_frames_sent_to_model': len(sent_frames),
            'raw_selected_tracks': selected,
            'excluded_tracks': dropped,
            'grounded_tracks_available': grounded,
            'split_naming': naming_log,
            'qwen_current_tracks': current_tracks,
            'qwen_track_provenance': provenance,
            'caption_output': {'object_names': parsed.get('object_names'),
                               'roles': parsed.get('roles'),
                               'caption': parsed.get('caption')},
            'split_naming_complete': split_naming_complete,
            'roles_caption_valid': roles_caption_valid,
            'roles_caption_skipped': roles_caption_skipped,
            'roles_caption_skip_reason': skip_reason,
            'qwen_valid': qwen_valid,
            'qwen_attempts': len(attempts),
            'known_objects_after_segment': dict(known_objects),
        })
        debug.append({'segment_id': seg_id, 'start_frame': int(sf),
                      'end_frame': int(ef), 'hoi_keyframes': seg_keyframes,
                      'grounded_tracks_available': grounded,
                      'step1_frame_matching': frame_log,
                      'step1_candidate_scores': scores,
                      'step3_split_naming': naming_log,
                      'step3_track_mode': args.track_mode,
                      'step3_trajectory_frames': list(traj_frames),
                      'step3_frames_sent_to_model': sent_frames,
                      'step3_known_objects_text':
                          (user_text.split('[CURRENT TRACKS]')[0].strip()
                           if user_text else None),
                      'step3_user_text': user_text,
                      'step3_split_naming_complete': split_naming_complete,
                      'step4_roles_caption_skipped': roles_caption_skipped,
                      'step4_roles_caption_skip_reason': skip_reason,
                      'step4_attempts': attempts,
                      'step5_known_objects_added': added})

        print('[%s] %5.1f-%5.1fs  kf=%d  selected=%s  ->  qwen=%s  %s'
              % (seg_id, sf / fps, ef / fps, len(seg_keyframes),
                 {k: [x['track_id'] for x in (v or [])]
                  for k, v in selected.items()},
                 [t['track_id'] for t in current_tracks] if grounded else 'NO-TRACK',
                 'NAMED' if args.stage == 'naming' else
                 'OK' if qwen_valid else
                 'INVALID(naming)' if not split_naming_complete else
                 'INVALID(roles/caption)'))
        if parsed.get('caption'):
            print('          %s' % parsed['caption'])

    out = {
        'video_path': tr['video_path'],
        'tracking_json': tr['path'],
        'hoi_json': tr['hoi_json'],
        'boundaries_json': os.path.abspath(args.boundaries),
        'fps': fps,
        'alignment_check': alignment,
        'config': {
            'hoi_track_iou_thresholds': {'hand': args.hoi_hand_iou_thr,
                                         'object': args.hoi_object_iou_thr},
            'caption_pipeline': 'per-track naming request from mask-outlined '
                                'crops, then Roles + Caption with the names '
                                'supplied',
            'split_naming_input': {'top_k_frames_by_bbox_area': NAME_TOP_K,
                                   'crop_padding': NAME_CROP_PAD,
                                   'overlay': 'thin mask outline only, no fill',
                                   'contour_px': NAME_CONTOUR_PX},
            'track_position_format': 'box centre [x,y], normalized to [0,1000]',
            'track_mode': args.track_mode,
            'track_mode_meaning': {
                'hoi_keyframes': 'segment HOI-DETR keyframes (~3 FPS)',
                'native_frames': 'every native frame in the segment',
                'video_frames': 'exactly the frames sent to the model'}[args.track_mode],
            'hungarian_backend': HUNGARIAN_BACKEND,
            'hoi_mask_coverage_thr': args.hoi_mask_coverage_thr,
            'hoi_match_stages': 'stage 1 IoU-gated Hungarian (frozen), then '
                                'stage 2 Hungarian on per-track mask coverage '
                                'over the leftovers only',
            'slot_selection': 'hand-rooted HOI-DETR link graph: only hf/fs '
                              'endpoint detections enter the Hungarian '
                              'matching, a link is grounded when BOTH ends '
                              'resolve to a track, a segment with no '
                              'grounded hf yields no tracks at all, and a '
                              'grounded fs F->S is kept only when F is an '
                              'hf-grounded firstobject track. No '
                              'quality/coverage threshold; a slot may hold '
                              'several tracks',
            'multi_slot_tracks': 'a track selected for both object slots is '
                                 'sent once; qwen_track_provenance carries '
                                 'paired_keyframes_by_slot for every slot '
                                 'that grounded it',
            'bbox_normalization': '[0, %d] integer, per original frame size' % BBOX_SCALE,
            'model': args.model,
            'vllm_endpoint': 'http://localhost:%d/v1' % args.port,
            'stage': args.stage,
            'selection': args.selection,
            'naming_mode': args.naming_mode,
            'naming_samples': args.naming_samples,
            'verified_names': (os.path.abspath(args.verified_names)
                               if args.verified_names else None),
            'excluded_tracks': sorted(excluded),
        },
        'segments': seg_out,
        'final_known_objects': known_objects,
    }
    save_results(args.output, out)
    print('\nwrote %s' % args.output)
    if args.stage == 'naming':
        write_name_registry(args.names_output, stem, tr, seg_out, known_objects, named_at, args)
    if args.debug_json:
        save_results(args.debug_json, {'video_path': tr['video_path'],
                                       'segments': debug})
        print('wrote %s' % args.debug_json)
    return out


def check_args(args):
    if args.stage == 'caption' and not args.verified_names:
        raise SystemExit('--stage caption needs --verified_names')
    args.tracks_dir = args.tracks_dir or config_path('train_tracks_dir')
    args.output_dir = args.output_dir or config_path('train_gt_root', 'segment_captions')
    return args


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--boundaries', required=True,
                   help='EfficientGEBD boundary json (defines the segments)')
    p.add_argument('--head', default=None)
    p.add_argument('--tracks_dir', default=None,
                   help='<stem>_sam2_tracks.json files (default: config key train_tracks_dir)')
    p.add_argument('--fps', type=float, default=None,
                   help='override; default is the tracking json native_fps')
    p.add_argument('--output_dir', default=None,
                   help='results are written here as <video_stem>_segment_'
                        'captions[_<track_mode>][_center][_split]_fps<n>_mf<n>.json '
                        '(default: <train_gt_root>/segment_captions)')
    p.add_argument('--output', default=None,
                   help='explicit result path; overrides --output_dir naming')
    p.add_argument('--debug_json', default=None,
                   help='explicit debug path; default is the result path '
                        'with _debug before the extension')
    p.add_argument('--no_debug_json', action='store_true', default=False,
                   help='do not write the per-segment debug json')
    p.add_argument('--track_mode', choices=TRACK_MODES, default='native_frames',
                   help="frames the trajectory sent to the model is sampled "
                        "on: 'native_frames' (default, every frame the SAM2 "
                        "json has), 'hoi_keyframes' (~3 FPS), or "
                        "'video_frames' (exactly the frames the model is "
                        "shown)")
    p.add_argument('--limit', type=int, default=0,
                   help='process only the first N segments')
    p.add_argument('--only_segments', default=None,
                   type=lambda s: set(x.strip() for x in s.split(',') if x.strip()),
                   help='comma-separated segment ids (e.g. segment_0003,segment_0010); '
                        'only these are processed (targeted re-runs)')
    p.add_argument('--output_order', choices=('roles_first', 'caption_first'),
                   default='roles_first',
                   help="order of the two output sections. 'caption_first' asks for the "
                        "Caption before the Roles and derives the roles from the caption")

    p.add_argument('--stage', choices=('all', 'naming', 'caption'), default='all',
                   help="'all' (default): naming + roles/caption in one pass. "
                        "'naming': selection + naming only, writes "
                        "<stem>_object_names.json/.csv for manual verification. "
                        "'caption': roles/caption with --verified_names fixed")
    p.add_argument('--selection', choices=('hoi', 'all'), default='hoi',
                   help="tracks given to the captioner: 'hoi' (default) the HOI-DETR "
                        "link selection; 'all' every track active in the segment "
                        "(minus EXCLUDEd ones), roles decide participation")
    p.add_argument('--naming_mode', choices=('context', 'crop'), default='context',
                   help="'context' (default): crops chosen from the track's history up "
                        "to the naming segment's end + 2 full frames with the object's "
                        "box. 'crop': the original top-6 largest crops of the naming "
                        "segment only")
    p.add_argument('--naming_samples', type=int, default=1,
                   help='naming requests per track; the name is the first, the '
                        'others (other seeds) only flag disagreement for the '
                        'manual check (default: %(default)s)')
    p.add_argument('--verified_names', default=None,
                   help='--stage caption/all: verified name sheet (csv/json from '
                        '--stage naming, or a directory of <stem>_object_names.csv)')

    p.add_argument('--hoi_hand_iou_thr', type=float, default=0.4)
    p.add_argument('--hoi_object_iou_thr', type=float, default=0.5)
    p.add_argument('--hoi_mask_coverage_thr', type=float, default=0.3,
                   help='step 1 stage 2: a detection left unmatched by the '
                        'IoU Hungarian may still be recovered onto an '
                        'unmatched track when that track\'s own SAM2 mask '
                        'fills at least this fraction of the detection box. '
                        'Per track, not the mask union (default: %(default)s)')

    p.add_argument('--port', type=int, default=DEFAULT_PORT,
                   help='vLLM server port; the endpoint is '
                        'http://localhost:<port>/v1 (default: %(default)s)')
    p.add_argument('--model', default=DEFAULT_MODEL)
    p.add_argument('--target_fps', type=float, default=TARGET_SAMPLE_FPS,
                   help='frames per second sampled from each segment '
                        '(default: %(default)s, the native rate)')
    p.add_argument('--max_frames', type=int, default=MAX_SEGMENT_FRAMES,
                   help='hard cap on frames per segment; past 80 the server '
                        'downscales frames to fit its video-token budget '
                        '(default: %(default)s)')
    p.add_argument('--jpeg_quality', type=int, default=90)
    p.add_argument('--temperature', type=float, default=0.7)
    p.add_argument('--top_p', type=float, default=0.80)
    p.add_argument('--top_k', type=int, default=20)
    p.add_argument('--min_p', type=float, default=0.0)
    p.add_argument('--presence_penalty', type=float, default=1.5)
    p.add_argument('--repetition_penalty', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max_tokens', type=int, default=1024)
    p.add_argument('--timeout', type=float, default=600.)
    p.add_argument('--decode_backend', default='auto',
                   choices=('auto', 'decord', 'opencv'))
    p.add_argument('--batch_decode', action='store_true', default=False,
                   help='speed only, the same requests and outputs: naming candidate '
                        'frames decoded in one sorted pass instead of one seek per '
                        'frame, one frame cache shared by naming and the caption '
                        'payload, hand-mask unions and crop sharpness reused across '
                        'naming requests (see FrameReader, select_history_views)')
    p.add_argument('--frame_cache_mb', type=int, default=1024,
                   help='--batch_decode: memory cap of the prefetch buffer, of the RGB batch cache and of the '
                        'hand-mask cache, each (MiB, least recently used dropped)')
    return p.parse_args()


if __name__ == '__main__':
    process_video(check_args(parse_args()))
