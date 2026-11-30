"""
track_hoi_sam2_v1.py
--------------------
HOI-DETR keyframe detections  +  SAM 2.1 persistent tracking  (V1 baseline).

    original video                     (native frame rate)
          +
    HOI-DETR detections @ 3 FPS keyframes
          |
          v
    SAM2.1 SAM2VideoPredictor tracking @ native frame rate
          |
          v
    persistent HAND / OBJECT tracks (H_001, O_001, ...)

Division of labour:
    HOI-DETR  ->  periodic new-entity discovery
    SAM2.1    ->  persistent temporal tracking

At every HOI keyframe the detector's boxes are compared against the boxes
SAM2 has tracked *to that same frame*. A detection that overlaps an
already-tracked entity of the same type is EXISTING (and is dropped --
V1 never re-anchors); a detection that does not is NEW and becomes a
fresh SAM2 track seeded with the HOI box as a box prompt.

NEW-object gate
---------------
--new-object-mode picks how a detection is judged to be a NEW entity:

    iou            max same-type bbox IoU <= threshold      (V1 default)
    m_non          m_non > --m-non-threshold, where m_non is the fraction
                   of the detection box NOT covered by the union of the
                   pre-existing active same-type SAM masks (SAM2MOT-style)
    iou_and_m_non  NEW only when both of the above say NEW

The gate decides *whether* a track is created. Which existing track an
EXISTING detection is attributed to is max same-type bbox IoU in every
mode -- unchanged from V1.

Detections scoring below --det_score_thr (default 0.4) are dropped before
association entirely: they are not compared against any SAM2 track, cannot
create one, and cannot be attributed to one. They stay in the keyframe log
with decision 'skipped_low_score' so the filtering is auditable.
--det_score_thr 0 restores the pre-filter behaviour.

V1 association is deliberately minimal -- **same-type bbox IoU only**:
no semantic/CLIP/DINO similarity, no appearance Re-ID, no Hungarian
matching, no motion model, no dormant-track Re-ID, no re-prompting of
matched tracks, no extra dedup/NMS. Known limitation: an object that
leaves the FOV and returns gets a new id.

Usage
-----
    python data_pipeline/stage1_entities/track_hoi_sam2_v1.py \
        --video_path <train_gt_root>/videos/<stem>.mp4 \
        --save_video

    # --hoi_json defaults to <hoi_dir>/<video_stem>.json (--hoi_dir:
    # <train_gt_root>/hoi_keyframes) and --output_dir to
    # <train_gt_root>/sam2_v1 plus the mode suffixes; both can still be
    # given explicitly. --checkpoint defaults to sam2_checkpoint of
    # configs/paths.yaml. Thresholds default to hand 0.4 / object 0.5.
    # run_train_gt.py passes the settings of the benchmark (config.sh).

Masks
-----
Every active track's full-resolution SAM2 mask is written into the output
JSON at frames[].tracks[].mask as column-major COCO RLE (pycocotools
compatible), null where the track is inactive on that frame. It is the
exact mask `bbox` and `mask_area` are derived from -- binarised as
mask_logits > 0.0 -- so downstream consumers never have to re-run SAM2 or
approximate a mask from the box. Disable with --no_export_masks.
"""

import argparse
import contextlib
import json
import os
import statistics
import subprocess
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))  # repo root
from egospark_paths import path  # noqa: E402

# SAM 2 repository (config key sam2_repo), put on sys.path for its sam2
# package; leave it empty when sam2 is installed in the environment.
SAM2_REPO = path('sam2_repo')
if SAM2_REPO and SAM2_REPO not in sys.path:
    sys.path.insert(0, SAM2_REPO)

# Importing sam2 initialises its hydra config module, which is what makes
# 'configs/sam2.1/sam2.1_hiera_l.yaml' resolvable by name.
from sam2.build_sam import build_sam2_video_predictor  # noqa: E402


# --checkpoint default: sam2_checkpoint of configs/paths.yaml
# (sam2.1_hiera_large.pt)
DEFAULT_CONFIG = 'configs/sam2.1/sam2.1_hiera_l.yaml'
# The HOI JSON is named after the video, so only --video_path is required:
# <hoi_dir>/<video_stem>.json is looked up automatically. Default folders,
# under train_gt_root of configs/paths.yaml:
DEFAULT_HOI_SUBDIR    = 'hoi_keyframes'
DEFAULT_OUTPUT_SUBDIR = 'sam2_v1'

# How a detection is judged to be a NEW entity rather than one already
# tracked. Only the NEW-track gate changes between modes; an EXISTING
# detection is always assigned to the same-type track with the highest
# bbox IoU, exactly as in V1.
NEW_OBJECT_MODES = ('iou', 'm_non', 'iou_and_m_non')
# How a detection is paired with an existing track.
#   max_iou   -- V1:each detection independently takes its argmax track, so
#                two detections may share one track.
#   hungarian -- SAM2MOT-style global one-to-one assignment per entity type
MATCH_MODES = ('max_iou', 'hungarian')
# HOI-DETR ran at score_thr 0.3, so its keyframe JSONs still carry weak
# detections. Anything below this score is dropped before association: it
# is never compared against a SAM2 track and can never open a new one.
DEFAULT_DET_SCORE_THR = 0.4
# Output directory suffix per mode, so a non-default mode cannot silently
# overwrite the V1 results (only applied when --output_dir is not given).
MODE_DIR_SUFFIX  = {'iou': '', 'm_non': '_mnon', 'iou_and_m_non': '_iou_mnon'}
MATCH_DIR_SUFFIX = {'max_iou': '', 'hungarian': '_hungarian'}
QR_DIR_SUFFIX    = {False: '', True: '_qr'}


def qr_dir_suffix(quality_reconst, matched_iou_thr):
    """
    '' / '_qr' / '_qr_iou0p7' -- the Q-R part of the default output dir.

    The matched_iou gate is a separate experimental axis from --quality_
    reconst, so it needs its own suffix: without it a gated run and an
    ungated one land in the same directory and the second overwrites the
    first.
    """
    if not quality_reconst:
        return ''
    if matched_iou_thr is None:
        return '_qr'
    txt = '%g' % matched_iou_thr
    if '.' not in txt:
        txt += '.0'
    return '_qr_iou' + txt.replace('.', 'p').replace('-', 'm')
# Price of an edge the type-specific IoU gate rejects. Large enough that
# the solver never trades a valid edge for an invalid one.
INVALID_COST = 1e6

# SAM2MOT Quality Reconstruction thresholds on SAM2's per-object
# object_score_logits (NOT the pixel-wise mask logits).
QUALITY_RECONST_TAU_R = 8.0
QUALITY_RECONST_TAU_P = 6.0
QUALITY_RECONST_TAU_S = 2.0


def classify_track_quality(logit):
    """SAM2MOT track state from one object_score_logit."""
    if logit > QUALITY_RECONST_TAU_R:
        return 'reliable'
    if logit > QUALITY_RECONST_TAU_P:
        return 'pending'
    if logit > QUALITY_RECONST_TAU_S:
        return 'suspicious'
    return 'lost'
MODE_METHOD_NAME = {
    'iou':           'type_separated_per_detection_max_bbox_iou',
    'm_non':         'type_separated_per_detection_m_non_gate'
                     '__max_bbox_iou_assignment',
    'iou_and_m_non': 'type_separated_per_detection_iou_and_m_non_gate'
                     '__max_bbox_iou_assignment',
}

# HOI-DETR class_id -> persistent entity type. class 1 (firstobject) and
# class 2 (secondobject) are merged into a single OBJECT pool for
# association; the original class_id/class_name survives in the logs.
CLASS_ID_TO_ENTITY = {0: 'hand', 1: 'object', 2: 'object'}
ENTITY_PREFIX      = {'hand': 'H', 'object': 'O'}

# Track colours (BGR) for --save_video
COL_HAND   = (32, 50, 220)
COL_OBJECT = (10, 194, 255)


# ══════════════════════════════════════════════════════════════
# Geometry
# ══════════════════════════════════════════════════════════════
def bbox_iou(a, b):
    """IoU of two xyxy boxes."""
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1); ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


# ══════════════════════════════════════════════════════════════
# Rectangular linear-sum assignment (Hungarian)
# ══════════════════════════════════════════════════════════════
# scipy is not installed in the sam2 env, and pulling it in risks
# disturbing a working SAM2 install, so scipy is used when available and an
# exact Jonker-Volgenant fallback otherwise. Both minimise total cost; the
# fallback was checked against scipy.optimize.linear_sum_assignment on
# random and heavily-tied matrices. Where several assignments
# share the optimal cost either may be returned -- in this pipeline the
# ties are all IoU==0 pairs, which the validity gate rejects anyway.
try:
    from scipy.optimize import linear_sum_assignment as _lsa   # noqa: E402
    HUNGARIAN_BACKEND = 'scipy.optimize.linear_sum_assignment'
except ImportError:                                            # pragma: no cover
    _lsa = None
    HUNGARIAN_BACKEND = 'builtin_jonker_volgenant'


def _lsa_fallback(cost):
    """Exact O(n^2 m) Jonker-Volgenant; same contract as scipy's."""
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


# ══════════════════════════════════════════════════════════════
# Mask serialisation (COCO RLE)
# ══════════════════════════════════════════════════════════════
# SAM2 produces a full-resolution boolean mask per (frame, track). Raw bits
# would be ~38 KB each (hundreds of MB per video), so masks are serialised
# as column-major COCO run-length encoding, byte-for-byte compatible with
# pycocotools -- a stored mask decodes with
#
#     from pycocotools import mask as mask_utils
#     m = mask_utils.decode({'size': rle['size'],
#                            'counts': rle['counts'].encode('ascii')})
#
# pycocotools is not installed in the sam2 env, so both directions are
# implemented here in numpy; rle_decode() is the inverse of rle_encode().

def _counts_to_string(counts):
    """maskApi.c rleToString(): delta + LEB128-style 6-bit chunks."""
    out = []
    for i, cnt in enumerate(counts):
        x = int(cnt)
        if i > 2:
            x -= int(counts[i - 2])
        while True:
            c = x & 0x1F
            x >>= 5                     # arithmetic shift, as in C
            more = (x != -1) if (c & 0x10) else (x != 0)
            if more:
                c |= 0x20
            out.append(chr(c + 48))
            if not more:
                break
    return ''.join(out)


def _string_to_counts(s):
    """maskApi.c rleFrString(): inverse of _counts_to_string()."""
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


def rle_encode(mask_np):
    """Boolean HxW numpy array -> {'size': [H, W], 'counts': str}."""
    h, w = mask_np.shape
    flat = mask_np.reshape(-1, order='F').astype(np.uint8)
    # Run boundaries; COCO's count list always starts with a 0-run.
    idx = np.flatnonzero(np.diff(flat))
    bounds = np.concatenate(([-1], idx, [flat.size - 1]))
    counts = np.diff(bounds).tolist()
    if flat.size and flat[0] == 1:
        counts = [0] + counts
    return {'size': [int(h), int(w)], 'counts': _counts_to_string(counts)}


def rle_decode(rle):
    """{'size': [H, W], 'counts': str} -> boolean HxW numpy array."""
    h, w = rle['size']
    counts = _string_to_counts(rle['counts'])
    flat = np.zeros(h * w, dtype=bool)
    pos, val = 0, False
    for c in counts:
        if val and c:
            flat[pos:pos + c] = True
        pos += c
        val = not val
    return flat.reshape((h, w), order='F')


def mask_to_bbox(mask_2d):
    """
    Tight bbox of a boolean HxW mask, in original video pixels.

    Returns (bbox, area) with bbox = [xmin, ymin, xmax, ymax] where the
    max side is exclusive (max_index + 1), so the box spans the full
    extent of the masked pixels. Returns (None, 0) for an empty mask.
    """
    area = int(mask_2d.sum().item())
    if area == 0:
        return None, 0
    rows = torch.any(mask_2d, dim=1).nonzero().flatten()
    cols = torch.any(mask_2d, dim=0).nonzero().flatten()
    y1 = int(rows[0].item()); y2 = int(rows[-1].item()) + 1
    x1 = int(cols[0].item()); x2 = int(cols[-1].item()) + 1
    return [float(x1), float(y1), float(x2), float(y2)], area


# ══════════════════════════════════════════════════════════════
# Tracker
# ══════════════════════════════════════════════════════════════
class HoiSam2Tracker:
    """
    Owns ONE predictor and ONE inference_state for the whole video.
    reset_state() is never called: SAM 2.1 supports adding objects after
    tracking has begun, which is exactly what incremental discovery needs.
    """

    def __init__(self, predictor, state, hand_iou_thr, object_iou_thr,
                 store_masks=False, export_masks=False,
                 new_object_mode='iou', m_non_thr=0.7, log_m_non=False,
                 det_score_thr=DEFAULT_DET_SCORE_THR, match_mode='max_iou',
                 quality_reconst=False, quality_reconst_iou_thr=None):
        self.predictor = predictor
        self.state     = state
        # Separate thresholds per entity type: HAND and OBJECT behave
        # differently here. A SAM mask on a hand tends to run up the
        # forearm, so its bbox is systematically larger than HOI-DETR's
        # tight hand box and the IoU of a correct match sits lower; object
        # masks track their box much more closely. In a threshold check,
        # hand 0.5 rejected correct hand matches (they became duplicate
        # tracks), while 0.3 merged distinct hands into one
        # over-extended track.
        self.iou_thr   = {'hand': hand_iou_thr, 'object': object_iou_thr}
        # Masks are kept in RAM (as RLE) when the visualization needs them
        # or when they are to be written into the output JSON.
        self.export_masks = export_masks
        self.store_masks  = store_masks or export_masks

        # NEW-track gate. 'iou' is V1: nothing below is evaluated, so the
        # default path is byte-for-byte what it was.
        self.new_object_mode = new_object_mode
        self.match_mode      = match_mode
        self.quality_reconst = quality_reconst
        # None -> original SAM2MOT trigger (pending only). A value gates
        # Q-R further to matched_iou < thr, i.e. only tracks that have
        # actually drifted away from the box they matched.
        self.quality_reconst_iou_thr = quality_reconst_iou_thr
        self.det_score_thr   = det_score_thr
        self.m_non_thr       = m_non_thr
        self.log_m_non       = log_m_non
        self.need_m_non      = (new_object_mode in ('m_non', 'iou_and_m_non')
                                or log_m_non)
        # Raw boolean masks of the most recently recorded frame only.
        # m_non needs real pixels, and decoding them back out of RLE per
        # keyframe is both slower and pointless when we have just produced
        # them. One frame is all the association snapshot ever needs, so
        # memory stays bounded (~300 KB per active track).
        self._snap_frame = None
        self._snap_masks = {}
        self._snap_misses = 0

        self.num_frames = state['num_frames']
        self.height     = state['video_height']
        self.width      = state['video_width']

        # Persistent registry. track_id ("H_001") is the human-facing id;
        # sam_obj_id is a globally unique int handed to SAM2 (hands and
        # objects share one integer space so they can never collide).
        self.registry        = {}   # track_id -> meta dict
        self.sam_to_track    = {}   # sam_obj_id -> track_id
        self.next_sam_obj_id = 1
        self.counters        = {'hand': 0, 'object': 0}

        # frame_idx -> {track_id: {bbox, mask_area, active}}
        self.frame_tracks = {}
        # frame_idx -> {track_id: COCO RLE dict} (only with store_masks)
        self.frame_masks  = {}

        # Next native frame index that still needs propagating. None until
        # the first object exists.
        self.next_prop_frame = None

    # ── recording ────────────────────────────────────────────
    def _record_masks(self, frame_idx, obj_ids, video_res_masks):
        """Turn one frame's SAM2 output into per-track bbox/area records."""
        binary = video_res_masks > 0.0          # spec: mask_logits > 0.0
        per_track = self.frame_tracks.setdefault(frame_idx, {})
        per_mask  = self.frame_masks.setdefault(frame_idx, {}) if self.store_masks else None
        if self.need_m_non and frame_idx != self._snap_frame:
            self._snap_frame, self._snap_masks = frame_idx, {}
        for i, sam_obj_id in enumerate(obj_ids):
            track_id = self.sam_to_track.get(sam_obj_id)
            if track_id is None:
                continue
            m = binary[i, 0]
            bbox, area = mask_to_bbox(m)
            m_np = None
            if area > 0 and (per_mask is not None or self.need_m_non):
                m_np = m.cpu().numpy()
            per_track[track_id] = {
                'bbox':      bbox,
                'mask_area': area,
                # Empty mask -> inactive on this frame only. The track is
                # never removed from the registry (no Re-ID in V1).
                'active':    area > 0,
            }
            if per_mask is not None and m_np is not None:
                per_mask[track_id] = rle_encode(m_np)
            if self.need_m_non and m_np is not None:
                self._snap_masks[track_id] = m_np

    # ── propagation ──────────────────────────────────────────
    def propagate_until(self, target_frame_idx, pbar_desc=''):
        """
        Advance SAM2 tracking up to and including `target_frame_idx`.

        propagate_in_video()'s processing_order is
        range(start_frame_idx, min(start+max_frame_num_to_track, N-1)+1),
        i.e. start-inclusive and end-inclusive, so tracking exactly
        [next_prop_frame .. target] means
        max_frame_num_to_track = target - next_prop_frame. next_prop_frame
        is then bumped past the target, so no frame is ever propagated
        twice and none is skipped.
        """
        if self.next_prop_frame is None:
            return
        target = min(target_frame_idx, self.num_frames - 1)
        if self.next_prop_frame > target:
            return
        start = self.next_prop_frame
        for frame_idx, obj_ids, video_res_masks in self.predictor.propagate_in_video(
            inference_state=self.state,
            start_frame_idx=start,
            max_frame_num_to_track=target - start,
            reverse=False,
        ):
            self._record_masks(frame_idx, obj_ids, video_res_masks)
        self.next_prop_frame = target + 1

    # ── track creation ───────────────────────────────────────
    def create_track(self, frame_idx, entity_type, box, det_meta):
        """Register a new persistent entity and seed SAM2 with its HOI box."""
        self.counters[entity_type] += 1
        track_id   = f"{ENTITY_PREFIX[entity_type]}_{self.counters[entity_type]:03d}"
        sam_obj_id = self.next_sam_obj_id
        self.next_sam_obj_id += 1

        self.registry[track_id] = {
            'sam_obj_id':                      sam_obj_id,
            'entity_type':                     entity_type,
            'created_frame_idx':               frame_idx,
            'created_from_detection_class_id': det_meta.get('class_id'),
            'created_from_detection_class_name': det_meta.get('class_name'),
            'created_from_detection_score':    det_meta.get('score'),
            'created_from_detection_bbox':     list(box),
        }
        self.sam_to_track[sam_obj_id] = track_id

        # HOI boxes are absolute xyxy in original-frame pixels, which is
        # exactly what add_new_points_or_box expects: with the default
        # normalize_coords=True it divides by (video_W, video_H) itself,
        # so no pre-normalisation here (that would double-convert).
        _, obj_ids, video_res_masks = self.predictor.add_new_points_or_box(
            inference_state=self.state,
            frame_idx=frame_idx,
            obj_id=sam_obj_id,
            box=np.array(box, dtype=np.float32),
        )
        # Record ONLY the object just created. The call returns masks
        # consolidated over every object at this frame, but a new object
        # is a conditioning prompt while a quality reconstruction earlier
        # in this same keyframe is a correction on an already-tracked
        # frame -- different storage paths, so the consolidated tensor is
        # not guaranteed to carry the corrected mask of a track that was
        # just reconstructed. Feeding all of them back would overwrite
        # that track's corrected current-frame record with a stale mask.
        # Every other track's record for this frame was already written by
        # propagate_until(), and by Q-R where it fired.
        obj_ids_list = [int(o) for o in obj_ids]
        new_pos = obj_ids_list.index(int(sam_obj_id))
        self._record_masks(frame_idx, [int(sam_obj_id)],
                           video_res_masks[new_pos:new_pos + 1])

        if self.next_prop_frame is None:
            self.next_prop_frame = frame_idx + 1
        return track_id

    # ── quality reconstruction (SAM2MOT-style) ───────────────
    def get_object_score_logit(self, frame_idx, track_id):
        """
        SAM2's object_score_logit for one persistent track at one frame.

        This is the per-object confidence head, not a statistic of the
        pixel-wise mask logits. Correction outputs land in
        temp_output_dict_per_obj and are only folded into
        output_dict_per_obj by the next propagate preflight, so temp is
        searched first and the propagated store second. Returns None when
        the frame has no output for that object -- the caller then skips
        reconstruction instead of failing.
        """
        sam_obj_id = self.registry[track_id]['sam_obj_id']
        obj_idx = self.state['obj_id_to_idx'].get(sam_obj_id)
        if obj_idx is None:
            return None
        for root_name in ('temp_output_dict_per_obj', 'output_dict_per_obj'):
            obj_dict = self.state.get(root_name, {}).get(obj_idx)
            if obj_dict is None:
                continue
            for storage_key in ('cond_frame_outputs', 'non_cond_frame_outputs'):
                out = obj_dict.get(storage_key, {}).get(frame_idx)
                if out is None:
                    continue
                logits = out.get('object_score_logits')
                if logits is None:
                    continue
                return float(logits.detach().float().reshape(-1)[0].cpu().item())
        return None

    def apply_quality_reconstruction(self, frame_idx, keyframe, decisions):
        """
        Re-prompt pending tracks with the detector box they matched.

        Runs AFTER the keyframe's decisions are frozen, so it can never
        change this keyframe's association, new-object or m_non results.
        Only tracks that matched an existing detection and whose SAM2
        object_score_logit is in the pending band (tau_p, tau_r] are
        corrected; reliable / suspicious / lost are left alone. The same
        persistent track_id and the same sam_obj_id are reused -- Q-R
        never creates an id of either kind.
        """
        qr_logs = []
        if not self.quality_reconst:
            return qr_logs

        for dec in decisions:
            dec['quality_reconst_enabled']   = True
            dec['sam2_object_score_logit']   = None
            dec['sam2_quality_state']        = None
            dec['quality_reconst_triggered'] = False
            dec['quality_reconst_bbox']      = None
            dec['quality_reconst_post_logit'] = None
            dec['quality_reconst_skip_reason'] = None

        # Pass 1 -- read every logit BEFORE any correction, so a trigger
        # earlier in this keyframe cannot influence a later decision.
        candidates = {}
        for dec in decisions:
            if dec['decision'] != 'existing' or not dec.get('matched_track_id'):
                continue
            tid = dec['matched_track_id']
            pre = self.get_object_score_logit(frame_idx, tid)
            dec['sam2_object_score_logit'] = pre
            dec['sam2_quality_state'] = (classify_track_quality(pre)
                                         if pre is not None else None)
            # One correction per track. hungarian is already one-to-one;
            # under max_iou two detections may share a track, so the
            # highest matched_iou wins, detector score breaking ties.
            key = (dec.get('matched_iou') or 0.0, dec.get('score') or 0.0)
            if tid not in candidates or key > candidates[tid][0]:
                if tid in candidates:
                    candidates[tid][1]['quality_reconst_skip_reason'] = \
                        'superseded_by_better_detection_for_same_track'
                candidates[tid] = (key, dec)
            else:
                dec['quality_reconst_skip_reason'] = \
                    'superseded_by_better_detection_for_same_track'

        # Pass 2 -- correct the pending ones.
        for tid, (_, dec) in sorted(candidates.items()):
            pre   = dec['sam2_object_score_logit']
            state = dec['sam2_quality_state']
            score = dec.get('score')
            if pre is None:
                dec['quality_reconst_skip_reason'] = 'object_score_logits_unavailable'
                continue
            if score is None or score < self.det_score_thr:
                dec['quality_reconst_skip_reason'] = 'detection_score_below_threshold'
                continue
            if state != 'pending':
                dec['quality_reconst_skip_reason'] = f'state_{state}'
                continue
            if self.quality_reconst_iou_thr is not None:
                # The IoU of the association actually taken, never max_iou:
                # under hungarian the assigned track need not be the argmax.
                m_iou = dec.get('matched_iou')
                if m_iou is None:
                    dec['quality_reconst_skip_reason'] = 'matched_iou_unavailable'
                    continue
                if m_iou >= self.quality_reconst_iou_thr:
                    dec['quality_reconst_skip_reason'] = 'matched_iou_above_qr_threshold'
                    continue

            sam_obj_id = self.registry[tid]['sam_obj_id']
            det_bbox   = list(dec['bbox'])
            _, obj_ids, video_res_masks = self.predictor.add_new_points_or_box(
                inference_state=self.state,
                frame_idx=frame_idx,
                obj_id=sam_obj_id,
                box=np.asarray(det_bbox, dtype=np.float32),
                clear_old_points=True,
            )
            # Refresh THIS frame's records from the corrected output --
            # bbox, mask_area, active, exported RLE and the m_non snapshot
            # all come from _record_masks, which is consolidated over every
            # object, so repeated corrections stay consistent.
            self._record_masks(frame_idx, obj_ids, video_res_masks)
            post = self.get_object_score_logit(frame_idx, tid)

            dec['quality_reconst_triggered']  = True
            dec['quality_reconst_bbox']       = det_bbox
            dec['quality_reconst_post_logit'] = post

            self.registry[tid].setdefault('quality_reconstruction_history', [])
            self.registry[tid]['quality_reconstruction_history'].append({
                'frame_idx':              frame_idx,
                'detection_idx':          dec['detection_idx'],
                'det_score':              score,
                'bbox':                   det_bbox,
                'pre_object_score_logit': pre,
                'post_object_score_logit': post,
            })
            qr_logs.append({
                'track_id':      tid,
                'entity_type':   dec['entity_type'],
                'detection_idx': dec['detection_idx'],
                'sam_obj_id':    sam_obj_id,
                'det_score':     score,
                'det_bbox':      det_bbox,
                'pre_object_score_logit':  pre,
                'pre_quality_state':       state,
                'triggered':               True,
                'post_object_score_logit': post,
            })
        return qr_logs

    # ── association ──────────────────────────────────────────
    def active_tracks_at(self, frame_idx, entity_type):
        """Same-type tracks with a non-empty SAM2 mask on this frame."""
        out = []
        for track_id, rec in self.frame_tracks.get(frame_idx, {}).items():
            if not rec['active']:
                continue
            if self.registry[track_id]['entity_type'] != entity_type:
                continue
            out.append((track_id, rec['bbox']))
        return out

    def _snapshot_mask(self, frame_idx, track_id):
        """Boolean mask of one track at one frame, or None."""
        if self.need_m_non and frame_idx == self._snap_frame:
            m = self._snap_masks.get(track_id)
            if m is not None:
                return m
        rle = self.frame_masks.get(frame_idx, {}).get(track_id)
        if rle is not None:
            return rle_decode(rle)
        self._snap_misses += 1
        return None

    def same_type_mask_union(self, frame_idx, pool):
        """
        OR of the SAM masks of the PRE-EXISTING ACTIVE SAME-TYPE tracks in
        `pool` at `frame_idx`.

        `pool` is the frozen snapshot associate_keyframe() took before any
        detection was processed, so a track created earlier in this same
        keyframe is not in it and cannot influence a later detection.
        Returns None when the pool contributes no mask at all.
        """
        union = None
        for track_id, _ in pool:
            m = self._snapshot_mask(frame_idx, track_id)
            if m is None:
                continue
            union = m.copy() if union is None else np.logical_or(union, m)
        return union

    def m_non(self, box, union):
        """
        Fraction of the detection box NOT covered by the same-type mask
        union:   m_non = 1 - area(B_det & M_union) / area(B_det)

        0.0 -> the box is fully covered by existing same-type masks
        1.0 -> none of it is

        The box is rasterised on the original frame grid (floor on the min
        side, ceil on the max side, clipped to the image) and the union is
        already at that resolution, so nothing is resized. An empty pool,
        or a box that clips away to nothing, counts as fully uncovered.
        """
        x1 = int(np.floor(box[0])); y1 = int(np.floor(box[1]))
        x2 = int(np.ceil(box[2]));  y2 = int(np.ceil(box[3]))
        x1 = max(0, min(x1, self.width));  x2 = max(0, min(x2, self.width))
        y1 = max(0, min(y1, self.height)); y2 = max(0, min(y2, self.height))
        det_area = (x2 - x1) * (y2 - y1)
        if det_area <= 0 or union is None:
            return 1.0, int(max(det_area, 0)), 0
        covered = int(union[y1:y2, x1:x2].sum())
        return float(1.0 - covered / det_area), det_area, covered

    # ── association ──────────────────────────────────────────
    def _det_context(self, det, det_idx, pools):
        """Everything both matchers need for one surviving detection."""
        class_id    = det['class_id']
        entity_type = CLASS_ID_TO_ENTITY[class_id]
        box         = det['box']
        # Raw IoU, never rounded: the argmax, the Hungarian cost and the
        # threshold comparison must all see the exact value. Rounding to
        # 6 dp first could reorder two near-identical candidates or flip a
        # max_iou sitting within 5e-7 of the threshold. The same raw value
        # is logged, so the record always reproduces the decision taken.
        candidates = [
            {'track_id': tid, 'iou': bbox_iou(box, tbox)}
            for tid, tbox in pools[entity_type]
        ]
        best = max(candidates, key=lambda c: c['iou']) if candidates else None
        return {
            'detection_idx':     det_idx,
            'class_id':          class_id,
            'source_class_id':   class_id,
            'source_class_name': det.get('class_name'),
            'score':             det.get('score'),
            'entity_type':       entity_type,
            'bbox':              list(box),
            'det_score_threshold': self.det_score_thr,
            'iou_threshold_used': self.iou_thr[entity_type],
            'candidate_ious':    candidates,
            'max_iou':           best['iou'] if best else 0.0,
            'best_track_id':     best['track_id'] if best else None,
            'match_mode':        self.match_mode,
            'new_object_mode':   self.new_object_mode,
        }

    def _m_non_fields(self, box, entity_type, unions):
        """m_non for one detection, or the all-None record when unused."""
        if not self.need_m_non:
            return {'m_non': None, 'm_non_threshold': None,
                    'm_non_says_new': None, 'm_non_det_area_px': None,
                    'm_non_covered_px': None}
        m_non, det_area, covered = self.m_non(box, unions[entity_type])
        return {'m_non': m_non, 'm_non_threshold': self.m_non_thr,
                'm_non_says_new': m_non > self.m_non_thr,
                'm_non_det_area_px': det_area, 'm_non_covered_px': covered}

    def _associate_max_iou(self, live, pools, unions):
        """
        V1 matcher, unchanged: every detection independently takes the
        same-type track with the highest bbox IoU. NOT one-to-one -- two
        detections may legitimately resolve to the same track. Boundary is
        exactly > thr -> existing, <= thr -> new.
        """
        decisions = []
        for rec, det in live:
            etype = rec['entity_type']
            iou_says_new = not (rec['max_iou'] > self.iou_thr[etype])
            mn = self._m_non_fields(rec['bbox'], etype, unions)

            if self.new_object_mode == 'iou':
                is_new = iou_says_new
            elif self.new_object_mode == 'm_non':
                is_new = mn['m_non_says_new']
            else:                                   # iou_and_m_non
                is_new = iou_says_new and mn['m_non_says_new']

            rec.update(mn)
            rec['iou_says_new']     = iou_says_new
            rec['matched_track_id'] = None if is_new else rec['best_track_id']
            # IoU of the association actually taken (None when none was).
            rec['matched_iou']      = None if is_new else rec['max_iou']
            rec['decision']         = 'new' if is_new else 'existing'
            decisions.append(rec)
        return decisions, {}

    def _associate_hungarian(self, live, pools, unions):
        """
        SAM2MOT-style global one-to-one assignment, HAND and OBJECT solved
        as two completely separate problems.

            cost = 1 - bbox_iou, minimised by linear_sum_assignment

        A returned pair is only honoured when it clears the same
        type-specific IoU threshold the baseline uses; a forced pair below
        it is discarded and both its detection and its track go back to
        the unmatched sets. So a track receives at most one detection and
        a detection joins at most one track.

        New-object logic then runs on the UNMATCHED detections only, in
        SAM2MOT's order: Hungarian -> unmatched -> m_non distinctness ->
        initialise. An unmatched detection that m_non rejects is NOT
        forced onto its argmax track; it is recorded as 'suppressed' and
        creates nothing.
        """
        by_type = {'hand': [], 'object': []}
        for rec, det in live:
            by_type[rec['entity_type']].append(rec)

        matched, unmatched_tracks, kf_matches = {}, [], []
        for etype in ('hand', 'object'):
            recs  = by_type[etype]
            track_ids = [tid for tid, _ in pools[etype]]
            assigned_tracks = set()
            if recs and track_ids:
                iou = np.array([[c['iou'] for c in r['candidate_ious']]
                                for r in recs], dtype=float)
                # The validity gate is applied to the COST MATRIX, not to
                # the solution. An edge below the threshold can never be
                # part of a valid match, so letting it compete would let it
                # crowd out valid ones: with thr 0.5 and
                #     IoU = [[1.00, 0.51],
                #            [0.51, 0.49]]
                # the ungated optimum is (1.00, 0.49) -> one valid match,
                # while (0.51, 0.51) gives two. Pricing invalid edges at
                # INVALID_COST makes the solver prefer any assignment that
                # keeps valid edges, so it only returns an invalid pair
                # when no valid one was available for that row.
                valid_mask = iou > self.iou_thr[etype]
                cost_gated = np.where(valid_mask, 1.0 - iou, INVALID_COST)
                rows, cols = linear_sum_assignment(cost_gated)
                for i, j in zip(rows, cols):
                    rec, tid, v = recs[i], track_ids[j], float(iou[i, j])
                    valid = bool(valid_mask[i, j])
                    rec['hungarian_assigned_track_id'] = tid
                    rec['hungarian_assigned_iou']      = v
                    rec['hungarian_assignment_valid']  = valid
                    if valid:
                        matched[rec['detection_idx']] = tid
                        assigned_tracks.add(tid)
                        kf_matches.append({'entity_type': etype,
                                           'detection_idx': rec['detection_idx'],
                                           'track_id': tid, 'iou': v})
            unmatched_tracks += [t for t in track_ids if t not in assigned_tracks]

        decisions = []
        for rec, det in live:
            etype = rec['entity_type']
            rec.setdefault('hungarian_assigned_track_id', None)
            rec.setdefault('hungarian_assigned_iou', None)
            rec.setdefault('hungarian_assignment_valid', False)
            tid = matched.get(rec['detection_idx'])
            # In hungarian mode "no valid match" replaces the baseline's
            # "max_iou <= thr" as the IoU half of the NEW test.
            iou_says_new = tid is None
            mn = self._m_non_fields(rec['bbox'], etype, unions)
            rec.update(mn)
            rec['iou_says_new'] = iou_says_new

            if tid is not None:
                rec['matched_track_id'] = tid
                # The Hungarian partner, which need not be the argmax track.
                rec['matched_iou'] = rec['hungarian_assigned_iou']
                rec['decision'] = 'existing'
            else:
                if self.new_object_mode == 'iou':
                    is_new = True
                elif self.new_object_mode == 'm_non':
                    is_new = mn['m_non_says_new']
                else:                               # iou_and_m_non
                    is_new = mn['m_non_says_new']   # iou half already true
                rec['matched_track_id'] = None
                rec['matched_iou'] = None
                rec['decision'] = 'new' if is_new else 'suppressed'
            decisions.append(rec)

        return decisions, {
            'hungarian_matches':           kf_matches,
            'unmatched_detection_indices': [r['detection_idx'] for r, _ in live
                                            if r['detection_idx'] not in matched],
            'unmatched_track_ids':         unmatched_tracks,
        }

    def associate_keyframe(self, keyframe):
        """
        Decide EXISTING / NEW / suppressed for every detection of one HOI
        keyframe.

        Decisions and pools are computed *before* anything is added to
        SAM2, so a track created for detection i can never influence
        detection j of the same keyframe (order independence). Hands are
        only ever compared with hand tracks and objects only with object
        tracks -- a HAND<->OBJECT IoU is never computed, in either matcher.
        """
        frame_idx = keyframe['frame_idx']
        pools = {
            'hand':   self.active_tracks_at(frame_idx, 'hand'),
            'object': self.active_tracks_at(frame_idx, 'object'),
        }

        # One mask union per entity type per keyframe, built from the
        # frozen pool above -- never rebuilt mid-keyframe.
        unions = {}
        if self.need_m_non:
            for etype in ('hand', 'object'):
                unions[etype] = self.same_type_mask_union(frame_idx, pools[etype])

        # Weak detections are dropped before anything is measured, so they
        # neither open a track nor absorb one. Logged, not silent.
        live, skipped = [], []
        for det_idx, det in enumerate(keyframe['detections']):
            score = det.get('score')
            if score is not None and score < self.det_score_thr:
                skipped.append({
                    'detection_idx':     det_idx,
                    'class_id':          det['class_id'],
                    'source_class_id':   det['class_id'],
                    'source_class_name': det.get('class_name'),
                    'score':             score,
                    'entity_type':       CLASS_ID_TO_ENTITY[det['class_id']],
                    'bbox':              list(det['box']),
                    'det_score_threshold': self.det_score_thr,
                    'match_mode':        self.match_mode,
                    'decision':          'skipped_low_score',
                })
                continue
            live.append((self._det_context(det, det_idx, pools), det))

        matcher = (self._associate_max_iou if self.match_mode == 'max_iou'
                   else self._associate_hungarian)
        decisions, kf_extra = matcher(live, pools, unions)
        decisions = sorted(decisions + skipped, key=lambda d: d['detection_idx'])
        return decisions, pools, kf_extra


# ══════════════════════════════════════════════════════════════
# Visualisation
# ══════════════════════════════════════════════════════════════
def resolve_clip_range(native_fps, total_frames, start_sec, end_sec):
    """
    [start_sec, end_sec) seconds -> [start_frame, end_frame) frame indices
    in the ORIGINAL video's index space.

    demo/demo_video_keyframes.py carries a byte-identical copy of this
    function. The two scripts must agree on the range to the frame, or the
    HOI keyframe indices and the SAM2 frame indices silently drift apart,
    so do not change the rounding here without changing it there.
    """
    if start_sec is None and end_sec is None:
        return 0, total_frames, False
    if native_fps <= 0:
        raise RuntimeError('cannot resolve a time range: native fps is %r'
                           % native_fps)
    start_frame = 0 if start_sec is None else int(round(start_sec * native_fps))
    end_frame = (total_frames if end_sec is None
                 else int(round(end_sec * native_fps)))
    start_frame = max(0, min(start_frame, total_frames))
    end_frame = max(0, min(end_frame, total_frames))
    if end_frame <= start_frame:
        raise ValueError(
            '--start_sec/--end_sec select an empty range: frames [%d, %d) '
            'of %d at %.3f fps' % (start_frame, end_frame, total_frames,
                                   native_fps))
    return start_frame, end_frame, True


def clip_suffix(start_sec, end_sec):
    """
    '' for a whole video, '_clip<start_sec>-<end_sec>' for a range.

    Named after the seconds the user asked for, not the frames they resolve
    to, so the file name reads back as the request and matches the
    clip_start / clip_end of the dataset entry it came from. ProcObject-10K
    gives 66%% of its videos more than one disjoint range, so without this
    the second range of a video overwrites the first.

    demo_video_keyframes.py and track_hoi_sam2_v1.py must build the same
    string, or the tracker stops finding the HOI JSON of its own range.
    """
    if (start_sec is None) != (end_sec is None):
        raise ValueError(
            '--start_sec and --end_sec must be given together: got '
            'start_sec=%r, end_sec=%r. Omit both for the whole video.'
            % (start_sec, end_sec))
    if start_sec is None:
        return ''
    fmt = lambda v: ('%.6f' % v).rstrip('0').rstrip('.')
    return '_clip%s-%s' % (fmt(start_sec), fmt(end_sec))

DECODE_CHUNK = 64


def _load_video_frames_range(video_path, image_size, offload_video_to_cpu,
                             img_mean, img_std, compute_device,
                             start_frame, end_frame):
    """
    SAM2's load_video_frames_from_video_file() for one frame range.

    Same decord reader, same resize, same /255 and same mean/std
    normalisation as sam2/utils/misc.py, so the tensor SAM2 receives is the
    one it would have produced for these frames on its own -- only the
    frames outside [start_frame, end_frame) are never decoded. Frames are
    read in chunks and written into a preallocated buffer: the upstream
    version stacks a Python list of per-frame float tensors, which peaks at
    roughly twice the final size, and at 1024x1024 float32 that is ~12.6 MB
    per frame.
    """
    import decord

    img_mean = torch.tensor(img_mean, dtype=torch.float32)[:, None, None]
    img_std = torch.tensor(img_std, dtype=torch.float32)[:, None, None]
    decord.bridge.set_bridge('torch')
    video_height, video_width, _ = decord.VideoReader(video_path).next().shape

    vr = decord.VideoReader(video_path, width=image_size, height=image_size)
    end_frame = min(end_frame, len(vr))
    if end_frame <= start_frame:
        raise ValueError('empty frame range [%d, %d) for %s'
                         % (start_frame, end_frame, video_path))
    n = end_frame - start_frame
    device = torch.device('cpu') if offload_video_to_cpu else compute_device
    images = torch.empty((n, 3, image_size, image_size),
                         dtype=torch.float32, device=device)
    for lo in range(0, n, DECODE_CHUNK):
        idx = list(range(start_frame + lo,
                         min(start_frame + lo + DECODE_CHUNK, end_frame)))
        batch = vr.get_batch(idx).permute(0, 3, 1, 2).float().div_(255.0)
        images[lo:lo + len(idx)] = batch.to(device)
    img_mean = img_mean.to(device)
    img_std = img_std.to(device)
    images -= img_mean
    images /= img_std
    return images, video_height, video_width


@contextlib.contextmanager
def sam2_frame_range(start_frame, end_frame):
    """
    Make the next predictor.init_state() decode only [start, end).

    init_state() only takes a path and its loader decodes the whole file,
    so the loader *it looks up* is swapped for the duration of the call.
    Nothing under sam2/ is edited, and init_state keeps building the
    inference state itself -- including the frame-0 feature warm-up, which
    is then the clip's first frame rather than the video's.
    """
    import sam2.sam2_video_predictor as svp
    original = svp.load_video_frames

    def ranged(video_path, image_size, offload_video_to_cpu,
               img_mean=(0.485, 0.456, 0.406), img_std=(0.229, 0.224, 0.225),
               async_loading_frames=False,
               compute_device=torch.device('cuda')):
        return _load_video_frames_range(
            video_path, image_size, offload_video_to_cpu, img_mean, img_std,
            compute_device, start_frame, end_frame)

    svp.load_video_frames = ranged
    try:
        yield
    finally:
        svp.load_video_frames = original


def open_h264_writer(out_path, fps, width, height):
    """FFmpeg process fed raw BGR frames on stdin."""
    cmd = [
        'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'bgr24',
        '-s:v', f'{width}x{height}', '-r', str(fps), '-i', 'pipe:0',
        '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '20',
        '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p',
        '-movflags', '+faststart', out_path,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def ensure_ffmpeg_on_path(explicit=None):
    """
    open_h264_writer() spawns a bare 'ffmpeg'. The sam2 conda env does not
    ship one, so resolve it in order: --ffmpeg, PATH, this interpreter's
    own bin/, then any sibling conda env's bin/ (conda keeps all envs under
    one directory). Whatever is found is prepended to PATH.
    """
    import glob
    import shutil

    def _use(path):
        os.environ['PATH'] = (os.path.dirname(path) + os.pathsep
                              + os.environ.get('PATH', ''))
        print(f"[INFO] using ffmpeg: {path}")

    if explicit:
        if not (os.path.isfile(explicit) and os.access(explicit, os.X_OK)):
            raise RuntimeError(f"--ffmpeg '{explicit}' is not an executable file")
        _use(explicit)
        return
    if shutil.which('ffmpeg'):
        return

    bindir  = os.path.dirname(os.path.abspath(sys.executable))
    envsdir = os.path.dirname(os.path.dirname(bindir))
    for cand in [os.path.join(bindir, 'ffmpeg')] + sorted(
            glob.glob(os.path.join(envsdir, '*', 'bin', 'ffmpeg'))):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            _use(cand)
            return
    raise RuntimeError(
        "--save_video requires ffmpeg, which was not found on PATH, in "
        f"{bindir}, or in any env under {envsdir}. Pass --ffmpeg <path>.")


def _text(img, s, org, color, scale, thick):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0),
                thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_DUPLEX, scale, color,
                thick, cv2.LINE_AA)


def render_visualization(video_path, out_path, tracker, fps, kf_frames,
                         new_by_frame, clip_start=0, clip_end=None):
    """
    Native-FPS video of the tracked range with every active track's bbox +
    persistent id. Purely for debugging -- nothing here feeds back into
    tracking.

    clip_start / clip_end say where the range sits in the SOURCE file; the
    frame index used for track lookup and for the `frame=` stamp is the
    clip-relative one, the same index the rest of the output uses. With no
    range this is (0, None) and the whole video, unchanged.
    """
    cap = cv2.VideoCapture(video_path)
    writer = None
    h, w = tracker.height, tracker.width
    sc = max(0.4, min(h, w) / 900.0)
    th = max(1, int(round(sc * 1.2)))
    written = 0
    try:
        # grab() decodes without the colour conversion / copy, so the
        # frames before the clip cost only their decode.
        for _ in range(clip_start):
            if not cap.grab():
                raise RuntimeError('video ended while skipping to frame %d'
                                   % clip_start)
        n_frames = None if clip_end is None else clip_end - clip_start
        frame_idx = 0
        while n_frames is None or frame_idx < n_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if writer is None:
                writer = open_h264_writer(out_path, fps, frame.shape[1], frame.shape[0])

            recs = tracker.frame_tracks.get(frame_idx, {})
            masks = tracker.frame_masks.get(frame_idx, {})
            for track_id, rec in sorted(recs.items()):
                if not rec['active']:
                    continue
                etype = tracker.registry[track_id]['entity_type']
                col   = COL_HAND if etype == 'hand' else COL_OBJECT
                rle = masks.get(track_id)
                if rle is not None:
                    m = rle_decode(rle)
                    frame[m] = (0.6 * frame[m] + 0.4 * np.array(col)).astype(np.uint8)
                x1, y1, x2, y2 = [int(round(v)) for v in rec['bbox']]
                cv2.rectangle(frame, (x1, y1), (x2, y2), col,
                              max(1, int(round(2 * sc))))
                _text(frame, track_id, (x1, max(int(14 * sc), y1 - int(5 * sc))),
                      col, sc * 0.75, th)

            _text(frame, f"frame={frame_idx}", (int(8 * sc), int(22 * sc)),
                  (255, 255, 255), sc * 0.7, th)
            if frame_idx in kf_frames:
                _text(frame, "HOI KEYFRAME", (int(8 * sc), int(44 * sc)),
                      (0, 255, 255), sc * 0.7, th)
                y = int(66 * sc)
                for tid in new_by_frame.get(frame_idx, []):
                    _text(frame, f"NEW {tid}", (int(8 * sc), y),
                          (0, 255, 0), sc * 0.7, th)
                    y += int(22 * sc)

            writer.stdin.write(frame.tobytes())
            written += 1
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.stdin.close()
            rc = writer.wait()
            if rc != 0:
                raise RuntimeError(f"FFmpeg failed with exit code {rc}")
    return written


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════
def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--video_path', required=True)
    p.add_argument('--hoi_json', default=None,
                   help='HOI-DETR keyframe JSON for this video. Default: '
                        '<--hoi_dir>/<video_stem>.json')
    p.add_argument('--hoi_dir', default=None,
                   help='directory the HOI JSON is looked up in when '
                        '--hoi_json is not given (default: '
                        '<train_gt_root>/%s)' % DEFAULT_HOI_SUBDIR)
    p.add_argument('--output_dir', default=None,
                   help='default: <train_gt_root>/%s, suffixed per --match_mode '
                        '(_hungarian), --new-object-mode (_mnon / '
                        '_iou_mnon), --quality_reconst (_qr) and '
                        '--quality_reconst_iou_thr (_iou0p7) so a '
                        'non-default setting cannot overwrite the V1 '
                        'results' % DEFAULT_OUTPUT_SUBDIR)
    p.add_argument('--checkpoint', default=None,
                   help='SAM 2.1 weights (default: sam2_checkpoint of '
                        'configs/paths.yaml)')
    p.add_argument('--model_config', default=DEFAULT_CONFIG)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--hand_iou_thr', type=float, default=0.4,
                   help='HAND pool: max IoU > thr -> existing, <= thr -> new')
    p.add_argument('--object_iou_thr', type=float, default=0.5,
                   help='OBJECT pool: max IoU > thr -> existing, <= thr -> new')
    p.add_argument('--match_mode', '--match-mode', dest='match_mode',
                   choices=MATCH_MODES, default='hungarian',
                   help="how a detection is paired with an existing track. "
                        "'max_iou' = V1, per-detection argmax, not "
                        "one-to-one; 'hungarian' (default) = global one-to-one per "
                        "entity type on 1-bbox_iou, gated by the same "
                        "type-specific IoU threshold")
    p.add_argument('--quality_reconst', '--quality-reconst',
                   dest='quality_reconst', action='store_true', default=False,
                   help='enable SAM2MOT-style quality reconstruction for '
                        'pending tracks')
    p.add_argument('--quality_reconst_iou_thr', '--quality-reconst-iou-thr',
                   dest='quality_reconst_iou_thr', type=float, default=0.75,
                   help='Q-R is triggered only when matched_iou is '
                        'below this threshold (default %(default)s)')
    p.add_argument('--det_score_thr', '--det-score-thr', dest='det_score_thr',
                   type=float, default=DEFAULT_DET_SCORE_THR,
                   help='drop HOI-DETR detections scoring below this before '
                        'association; they are never compared against a SAM2 '
                        'track and never create one (default %(default)s, '
                        '0 = keep everything)')
    p.add_argument('--new-object-mode', '--new_object_mode',
                   dest='new_object_mode', choices=NEW_OBJECT_MODES,
                   default='iou_and_m_non',
                   help="NEW-track gate. 'iou' = V1 behaviour; "
                        "'m_non' = SAM2MOT-style uncovered-area gate; "
                        "'iou_and_m_non' (default) = NEW only when both agree. The "
                        "EXISTING assignment is max bbox IoU in every mode.")
    p.add_argument('--m-non-threshold', '--m_non_threshold',
                   dest='m_non_threshold', type=float, default=0.7,
                   help='m_non > thr -> the detection is NEW by the m_non '
                        'criterion (default 0.7)')
    p.add_argument('--log_m_non', action='store_true', default=False,
                   help='compute and log m_non even in --new-object-mode iou. '
                        'Diagnostics only -- it never changes a decision.')
    p.add_argument('--start_sec', type=float, default=None,
                   help='optional: track only [--start_sec, --end_sec) of the '
                        'video. No clip file is written -- only that frame '
                        'range is decoded and handed to SAM2. Output '
                        'frame_idx / timestamp_sec are relative to the range '
                        '(0 is its first frame), matching a HOI JSON produced '
                        'with the same range. Omitted: the whole video.')
    p.add_argument('--end_sec', type=float, default=None,
                   help='exclusive end of the range (see --start_sec); '
                        'clamped to the end of the video')
    p.add_argument('--save_video', action='store_true', default=False)
    p.add_argument('--export_masks', dest='export_masks', action='store_true',
                   default=True,
                   help='write the full-resolution SAM2 mask of every active '
                        'track into the output JSON as COCO RLE (default: on)')
    p.add_argument('--no_export_masks', dest='export_masks',
                   action='store_false',
                   help='omit per-frame masks from the output JSON')
    p.add_argument('--ffmpeg', default=None,
                   help='explicit ffmpeg binary for --save_video (default: '
                        'auto-discover on PATH / in a conda env)')
    return p.parse_args()


def main():
    args = parse_args()
    stem = os.path.splitext(os.path.basename(args.video_path))[0]

    if args.checkpoint is None:
        args.checkpoint = path('sam2_checkpoint')
    if args.output_dir is None:
        args.output_dir = (path('train_gt_root', DEFAULT_OUTPUT_SUBDIR)
                           + MATCH_DIR_SUFFIX[args.match_mode]
                           + MODE_DIR_SUFFIX[args.new_object_mode]
                           + qr_dir_suffix(args.quality_reconst,
                                           args.quality_reconst_iou_thr))

    # Built from the requested seconds alone, so the HOI JSON of this same
    # range is the one that gets looked up.
    sfx = clip_suffix(args.start_sec, args.end_sec)

    # HOI JSON shares the video's filename stem unless one is given
    if args.hoi_json is None:
        if args.hoi_dir is None:
            args.hoi_dir = path('train_gt_root', DEFAULT_HOI_SUBDIR)
        args.hoi_json = os.path.join(args.hoi_dir, f'{stem}{sfx}.json')
        if not os.path.isfile(args.hoi_json):
            raise FileNotFoundError(
                f"no HOI JSON for '{stem}{sfx}' at {args.hoi_json}; pass "
                f"--hoi_json explicitly or set --hoi_dir"
                + (" (a range needs the HOI JSON produced with the same "
                   "--start_sec/--end_sec)" if sfx else ""))

    os.makedirs(args.output_dir, exist_ok=True)
    out_json = os.path.join(args.output_dir, f'{stem}{sfx}_sam2_tracks.json')

    vis_path = None
    if args.save_video:
        vis_dir = os.path.join(args.output_dir, 'visualization')
        os.makedirs(vis_dir, exist_ok=True)
        vis_path = os.path.join(vis_dir, f'{stem}{sfx}_sam2_tracks.mp4')
        ensure_ffmpeg_on_path(args.ffmpeg)

    with open(args.hoi_json) as f:
        hoi = json.load(f)
    keyframes = sorted(hoi['keyframes'], key=lambda k: k['frame_idx'])

    cap = cv2.VideoCapture(args.video_path)
    native_fps  = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cv_width    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cv_height   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cv_total    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    # The only thing --start_sec/--end_sec change: which frames are decoded
    # and handed to SAM2. Everything downstream indexes that range from 0,
    # exactly as it indexes a whole video from 0.
    clip_start, clip_end, is_clip = resolve_clip_range(
        native_fps, cv_total, args.start_sec, args.end_sec)

    print("══════════════════════════════════════════════════════")
    print(f"Video            : {args.video_path}")
    print(f"HOI JSON         : {args.hoi_json}")
    print(f"Native FPS       : {native_fps}")
    print(f"Resolution       : {cv_width}x{cv_height}")
    if is_clip:
        print(f"Clip range       : {args.start_sec}s - {args.end_sec}s  ->  "
              f"source frames [{clip_start}, {clip_end}) of {cv_total}"
              f"  ({clip_end - clip_start} frames), indexed 0..{clip_end - clip_start - 1}")
    print(f"HOI json         : {os.path.abspath(args.hoi_json)}")
    print(f"Output dir       : {os.path.abspath(args.output_dir)}")
    print(f"HOI keyframes    : {len(keyframes)}")
    print(f"IoU thresholds   : hand {args.hand_iou_thr} / object "
          f"{args.object_iou_thr}  (> existing, <= new)")
    print(f"Match mode       : {args.match_mode}"
          + (f"   (cost = 1 - bbox_iou, backend {HUNGARIAN_BACKEND})"
             if args.match_mode == 'hungarian' else ''))
    print(f"Det score filter : < {args.det_score_thr} dropped before association")
    print(f"Quality reconst  : {'on' if args.quality_reconst else 'off'}"
          + (f" + matched_iou < {args.quality_reconst_iou_thr}"
             if args.quality_reconst and args.quality_reconst_iou_thr is not None else '')
          + (f"   (pending band ({QUALITY_RECONST_TAU_P}, "
             f"{QUALITY_RECONST_TAU_R}] on object_score_logits)"
             if args.quality_reconst else ''))
    if args.quality_reconst and args.match_mode != 'hungarian':
        print("[WARN] Quality Reconstruction is SAM2MOT-style and is intended for")
        print("       --match_mode hungarian.")
    print(f"NEW-object mode  : {args.new_object_mode}"
          + (f"   (m_non > {args.m_non_threshold} -> new)"
             if args.new_object_mode != 'iou' or args.log_m_non else ''))
    print(f"Mask export      : {'COCO RLE in output JSON' if args.export_masks else 'off'}")

    if args.device.startswith('cuda'):
        torch.autocast('cuda', dtype=torch.bfloat16).__enter__()
    predictor = build_sam2_video_predictor(
        args.model_config, args.checkpoint, device=args.device)

    # SAM2's load_video_frames() takes an .mp4 directly (decord backend),
    # decoding every native frame in order, so SAM frame index i == the
    # original video's frame i with no resampling and no JPEG dump.
    # Only a clip run swaps the loader. A whole-video run goes through
    # SAM2's own path untouched, so nothing about the existing results
    # depends on this file's decoder.
    with (sam2_frame_range(clip_start, clip_end) if is_clip
          else contextlib.nullcontext()):
        state = predictor.init_state(
            video_path=args.video_path,
            offload_video_to_cpu=True,
            offload_state_to_cpu=True,
        )
    num_frames = state['num_frames']
    if is_clip and num_frames != clip_end - clip_start:
        raise RuntimeError(
            f"SAM2 was given {num_frames} frames but the range is "
            f"[{clip_start}, {clip_end}) = {clip_end - clip_start} frames")
    print(f"SAM2 num_frames  : {num_frames} "
          f"(HOI json num_frames: {hoi.get('num_frames')})")
    if hoi.get('num_frames') is not None and hoi['num_frames'] != num_frames:
        print(f"[WARN] frame-count mismatch between SAM2 and the HOI JSON -- "
              f"frame indices may not line up")
    max_kf = max((k['frame_idx'] for k in keyframes), default=-1)
    if max_kf >= num_frames:
        print(f"[WARN] HOI keyframe frame_idx {max_kf} >= SAM2 num_frames {num_frames}")
    print("══════════════════════════════════════════════════════")

    tracker = HoiSam2Tracker(predictor, state,
                             args.hand_iou_thr, args.object_iou_thr,
                             store_masks=args.save_video,
                             export_masks=args.export_masks,
                             new_object_mode=args.new_object_mode,
                             m_non_thr=args.m_non_threshold,
                             log_m_non=args.log_m_non,
                             det_score_thr=args.det_score_thr,
                             match_mode=args.match_mode,
                             quality_reconst=args.quality_reconst,
                             quality_reconst_iou_thr=args.quality_reconst_iou_thr)

    kf_logs      = []
    new_by_frame = {}
    preview      = []

    for kf in keyframes:
        frame_idx = kf['frame_idx']
        if frame_idx >= num_frames:
            continue

        # 1. bring SAM2 up to *this* frame before comparing anything, so
        #    association always uses this keyframe's own predictions.
        tracker.propagate_until(frame_idx)

        # 2. decide for every detection (pools frozen pre-insertion)
        decisions, pools, kf_extra = tracker.associate_keyframe(kf)

        # 3. correct pending tracks with the box they matched. Decisions
        #    are already frozen, so this cannot change any of them; it
        #    only improves SAM2's state going forward.
        qr_logs = tracker.apply_quality_reconstruction(frame_idx, kf, decisions)

        # 4. only now create the NEW tracks
        created = []
        for dec in decisions:
            if dec['decision'] != 'new':
                continue
            det = kf['detections'][dec['detection_idx']]
            tid = tracker.create_track(frame_idx, dec['entity_type'],
                                       dec['bbox'], det)
            dec['created_track_id'] = tid
            created.append(tid)
        if created:
            new_by_frame[frame_idx] = created

        kf_log = {
            'keyframe_idx':   kf.get('keyframe_idx'),
            'frame_idx':      frame_idx,
            'timestamp_sec':  kf.get('timestamp_sec'),
            'active_hand_tracks_before':   [t for t, _ in pools['hand']],
            'active_object_tracks_before': [t for t, _ in pools['object']],
            'detections':     decisions,
            'created_track_ids': created,
            'quality_reconstructions': qr_logs,
        }
        kf_log.update(kf_extra)
        kf_logs.append(kf_log)

        if len(preview) < 5:
            preview.append((kf, decisions, pools, created))

    # 5. finish tracking to the end of the video
    tracker.propagate_until(num_frames - 1)

    # ── assemble output ──────────────────────────────────────
    frames_out = []
    n_masks_out = 0
    for frame_idx in sorted(tracker.frame_tracks):
        frame_rles = tracker.frame_masks.get(frame_idx, {})
        tracks = []
        for tid, rec in sorted(tracker.frame_tracks[frame_idx].items()):
            entry = {
                'track_id':    tid,
                'entity_type': tracker.registry[tid]['entity_type'],
                'bbox':        rec['bbox'],
                'mask_area':   rec['mask_area'],
                'active':      rec['active'],
            }
            if tracker.export_masks:
                # null wherever the track is inactive on this frame; the
                # RLE is always the exact mask the bbox/area came from.
                rle = frame_rles.get(tid)
                entry['mask'] = rle
                n_masks_out += int(rle is not None)
            tracks.append(entry)
        frames_out.append({
            'frame_idx':     frame_idx,
            'timestamp_sec': round(frame_idx / native_fps, 6),
            'tracks':        tracks,
        })

    meta = {
        'type':       'sam2_hoi_tracks_v1',
        'video_path': os.path.abspath(args.video_path),
        'hoi_json':   os.path.abspath(args.hoi_json),
        'native_fps': float(native_fps),
        'width':      tracker.width,
        'height':     tracker.height,
        'num_frames': num_frames,
        'model': {
            'name':       'SAM2.1 Hiera Large',
            'checkpoint': args.checkpoint,
            'config':     args.model_config,
            'video_input': 'mp4_direct',
        },
        'association': {
            'method':              (MODE_METHOD_NAME[args.new_object_mode]
                                    if args.match_mode == 'max_iou' else
                                    'type_separated_hungarian_one_to_one__'
                                    + args.new_object_mode + '_new_object_gate'),
            'new_object_mode':     args.new_object_mode,
            'detection_score_threshold': args.det_score_thr,
            'low_score_detections': 'dropped before association '
                                    "(decision == 'skipped_low_score')",
            'hand_iou_threshold':   args.hand_iou_thr,
            'object_iou_threshold': args.object_iou_thr,
            'm_non_threshold':     (args.m_non_threshold
                                    if tracker.need_m_non else None),
            'm_non_evaluated':     tracker.need_m_non,
            'm_non_mask_source':   ('pre-existing active same-type SAM masks, '
                                    'frozen snapshot per keyframe'
                                    if tracker.need_m_non else None),
            'existing_assignment': ('independent_max_bbox_iou_same_type'
                                    if args.match_mode == 'max_iou' else
                                    'global_one_to_one_hungarian_bbox_iou_same_type'),
            'semantic_similarity': False,
            'match_mode':          args.match_mode,
            'hungarian':           args.match_mode == 'hungarian',
            'hungarian_cost':      ('1 - bbox_iou'
                                    if args.match_mode == 'hungarian' else None),
            'hungarian_one_to_one': args.match_mode == 'hungarian',
            'hungarian_validity_gate': ('type_specific_iou_threshold'
                                        if args.match_mode == 'hungarian' else None),
            'hungarian_backend':   (HUNGARIAN_BACKEND
                                    if args.match_mode == 'hungarian' else None),
            'reanchor_existing':   bool(args.quality_reconst),
            'reanchor_policy':     ('pending_matched_high_conf_detection_only'
                                    if args.quality_reconst else 'none'),
            'reid':                False,
        },
        'quality_reconstruction': {
            'enabled':             args.quality_reconst,
            'method':              'sam2mot_style_detector_box_correction',
            'trigger_state':       'pending',
            'matched_iou_threshold': args.quality_reconst_iou_thr,
            'matched_iou_gate':    ('matched_iou < %s' % args.quality_reconst_iou_thr
                                    if args.quality_reconst_iou_thr is not None
                                    else 'none'),
            'pending_range':       '(%s, %s]' % (QUALITY_RECONST_TAU_P,
                                                 QUALITY_RECONST_TAU_R),
            'tau_r':               QUALITY_RECONST_TAU_R,
            'tau_p':               QUALITY_RECONST_TAU_P,
            'tau_s':               QUALITY_RECONST_TAU_S,
            'score_source':        'sam2 object_score_logits (per-object head)',
            'det_score_threshold': args.det_score_thr,
            'prompt_type':         'bbox',
            'preserve_sam_obj_id': True,
            'applied_after':       'association decisions frozen',
        },
        'bbox_format':          'xyxy_abs_pixel_original_frame',
        'sam_bbox_from_mask':   'tight xyxy of (mask_logits > 0.0); max side exclusive',
        'mask_export': ({
            'enabled':   True,
            'field':     'frames[].tracks[].mask',
            'format':    'coco_rle',
            'order':     'column_major (Fortran), pycocotools-compatible',
            'counts':    'ascii str -- decode with '
                         "mask_utils.decode({'size': m['size'], "
                         "'counts': m['counts'].encode('ascii')})",
            'binarization': 'mask_logits > 0.0 (same tensor mask_area/bbox come from)',
            'null_when': 'track inactive on that frame (mask_area == 0)',
            'num_masks': n_masks_out,
        } if tracker.export_masks else {'enabled': False}),
        'clip': {
            'enabled':     is_clip,
            'start_sec':   args.start_sec,
            'end_sec':     args.end_sec,
            'start_frame': clip_start,
            'end_frame':   clip_end,
            'num_frames':  clip_end - clip_start,
            'frame_index_space': 'clip_relative',
            'note': 'every frame_idx in this file is relative to the range: '
                    '0 is source frame clip.start_frame. Add start_frame to '
                    'address the original video.',
        },
        'track_registry':       tracker.registry,
        'frames':               frames_out,
        'keyframe_associations': kf_logs,
    }

    vis_frames = None
    if vis_path:
        print(f"[INFO] rendering visualization -> {vis_path}")
        vis_frames = render_visualization(
            args.video_path, vis_path, tracker, native_fps,
            {k['frame_idx'] for k in keyframes}, new_by_frame,
            clip_start=clip_start, clip_end=clip_end)
        meta['visualization'] = {'saved': True, 'path': os.path.abspath(vis_path),
                                 'fps': float(native_fps), 'num_frames': vis_frames}
    else:
        meta['visualization'] = {'saved': False}

    with open(out_json, 'w') as f:
        json.dump(meta, f)

    report(meta, tracker, keyframes, preview, native_fps,
           cv_width, cv_height, num_frames, out_json, vis_path)


# ══════════════════════════════════════════════════════════════
# Sanity-check report
# ══════════════════════════════════════════════════════════════
def report(meta, tracker, keyframes, preview, native_fps, width, height,
           num_frames, out_json, vis_path):
    n_hand_tracks = sum(1 for r in tracker.registry.values()
                        if r['entity_type'] == 'hand')
    n_obj_tracks  = len(tracker.registry) - n_hand_tracks

    det_hand = det_obj = n_exist = n_new = 0
    skip_hand = skip_obj = 0
    new_hand = new_obj = 0
    n_suppressed = 0
    agree = disagree = 0
    zero_iou_existing = 0
    exist_ious = []
    for log in meta['keyframe_associations']:
        for d in log['detections']:
            if d['entity_type'] == 'hand':
                det_hand += 1
            else:
                det_obj += 1
            if d['decision'] == 'skipped_low_score':
                if d['entity_type'] == 'hand':
                    skip_hand += 1
                else:
                    skip_obj += 1
                continue
            if d['decision'] == 'suppressed':
                n_suppressed += 1
                continue
            if d['decision'] == 'existing':
                n_exist += 1
                if d.get('matched_iou') is not None:
                    exist_ious.append(d['matched_iou'])
                if d['max_iou'] == 0.0:
                    zero_iou_existing += 1
            else:
                n_new += 1
                if d['entity_type'] == 'hand':
                    new_hand += 1
                else:
                    new_obj += 1
            if d.get('m_non_says_new') is not None:
                if d['iou_says_new'] == d['m_non_says_new']:
                    agree += 1
                else:
                    disagree += 1

    qr_all = [q for l in meta['keyframe_associations']
              for q in l.get('quality_reconstructions', [])]
    frames_with_active = sum(
        1 for fr in meta['frames'] if any(t['active'] for t in fr['tracks']))

    print()
    print("── first 5 HOI keyframes ──────────────────────────────")
    for kf, decisions, pools, created in preview:
        nh = sum(1 for d in decisions if d['entity_type'] == 'hand')
        no = len(decisions) - nh
        print(f"frame_idx={kf['frame_idx']}  dets: {nh} hand / {no} object  "
              f"| active before: {len(pools['hand'])} hand / "
              f"{len(pools['object'])} object tracks")
        for d in decisions:
            if d['decision'] == 'skipped_low_score':
                print(f"    det{d['detection_idx']} [{d['entity_type']}"
                      f"/class_id={d['class_id']}] score={d['score']:.3f}  "
                      f"SKIPPED_LOW_SCORE (not compared to any track)")
                continue
            extra = (f" -> {d['matched_track_id']}" if d['decision'] == 'existing'
                     else f" -> created {d.get('created_track_id')}")
            print(f"    det{d['detection_idx']} [{d['entity_type']}"
                  f"/class_id={d['class_id']}] max_iou={d['max_iou']:.3f}  "
                  f"{d['decision'].upper()}{extra}")
        if created:
            print(f"    new ids this keyframe: {', '.join(created)}")

    print()
    print("── summary ────────────────────────────────────────────")
    print(f"native FPS / resolution / frames : {native_fps} / "
          f"{width}x{height} / {num_frames}")
    print(f"HOI keyframes                    : {len(keyframes)}")
    print(f"persistent HAND tracks created   : {n_hand_tracks}")
    print(f"persistent OBJECT tracks created : {n_obj_tracks}")
    print(f"HOI hand detections              : {det_hand} "
          f"({skip_hand} skipped, score < {meta['association']['detection_score_threshold']})")
    print(f"HOI object detections            : {det_obj} "
          f"({skip_obj} skipped, score < {meta['association']['detection_score_threshold']})")
    print(f"detections used for association  : "
          f"{det_hand + det_obj - skip_hand - skip_obj}")
    print(f"# existing decisions             : {n_exist}")
    print(f"# new decisions                  : {n_new} "
          f"({new_hand} hand / {new_obj} object)")
    assoc = meta['association']
    print(f"Match mode                       : {assoc['match_mode']}")
    if assoc['hungarian']:
        n_valid = sum(len(l.get('hungarian_matches', []))
                      for l in meta['keyframe_associations'])
        n_unm   = sum(len(l.get('unmatched_detection_indices', []))
                      for l in meta['keyframe_associations'])
        n_utr   = sum(len(l.get('unmatched_track_ids', []))
                      for l in meta['keyframe_associations'])
        print(f"# Hungarian valid matches        : {n_valid}")
        print(f"# unmatched detections           : {n_unm}")
        print(f"# unmatched active tracks        : {n_utr}")
    print(f"# suppressed detections          : {n_suppressed} "
          f"(unmatched but m_non said not-new; no track created)")
    print(f"NEW-object mode                  : {assoc['new_object_mode']}")
    if assoc['m_non_evaluated']:
        print(f"m_non threshold                  : {assoc['m_non_threshold']}")
        print(f"iou vs m_non gate agreement      : {agree} agree / "
              f"{disagree} disagree")
    if zero_iou_existing:
        print(f"EXISTING with max_iou == 0       : {zero_iou_existing} "
              f"(m_non gate said not-new; assignment still max-IoU argmax)")
    if exist_ious:
        print(f"matched IoU for existing matches : "
              f"mean {statistics.mean(exist_ious):.4f} / "
              f"median {statistics.median(exist_ious):.4f}")
    else:
        print("matched IoU for existing matches : n/a (no existing matches)")
    qr_meta = meta.get('quality_reconstruction', {})
    print(f"Quality reconstruction           : "
          f"{'on' if qr_meta.get('enabled') else 'off'}")
    if qr_meta.get('enabled'):
        pre  = [q['pre_object_score_logit'] for q in qr_all]
        post = [q['post_object_score_logit'] for q in qr_all
                if q['post_object_score_logit'] is not None]
        tracks = sorted({q['track_id'] for q in qr_all})
        print(f"# quality reconstructions        : {len(qr_all)}")
        print(f"# unique tracks reconstructed    : {len(tracks)}")
        print(f"HAND reconstructions             : "
              f"{sum(1 for q in qr_all if q['entity_type'] == 'hand')}")
        print(f"OBJECT reconstructions           : "
              f"{sum(1 for q in qr_all if q['entity_type'] == 'object')}")
        if pre:
            print(f"pre-Q-R logit mean / median      : "
                  f"{statistics.mean(pre):.3f} / {statistics.median(pre):.3f}")
        if post:
            print(f"post-Q-R logit mean / median     : "
                  f"{statistics.mean(post):.3f} / {statistics.median(post):.3f}")
        by_frame = {}
        for l in meta['keyframe_associations']:
            n = len(l.get('quality_reconstructions', []))
            if n:
                by_frame[l['frame_idx']] = n
        shown = ', '.join(f"{f}:{n}" for f, n in sorted(by_frame.items())[:15])
        print(f"Q-R triggers by frame            : {shown}"
              + (' ...' if len(by_frame) > 15 else ''))
    print(f"native frames with active tracks : {frames_with_active} "
          f"/ {len(meta['frames'])} tracked")
    me = meta.get('mask_export', {})
    if me.get('enabled'):
        print(f"SAM masks written (COCO RLE)     : {me['num_masks']}")
    else:
        print("SAM masks written (COCO RLE)     : none (--no_export_masks)")
    print(f"output JSON                      : {out_json} "
          f"({os.path.getsize(out_json) / 1e6:.1f} MB)")
    if vis_path:
        print(f"visualization                    : {vis_path} "
              f"({os.path.getsize(vis_path) / 1e6:.1f} MB)")
    else:
        print("visualization                    : not saved")
    print("───────────────────────────────────────────────────────")


if __name__ == '__main__':
    main()
