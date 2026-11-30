#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# data_pipeline/config.sh -- the stage settings of the automatic labelling
# pipeline, as shell variables.
#
# Nothing here runs anything. run_train_gt.py passes the same values to the
# stage scripts (HOI-DETR keyframes, SAM 2.1 tracking, GEBD boundaries,
# segment captioning); source this file to run a stage by hand with the
# settings of the benchmark:
#
#     source data_pipeline/config.sh
#
# Every path below can be preset in the environment; the defaults are
# placeholders. Every output directory hangs off BENCH_ROOT.
# ---------------------------------------------------------------------------

# ── external code / interpreters ─────────────────────────────────────────
REPO=${REPO:-/path/to/egospark}                     # this repository
HOIDETR_REPO=${HOIDETR_REPO:-/path/to/HOI-DETR}     # HOI-DETR (demo_video_keyframes.py copied into demo/)
GEBD_REPO=${GEBD_REPO:-/path/to/EfficientGEBD}      # EfficientGEBD (inference_single_video.py copied into its root)
PY_HOI=${PY_HOI:-/path/to/envs/hoi_detr/bin/python}             # env with mmdet / HOI-DETR
PY_SAM2=${PY_SAM2:-/path/to/envs/sam2/bin/python}               # env with SAM 2.1
PY_GEBD=${PY_GEBD:-/path/to/envs/efficientgebd/bin/python}      # env with EfficientGEBD
PY_CAP=${PY_CAP:-/path/to/envs/pipeline/bin/python}             # main env: torch, DINOv2, pycocotools, requests

# ── outputs ───────────────────────────────────────────────────────────────
BENCH_ROOT=${BENCH_ROOT:-/path/to/grounding_gt/train}   # pipeline output root (train_gt_root / test_gt_root)

KF_DIR=$BENCH_ROOT/hoi_keyframes
TRACK_DIR=$BENCH_ROOT/sam2_v1_hungarian_iou_mnon_qr_iou0p75
# dedup_sam2_tracks.py (v1) output; run_train_gt.py runs dedup_sam2_tracks_v2.py
# (${TRACK_DIR}_dedup_v2) and identity_fix_sam2_tracks.py (${TRACK_DIR}_dedup_v2_idfix)
# instead, with their default settings.
DEDUP_TRACK_DIR=${TRACK_DIR}_dedup
GEBD_DIR=$BENCH_ROOT/gebd
CAP_DIR=$BENCH_ROOT/segment_captions
LOG_DIR=$BENCH_ROOT/logs

# ── stage 1: HOI-DETR keyframes ───────────────────────────────────────────
HOI_FPS=3.0
HOI_SCORE_THR=0.3
HOI_NMS_IOU=0.5

# ── stage 1: SAM 2.1 tracking ─────────────────────────────────────────────
# Written out in full rather than left to the script defaults, so the
# settings stay pinned even if a default changes later.
SAM2_MATCH_MODE=hungarian
SAM2_NEW_OBJECT_MODE=iou_and_m_non
SAM2_DET_SCORE_THR=0.4
SAM2_HAND_IOU_THR=0.4
SAM2_OBJECT_IOU_THR=0.5
SAM2_M_NON_THR=0.7
SAM2_QR_IOU_THR=0.75          # --quality_reconst is always on

# ── stage 1: duplicate-track removal (dedup_sam2_tracks.py, v1) ───────────
# Per video straight after SAM 2.1, on the same GPU: it needs DINOv2 for the
# appearance half of the duplicate test. A pair is a duplicate only when it
# clears BOTH thresholds.
PY_DEDUP=$PY_CAP              # torch + DINOv2 + the caption module's helpers
DEDUP_TRAJ_IOU_THR=0.7
DEDUP_DINO_THR=0.75

# ── stage 2: EfficientGEBD boundaries ─────────────────────────────────────
GEBD_MODE=long
GEBD_CKPT=${GEBD_CKPT:-/path/to/EfficientGEBD/output/x2x3x4_csn_eff/model_best.pth}   # EfficientGEBD weights
GEBD_CONFIG=config-files/baseline.yaml
GEBD_THRESHOLD=0.5
GEBD_MAX_SAMPLE_FPS=10
GEBD_OPTS=(MODEL.BACKBONE.NAME csn
           MODEL.CAT_PREV True
           MODEL.FPN_START_IDX 1
           MODEL.HEAD_CHOICE '[3]'
           MODEL.IS_BASIC False)

# ── stage 2: segment captioning + role matching ───────────────────────────
CAP_TRACK_MODE=native_frames
# Track positions are always centre points and naming always gets its own
# per-track request; 'center' and 'split' survive only as fixed filename
# components.
CAP_TARGET_FPS=15
CAP_MAX_FRAMES=80
CAP_TIMEOUT=600
# Must mirror caption_segments_with_tracks.py's own naming rule; kept here so
# a finished video can be told from an unfinished one.
CAP_SUFFIX="_segment_captions_${CAP_TRACK_MODE}_center_split_fps${CAP_TARGET_FPS}_mf${CAP_MAX_FRAMES}"
