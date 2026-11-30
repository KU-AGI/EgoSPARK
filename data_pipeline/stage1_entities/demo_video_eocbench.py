"""
demo_video_eocbench.py
-----------------------
Co-DETR hand-object interaction demo, batch-run over every video in a
folder (first written for the EOC-Bench video set).

In the EgoSPARK pipeline this file provides the per-frame inference
(process_frame) and the H.264 writer (open_h264_writer) that
demo_video_keyframes.py imports. Like that script, it runs inside the
HOI-DETR repository: copy both into its demo/ folder. It imports configs,
helpers and predictions_io from there.

Same per-frame/per-video pipeline as demo_video.py, but driven by argparse
instead of module-level constants, so multiple instances can be launched
in parallel (e.g. one per GPU) and split the video list between them via
--num_chunks/--chunk_idx.

Examples
--------
From the HOI-DETR repository root. Single process, all videos:
    python demo/demo_video_eocbench.py --input_dir /path/to/videos --output_dir /path/to/output

4-way split across 4 GPUs (run once per chunk_idx, one per GPU):
    for i in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$i python demo/demo_video_eocbench.py \\
            --input_dir /path/to/videos --output_dir /path/to/output \\
            --num_chunks 4 --chunk_idx $i --device cuda:0 &
    done
    wait
"""

import argparse
import glob
import json
import math
import os
import subprocess

import cv2
from tqdm import tqdm

from mmdet.apis               import init_detector
from mmdet.datasets.pipelines import Compose

from projects import *  # noqa: F401,F403  (registers Co-DETR custom modules)

from configs import CLASS_NAMES
from helpers import (
    find_interaction_branch,
    run_inference,
    call_interaction,
    compute_style,
    draw_ui,
)
from predictions_io import detections_record


# ══════════════════════════════════════════════════════════════
# Chunking helpers
# ══════════════════════════════════════════════════════════════
def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks."""
    if not lst:
        return [[] for _ in range(n)]
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k] if k < len(chunks) else []


# ══════════════════════════════════════════════════════════════
# Per-frame HOI processing (mirrors the loop body in demo.py)
# ══════════════════════════════════════════════════════════════
def process_frame(frame, model, test_pipeline, interaction_branch,
                   device, score_thr, nms_iou, verbose_labels):
    """
    Run detection + interaction on a single BGR frame.
    Returns (annotated_frame, dets, hf_inters, fs_inters) so the caller
    can both write the visualisation and log results to JSON.

    Feeds the decoded frame straight into test_pipeline (which must start
    with LoadImageFromWebcam, see main()) instead of round-tripping it
    through a temp jpg on disk -- avoids a per-frame disk write + re-read.
    """
    try:
        dets, embeds = run_inference(
            model, test_pipeline, frame,
            device      = device,
            class_names = CLASS_NAMES,
            score_thr   = score_thr,
            nms_iou     = nms_iou,
        )
    except Exception as e:
        print(f"[WARN] inference failed on frame: {e}")
        return frame, [], [], []

    if not dets:
        return frame, [], [], []

    # Predict interactions: all H->F and F->S pairs
    hands   = [d for d in dets if d['class_id'] == 0]
    firsts  = [d for d in dets if d['class_id'] == 1]
    seconds = [d for d in dets if d['class_id'] == 2]

    hf_inters, fs_inters = [], []
    for h in hands:
        for f in firsts:
            interacts, prob = call_interaction(
                interaction_branch,
                embeds[h['query_idx']], embeds[f['query_idx']],
            )
            if interacts:
                if prob > 0.6:
                    hf_inters.append((h, f, prob))
    for f in firsts:
        for so in seconds:
            interacts, prob = call_interaction(
                interaction_branch,
                embeds[f['query_idx']], embeds[so['query_idx']],
            )
            if interacts:
                if prob > 0.92:
                    fs_inters.append((f, so, prob))

    vis   = frame.copy()
    style = compute_style(vis.shape)
    draw_ui(vis, dets, hf_inters, fs_inters, style,
            verbose_labels=verbose_labels)
    return vis, dets, hf_inters, fs_inters


def open_h264_writer(
    out_path: str,
    fps: float,
    width: int,
    height: int,
) -> subprocess.Popen:
    """Open an FFmpeg process that receives BGR frames through stdin."""

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel", "error",

        # Input: raw OpenCV BGR frames from stdin
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s:v", f"{width}x{height}",
        "-r", str(fps),
        "-i", "pipe:0",

        # Output: H.264
        "-an",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "20",

        # Make dimensions even and ensure broad playback compatibility
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p",

        "-movflags", "+faststart",
        out_path,
    ]

    return subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
    )


# ══════════════════════════════════════════════════════════════
# Per-video processing
# ══════════════════════════════════════════════════════════════
def process_video(video_path, out_path, json_path, model, test_pipeline,
                   interaction_branch, args):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] cannot open {video_path}")
        return False

    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Videos can have mixed native fps (e.g. 59.94 for NTSC clips).
    # Rather than converting --fps
    # into a single rounded integer stride (which drifts: e.g. native=30,
    # fps=4 -> round(7.5)=8 -> runs at 3.75fps, under the requested rate),
    # track elapsed real time and process a frame as soon as it reaches
    # the next 1/fps-second tick. Every tick gets a processed frame with
    # no compounding rounding error over the video's length.
    sample_interval = 1.0 / args.fps if args.fps > 0 else 0.0
    next_sample_time = 0.0

    writer = open_h264_writer(
        out_path=out_path,
        fps=fps,
        width=width,
        height=height,
    )
    # JSON accumulator: video-level meta + a list of per-frame records.
    # Only built when exporting.
    meta = None
    if args.export_json:
        meta = {
            'type':         'video',
            'video_path':   os.path.abspath(video_path),
            'fps':          float(fps),
            'width':        width,
            'height':       height,
            'num_frames':   total,
            'score_thr':    args.score_thr,
            'nms_iou':      args.nms_iou,
            'target_fps':   args.fps,
            'class_names':  list(CLASS_NAMES),
            'frames':       [],
        }

    last_vis = None
    last_dets, last_hf, last_fs = [], [], []
    pbar = tqdm(total=total, desc=os.path.basename(video_path), leave=False)
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_time = idx / fps
            if frame_time >= next_sample_time:
                vis, dets, hf, fs = process_frame(
                    frame, model, test_pipeline, interaction_branch,
                    device=args.device, score_thr=args.score_thr,
                    nms_iou=args.nms_iou, verbose_labels=args.verbose_labels,
                )
                last_vis = vis
                last_dets, last_hf, last_fs = dets, hf, fs
                processed = True
                next_sample_time += sample_interval
            else:
                # Reuse last annotated frame to keep overlays visually
                # stable on skipped frames; if none yet, write raw.
                vis = last_vis if last_vis is not None else frame
                dets, hf, fs = last_dets, last_hf, last_fs
                processed = False

            if writer.stdin is None:
                raise RuntimeError("FFmpeg stdin is not available.")

            writer.stdin.write(vis.tobytes())

            # Log this frame's results (mark whether inferred or copied
            # from the previous processed frame so consumers can tell).
            if args.export_json:
                det_j, hf_j, fs_j = detections_record(dets, hf, fs)
                meta['frames'].append({
                    'frame_idx':  idx,
                    'processed':  processed,
                    'detections': det_j,
                    'hf':         hf_j,
                    'fs':         fs_j,
                })

            idx += 1
            pbar.update(1)
    finally:
        pbar.close()
        cap.release()

        if writer.stdin is not None:
            writer.stdin.close()

        return_code = writer.wait()

        if return_code != 0:
            raise RuntimeError(
                f"FFmpeg H.264 encoding failed with exit code {return_code}"
            )
    # Write JSON alongside the mp4.
    if args.export_json:
        with open(json_path, 'w') as f:
            json.dump(meta, f)

    return True


def json_valid(path):
    if not os.path.isfile(path):
        return False
    try:
        with open(path) as f:
            json.load(f)
        return True
    except (json.JSONDecodeError, OSError):
        return False


def already_done(out_path, json_path, export_json):
    if not os.path.isfile(out_path):
        return False
    if export_json and not json_valid(json_path):
        return False
    return True


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════
def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('--input_dir', required=True,
                         help='directory of videos to process')
    parser.add_argument('--output_dir', required=True,
                         help='directory annotated mp4s + per-video jsons are written to')

    parser.add_argument('--model_config', default=(
        'projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco_'
        'with_relation_only_all_losses_custom.py'))
    parser.add_argument('--checkpoint', default='checkpoints/epoch_5.pth',
                         help='HOI-DETR weights (default: where the HOI-DETR '
                              'README downloads them, relative to its root)')
    parser.add_argument('--device', default='cuda:0')

    parser.add_argument('--score_thr', type=float, default=0.3)
    parser.add_argument('--nms_iou', type=float, default=0.5)
    parser.add_argument('--verbose_labels', action='store_true', default=True)
    parser.add_argument('--fps', type=float, default=1.0,
                         help='target detections-per-second of video; a frame '
                              "is processed as soon as its timestamp (idx / "
                              "video's own native fps) reaches the next "
                              '1/fps-second tick, so every requested tick '
                              'gets a processed frame (no stride-rounding '
                              'drift, and the same --fps means the same '
                              'real-time sampling density across videos with '
                              'different native fps). Skipped frames reuse '
                              'the last processed overlay so output '
                              'duration/native fps is preserved. Set to <= 0 '
                              'to process every frame.')
    parser.add_argument('--fourcc', default='mp4v')
    parser.add_argument('--export_json', action='store_true', default=True)

    parser.add_argument('--num_chunks', type=int, default=1,
                         help='total number of chunks for distributed processing')
    parser.add_argument('--chunk_idx', type=int, default=0,
                         help='index of the chunk to process (0-based)')

    parser.add_argument('--overwrite', action='store_true',
                         help='reprocess videos even if a valid output '
                              'mp4/json already exists (default: skip them)')

    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Collect input videos (preserve filenames on output, force .mp4)
    exts = ('*.mp4', '*.MP4', '*.mov', '*.MOV', '*.avi', '*.mkv')
    video_list = sorted(
        f for ext in exts for f in glob.glob(os.path.join(args.input_dir, ext))
    )
    if not video_list:
        print(f"[ERROR] No videos found in {args.input_dir}")
        return

    video_list = get_chunk(video_list, args.num_chunks, args.chunk_idx)
    print(f"[INFO] chunk {args.chunk_idx}/{args.num_chunks}: "
          f"{len(video_list)} video(s) from {args.input_dir}")
    print(f"[INFO] Saving to {args.output_dir}")

    if not video_list:
        print("[INFO] Nothing to do for this chunk.")
        return

    # Build model and pipeline. cfg is copied and pipeline[0] swapped to
    # LoadImageFromWebcam (mirrors mmdet.apis.inference_detector's own
    # ndarray branch) so test_pipeline reads frames straight out of
    # results['img'] instead of expecting a file to load from disk --
    # process_frame passes the decoded cv2 frame directly, with no
    # per-frame temp jpg round-trip.
    model = init_detector(args.model_config, args.checkpoint, device=args.device)
    model.eval()
    cfg = model.cfg.copy()
    cfg.data.test.pipeline[0].type = 'LoadImageFromWebcam'
    test_pipeline      = Compose(cfg.data.test.pipeline)
    interaction_branch = find_interaction_branch(model.query_head)
    print(f"[INFO] Interaction MLP input dim: "
          f"{interaction_branch.mlp[0].in_features}")

    skipped = 0
    failed = 0

    # Main loop
    for video_path in tqdm(video_list, desc=f'videos (chunk {args.chunk_idx})'):
        stem      = os.path.splitext(os.path.basename(video_path))[0]
        out_path  = os.path.join(args.output_dir, f'{stem}.mp4')
        json_path = os.path.join(args.output_dir, f'{stem}.json')

        if not args.overwrite and already_done(out_path, json_path, args.export_json):
            skipped += 1
            continue

        try:
            process_video(video_path, out_path, json_path,
                          model, test_pipeline,
                          interaction_branch, args)
        except Exception as e:
            print(f"[ERROR] {video_path}: {e}")
            failed += 1
            continue

    print(f"[INFO] Done. chunk {args.chunk_idx}/{args.num_chunks}: "
          f"{len(video_list) - skipped - failed} processed, "
          f"{skipped} skipped (already done), {failed} failed. "
          f"Results saved to {args.output_dir}")


if __name__ == '__main__':
    main()
