"""
demo_video_keyframes.py
-----------------------
Standalone HOI-DETR keyframe detector for a *single* arbitrary video.

Samples keyframes at a uniform target rate (default 3.0 detections/sec)
using the same timestamp-tick logic as demo_video_eocbench.py, runs
HOI-DETR detection + interaction prediction on each sampled frame, and
writes a keyframes-only JSON to <output_dir>/<video_stem>.json.

With --save_video it additionally writes an annotated mp4 built from the
sampled keyframes *only*, played back at the sampling rate, to
<output_dir>/visualization/<video_stem>.mp4 -- so every frame you see in
it is a frame HOI-DETR actually ran on.

Purpose: generate bbox anchor candidates for the SAM 2.1 tracking stage
(track_hoi_sam2_v1.py). This script deliberately does NOT do tracking, IoU
matching, object de-duplication, or persistent track IDs -- every detection that
passes the model thresholds is preserved as-is, in the *original* video
frame index / timestamp / pixel coordinate system.

Runs inside the HOI-DETR repository: copy this file into its demo/
folder. It imports configs, helpers and predictions_io from there, and
process_frame / open_h264_writer from demo_video_eocbench.py, which must
sit in the same folder.

Differences vs demo_video_eocbench.py:
  * single video in, single JSON out (no --input_dir / --num_chunks /
    --chunk_idx / --idx_file batch machinery)
  * no full-length annotated mp4 and no skipped-frame overlay reuse
    (last_vis / last_dets); the optional visualisation is a keyframes-only
    mp4 written at --fps, so only frames actually run through the model
    appear in either output
  * inference itself (process_frame -> run_inference / call_interaction /
    find_interaction_branch / detections_record) is imported unchanged.

Example
-------
    # from the HOI-DETR repository root
    python demo/demo_video_keyframes.py \
        --video_path /path/to/video.mp4 \
        --fps 3.0 \
        --output_dir /path/to/grounding_gt/train/hoi_keyframes \
        --checkpoint /path/to/HOI-DETR/checkpoints/epoch_5.pth \
        --save_video \
        --device cuda:0

Without --output_dir / --checkpoint the defaults come from the EgoSPARK
paths config (<train_gt_root>/hoi_keyframes and hoidetr_checkpoint), found
through $EGOSPARK_REPO (the EgoSPARK repository root).
"""

import argparse
import json
import os
import shutil
import sys

import cv2
from tqdm import tqdm

from mmdet.apis               import init_detector
from mmdet.datasets.pipelines import Compose

from projects import *  # noqa: F401,F403  (registers Co-DETR custom modules)

from configs import CLASS_NAMES
from helpers import find_interaction_branch, put_text_crisp
from predictions_io import detections_record

# Reuse the *exact* per-frame inference behaviour of the EOC-Bench demo:
# run_inference -> (dets, embeds), then call_interaction over all H->F
# pairs (kept at prob > 0.6) and all F->S pairs (kept at prob > 0.92).
# Not reimplemented here so the two scripts can never drift apart.
from demo_video_eocbench import process_frame, open_h264_writer

# Interaction thresholds are hard-coded inside process_frame; mirrored
# here only so they can be recorded in the output JSON's metadata.
HF_INTERACTION_THR = 0.6
FS_INTERACTION_THR = 0.92


# ══════════════════════════════════════════════════════════════
# Visualisation overlay
# ══════════════════════════════════════════════════════════════
def ensure_ffmpeg_on_path():
    """
    open_h264_writer() spawns a bare 'ffmpeg', which is only on PATH when
    the conda env is activated. Running the script through the env's
    interpreter by absolute path would otherwise die with FileNotFoundError
    the moment the first keyframe is written, so fall back to the ffmpeg
    sitting next to sys.executable.
    """
    if shutil.which('ffmpeg'):
        return
    bindir = os.path.dirname(os.path.abspath(sys.executable))
    cand   = os.path.join(bindir, 'ffmpeg')
    if os.path.isfile(cand) and os.access(cand, os.X_OK):
        os.environ['PATH'] = bindir + os.pathsep + os.environ.get('PATH', '')
        print(f"[INFO] ffmpeg not on PATH; using {cand}")
        return
    raise RuntimeError(
        "--save_video requires ffmpeg, which was not found on PATH nor at "
        f"{cand}. Activate the conda env or install ffmpeg.")



def resolve_clip_range(native_fps, start_sec, end_sec):
    """
    Which source frames to decode. Exactly two modes:

      both omitted   -> (0, None, False): whole video, and the decoder's
                        own EOF decides where it ends. No frame count is
                        involved, because CAP_PROP_FRAME_COUNT lies on some
                        encodes and must never bound the loop.
      both given     -> (start_frame, end_frame, True) for the half-open
                        source interval [start_sec, end_sec). end_frame is
                        the clip's VIRTUAL EOF: decoding stops there even
                        though the file continues.

    Giving only one of the two is an error -- a half-specified range would
    silently mean "from here to the end" or "from the start to here", and
    the caller almost certainly meant an interval.

    track_hoi_sam2_v1.py rounds the same way; the two must agree to the
    frame or the HOI keyframe indices and the SAM2 frame indices drift
    apart, so do not change the rounding here without changing it there.
    """
    if (start_sec is None) != (end_sec is None):
        raise ValueError(
            '--start_sec and --end_sec must be given together: got '
            'start_sec=%r, end_sec=%r. Omit both for the whole video.'
            % (start_sec, end_sec))
    if start_sec is None:
        return 0, None, False
    if native_fps <= 0:
        raise RuntimeError('cannot resolve a time range: native fps is %r'
                           % native_fps)
    if start_sec < 0:
        raise ValueError('--start_sec must be >= 0, got %r' % start_sec)
    start_frame = int(round(start_sec * native_fps))
    end_frame = int(round(end_sec * native_fps))
    if end_frame <= start_frame:
        raise ValueError(
            '--start_sec/--end_sec select an empty range: %.3fs-%.3fs at '
            '%.3f fps is frames [%d, %d)'
            % (start_sec, end_sec, native_fps, start_frame, end_frame))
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


def overlay_frame_info(vis, frame_idx, timestamp_sec):
    """
    Stamp the *original* frame index and timestamp into the top-left
    corner, so a frame of the keyframes-only mp4 can always be traced
    back to its source frame in the input video.

    Drawn small, in the corner margin, with put_text_crisp's dark outline
    (no filled background box) so it never hides a detection box.
    """
    h, w = vis.shape[:2]
    sc   = max(0.4, min(h, w) / 900.0)
    th   = max(1, int(round(sc * 1.2)))
    put_text_crisp(
        vis, f"frame={frame_idx}  t={timestamp_sec:.3f}s",
        (int(8 * max(1.0, sc)), int(24 * max(1.0, sc))),
        cv2.FONT_HERSHEY_DUPLEX, sc, (255, 255, 255), th,
    )
    return vis


# ══════════════════════════════════════════════════════════════
# Keyframe sampling + detection
# ══════════════════════════════════════════════════════════════
def process_video_keyframes(video_path, model, test_pipeline,
                            interaction_branch, args, vis_path=None):
    """
    Decode `video_path` frame by frame, run HOI-DETR on the frames that
    land on a 1/target_fps-second tick, and return the output dict.

    With --start_sec/--end_sec the decoder skips to the start of the range
    and treats the end of the range as EOF; no cropped file is written.
    The range is then RE-INDEXED FROM ZERO -- its first frame is frame_idx
    0 at timestamp_sec 0.0 -- so every index and timestamp in the returned
    dict is clip-relative and the output is exactly what this interval
    would have produced had it been cropped into its own video. Add
    clip.start_frame to address the source video. Without the two options
    the whole video is decoded until the decoder's own EOF and frame 0 is
    the source's frame 0, as before.

    Sampling is timestamp-driven, not stride-driven: a frame is processed
    as soon as its own timestamp (frame_idx / native_fps, clip-relative in
    clip mode) reaches the next tick, and the tick then advances by exactly
    sample_interval. The first tick is 0.0 in both modes, so a clip is
    sampled from its own t=0. This
    keeps ~target_fps detections/second regardless of whether the video is
    15, 29.97, 30 or 59.94 fps, with no compounding rounding drift (a
    rounded stride such as round(29.97 / 3) = 10 would run at 2.997 fps
    and slip a full frame roughly every 3 seconds).

    If `vis_path` is given, each annotated keyframe (process_frame's own
    `vis`, unmodified apart from the frame/timestamp stamp) is appended to
    an H.264 mp4 written at args.fps -- keyframes only, no source frames
    in between, so the mp4's frame count equals len(keyframes).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # Metadata / reporting only. CAP_PROP_FRAME_COUNT lies on some encodes,
    # so it never bounds the decode loop in either mode.
    total      = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame, end_frame, is_clip = resolve_clip_range(
        native_fps, args.start_sec, args.end_sec)
    # None in whole-video mode: the decoder's EOF is the only end.
    n_clip_frames = None if end_frame is None else end_frame - start_frame
    duration = ((n_clip_frames if is_clip else total) / native_fps
                if native_fps > 0 else 0.0)

    sample_interval  = 1.0 / args.fps if args.fps > 0 else 0.0
    next_sample_time = 0.0

    # Frames before the range are grabbed, not retrieved: grab() decodes
    # without the colour conversion / copy, and stepping through them is
    # exact, whereas CAP_PROP_POS_FRAMES seeking on an mp4 is only as
    # accurate as the backend's keyframe handling. SAM2 addresses the same
    # frames by explicit index through decord, so both scripts must land on
    # exactly the same frames.
    for skipped in range(start_frame):
        if not cap.grab():
            raise RuntimeError(
                '--start_sec is past the end of %s: the decoder hit EOF at '
                'source frame %d while skipping to frame %d (%.3f s at '
                '%.3f fps)' % (video_path, skipped, start_frame,
                               args.start_sec, native_fps))

    print("══════════════════════════════════════════════════════")
    print(f"Video path        : {video_path}")
    print(f"Native FPS        : {native_fps}")
    print(f"Total frames      : {total}  (container-declared)")
    print(f"Duration          : {duration:.3f} s")
    print(f"Resolution        : {width}x{height}")
    if is_clip:
        print(f"Clip range        : {args.start_sec}s - {args.end_sec}s  ->  "
              f"source frames [{start_frame}, {end_frame})  "
              f"({n_clip_frames} frames), re-indexed 0..{n_clip_frames - 1}")
    else:
        print(f"Clip range        : whole video (decoder EOF decides the end)")
    print(f"Target sampling   : {args.fps} FPS "
          f"(sample_interval = {sample_interval:.6f} s)")
    print(f"Expected keyframes: ~{duration * args.fps:.1f}  "
          f"(from declared duration)")
    print("══════════════════════════════════════════════════════")

    if vis_path:
        print(f"Visualization     : {vis_path} @ {args.fps} FPS "
              f"(sampled keyframes only)")
        print("══════════════════════════════════════════════════════")

    # Writer is opened lazily on the first sampled frame so its size comes
    # from the actual decoded frame rather than the container's (sometimes
    # wrong) CAP_PROP_FRAME_*. FPS is args.fps, not native_fps: the mp4
    # holds keyframes back to back, one per 1/args.fps tick.
    writer      = None
    vis_written = 0

    keyframes = []
    # Re-indexed from zero: in clip mode frame 0 is source frame
    # start_frame, so frame_idx and frame_time below are clip-relative. In
    # whole-video mode start_frame is 0 and they are the source's own.
    frame_idx = 0
    pbar = tqdm(total=n_clip_frames if n_clip_frames else None,
                desc=os.path.basename(video_path), leave=False)
    hit_eof = False
    try:
        # Clip mode stops at the clip's virtual EOF; whole-video mode has
        # no frame bound at all and runs until the decoder says stop.
        while n_clip_frames is None or frame_idx < n_clip_frames:
            ok, frame = cap.read()
            if not ok:
                hit_eof = True
                break

            frame_time = frame_idx / native_fps
            if frame_time >= next_sample_time:
                target_time = next_sample_time if sample_interval > 0 else frame_time

                # Decoded BGR frame goes straight into the pipeline
                # (LoadImageFromWebcam) -- no temp jpg, no disk round-trip,
                # no resize: bboxes come back in original-frame pixels.
                vis, dets, hf, fs = process_frame(
                    frame, model, test_pipeline, interaction_branch,
                    device=args.device, score_thr=args.score_thr,
                    nms_iou=args.nms_iou, verbose_labels=args.verbose_labels,
                )

                det_j, hf_j, fs_j = detections_record(dets, hf, fs)
                keyframes.append({
                    'keyframe_idx':    len(keyframes),
                    'frame_idx':       frame_idx,      # clip-relative in clip mode
                    'timestamp_sec':   round(frame_time, 6),
                    'target_tick_sec': round(target_time, 6),
                    'detections':      det_j,
                    'hf':              hf_j,
                    'fs':              fs_j,
                })

                if vis_path:
                    # process_frame already drew boxes / H-F / F-S links /
                    # labels; only the frame-id stamp is added here.
                    overlay_frame_info(vis, frame_idx, frame_time)
                    if writer is None:
                        vh, vw = vis.shape[:2]
                        writer = open_h264_writer(
                            out_path=vis_path, fps=args.fps,
                            width=vw, height=vh,
                        )
                    if writer.stdin is None:
                        raise RuntimeError("FFmpeg stdin is not available.")
                    writer.stdin.write(vis.tobytes())
                    vis_written += 1

                next_sample_time += sample_interval

            frame_idx += 1
            pbar.update(1)
    finally:
        pbar.close()
        cap.release()
        if writer is not None:
            if writer.stdin is not None:
                writer.stdin.close()
            rc = writer.wait()
            if rc != 0:
                raise RuntimeError(
                    f"FFmpeg H.264 encoding failed with exit code {rc}")

    # The clip's virtual EOF has to be reachable: a range that runs past the
    # real end of the file would otherwise yield a short JSON that still
    # claims to cover [start_sec, end_sec).
    if is_clip and hit_eof:
        raise RuntimeError(
            'requested clip could not be fully decoded: %s reached EOF at '
            'source frame %d, but --end_sec %.3f is source frame %d '
            '(%.3f fps). Decoded %d of the requested %d frames.'
            % (video_path, start_frame + frame_idx, args.end_sec, end_frame,
               native_fps, frame_idx, n_clip_frames))

    meta = {
        'type':       'hoi_detr_keyframes',
        'video_path': os.path.abspath(video_path),
        'native_fps': float(native_fps),
        'width':      width,
        'height':     height,
        # num_frames = frames actually decoded; the container's declared
        # count is kept alongside it since CAP_PROP_FRAME_COUNT lies on
        # some encodes.
        'num_frames':          frame_idx,
        'num_frames_reported': total,
        'duration':            round(frame_idx / native_fps, 6) if native_fps > 0 else 0.0,
        'clip': {
            'enabled':     is_clip,
            'start_sec':   args.start_sec,
            'end_sec':     args.end_sec,
            'start_frame': start_frame,
            'end_frame':   end_frame,
            'num_frames':  frame_idx,
            'frame_index_space': 'clip_relative' if is_clip else 'source_video',
            'note': ('keyframes[].frame_idx / timestamp_sec are relative to '
                     'the clip: 0 is source frame %d. Add clip.start_frame '
                     'to address the source video.' % start_frame) if is_clip
                    else 'whole video; indices are the source video\'s own',
        },
        'sampling': {
            'type':                'uniform_timestamp',
            'target_fps':          args.fps,
            'sample_interval_sec': round(sample_interval, 6),
        },
        'model': {
            'config':             args.model_config,
            'checkpoint':         args.checkpoint,
            'score_thr':          args.score_thr,
            'nms_iou':            args.nms_iou,
            'hf_interaction_thr': HF_INTERACTION_THR,
            'fs_interaction_thr': FS_INTERACTION_THR,
        },
        'class_names': list(CLASS_NAMES),
        'bbox_format': 'xyxy_abs_pixel_original_frame',
        'visualization': (
            {
                'saved':      True,
                'path':       os.path.abspath(vis_path),
                'fps':        args.fps,
                'num_frames': vis_written,
            } if vis_path else {'saved': False}
        ),
        'keyframes':   keyframes,
    }
    return meta


# ══════════════════════════════════════════════════════════════
# Sanity-check reporting
# ══════════════════════════════════════════════════════════════
def _counts(kf):
    dets = kf['detections']
    return (
        sum(1 for d in dets if d['class_id'] == 0),
        sum(1 for d in dets if d['class_id'] == 1),
        sum(1 for d in dets if d['class_id'] == 2),
        len(kf['hf']),
        len(kf['fs']),
    )


def _human_size(path):
    n = os.path.getsize(path)
    for unit in ('B', 'KB', 'MB', 'GB'):
        if n < 1024 or unit == 'GB':
            return f"{n:.1f} {unit}"
        n /= 1024.0


def report(meta, json_path=None, preview=5):
    kfs = meta['keyframes']
    expected = meta['duration'] * meta['sampling']['target_fps']
    print()
    print(f"Decoded frames           : {meta['num_frames']} "
          f"(container declared {meta['num_frames_reported']})")
    print(f"Decoded duration         : {meta['duration']:.3f} s")
    print(f"Actual sampled keyframes : {len(kfs)} "
          f"(expected ~{expected:.1f} from decoded duration)")

    print()
    print(f"── first {min(preview, len(kfs))} keyframes "
          f"─────────────────────────────────")
    print(f"{'kf':>4} {'frame':>7} {'t(s)':>9} {'tick(s)':>9} "
          f"{'#H':>3} {'#F':>3} {'#S':>3} {'#HF':>4} {'#FS':>4}")
    for kf in kfs[:preview]:
        h, f, s, nhf, nfs = _counts(kf)
        print(f"{kf['keyframe_idx']:>4} {kf['frame_idx']:>7} "
              f"{kf['timestamp_sec']:>9.3f} {kf['target_tick_sec']:>9.3f} "
              f"{h:>3} {f:>3} {s:>3} {nhf:>4} {nfs:>4}")

    tot_h = tot_f = tot_s = tot_hf = tot_fs = tot_det = 0
    for kf in kfs:
        h, f, s, nhf, nfs = _counts(kf)
        tot_h  += h
        tot_f  += f
        tot_s  += s
        tot_hf += nhf
        tot_fs += nfs
        tot_det += len(kf['detections'])

    print()
    print("── summary ────────────────────────────────────────────")
    print(f"total keyframes        : {len(kfs)}")
    print(f"total detections       : {tot_det}")
    print(f"total hands            : {tot_h}")
    print(f"total first objects    : {tot_f}")
    print(f"total second objects   : {tot_s}")
    print(f"total H-F interactions : {tot_hf}")
    print(f"total F-S interactions : {tot_fs}")

    vz = meta.get('visualization', {'saved': False})
    print()
    if json_path:
        print(f"JSON path              : {json_path} "
              f"({_human_size(json_path)})")
    if vz.get('saved'):
        match = "OK" if vz['num_frames'] == len(kfs) else "MISMATCH"
        print(f"Visualization path     : {vz['path']} "
              f"({_human_size(vz['path'])})")
        print(f"Visualization FPS      : {vz['fps']}")
        print(f"Visualization frames   : {vz['num_frames']} "
              f"vs {len(kfs)} keyframes -> {match}")
    else:
        print("Visualization          : not saved (--save_video off)")
    print("───────────────────────────────────────────────────────")


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════
def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('--video_path', required=True,
                        help='single input video')
    parser.add_argument('--output_dir',
                        default=None,
                        help='output directory; the JSON is written to '
                             '<output_dir>/<video_stem>.json and, with '
                             '--save_video, the mp4 to '
                             '<output_dir>/visualization/<video_stem>.mp4 '
                             '(default: <train_gt_root>/hoi_keyframes)')

    parser.add_argument('--model_config', default=(
        'projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco_'
        'with_relation_only_all_losses_custom.py'))
    parser.add_argument('--checkpoint', default=None,
                        help='HOI-DETR weights (default: hoidetr_checkpoint)')
    parser.add_argument('--device', default='cuda:0')

    parser.add_argument('--score_thr', type=float, default=0.3)
    parser.add_argument('--nms_iou', type=float, default=0.5)
    parser.add_argument('--verbose_labels', action='store_true', default=True)

    parser.add_argument('--fps', type=float, default=3.0,
                        help='target detections-per-second. A frame is '
                             'processed as soon as its timestamp '
                             "(frame_idx / video's native fps) reaches the "
                             'next 1/fps-second tick, so the sampling '
                             'density in real time is the same across '
                             'videos of any native fps.')

    parser.add_argument('--start_sec', type=float, default=None,
                        help='optional, and only together with --end_sec: '
                             'process only the half-open source interval '
                             '[--start_sec, --end_sec). No clip file is '
                             'written -- the decoder skips to the start and '
                             'treats the end as EOF. frame_idx and '
                             'timestamp_sec are RE-INDEXED FROM ZERO at the '
                             'start of the range, so the JSON is exactly '
                             'what this interval would have produced had it '
                             'been cropped into its own video. Omit both for '
                             'the whole video.')
    parser.add_argument('--end_sec', type=float, default=None,
                        help='exclusive end of the range; required together '
                             'with --start_sec. This is the clip\'s virtual '
                             'EOF -- if the source file ends first, the run '
                             'fails rather than returning a short clip.')

    parser.add_argument('--save_video', action='store_true', default=False,
                        help='also write an annotated mp4 of the sampled '
                             'keyframes only, played back at --fps (H.264 / '
                             'yuv420p). Its frame count equals the number of '
                             'keyframes in the JSON. Default: off -- only the '
                             'JSON is written.')

    return parser.parse_args()


def egospark_path(key, *parts):
    """
    A default path from the EgoSPARK paths config (egospark_paths.py).
    This script runs from the demo/ folder of the HOI-DETR repository, so
    the EgoSPARK repository root is given by $EGOSPARK_REPO.
    """
    repo = os.environ.get('EGOSPARK_REPO')
    if not repo:
        raise SystemExit('no default for %s: pass it on the command line or '
                         'set EGOSPARK_REPO to the EgoSPARK repository root'
                         % key)
    if repo not in sys.path:
        sys.path.append(repo)
    from egospark_paths import path
    return path(key, *parts)


def main():
    args = parse_args()
    if args.output_dir is None:
        args.output_dir = egospark_path('train_gt_root', 'hoi_keyframes')
    if args.checkpoint is None:
        args.checkpoint = egospark_path('hoidetr_checkpoint')

    if not os.path.isfile(args.video_path):
        raise FileNotFoundError(args.video_path)

    # Output names are derived from the input video's filename stem:
    #   <output_dir>/<stem>.json
    #   <output_dir>/visualization/<stem>.mp4   (only with --save_video)
    stem = os.path.splitext(os.path.basename(args.video_path))[0]
    # Built from the requested seconds alone, so no decoding is needed to
    # know where the outputs go.
    sfx = clip_suffix(args.start_sec, args.end_sec)
    os.makedirs(args.output_dir, exist_ok=True)
    output_json = os.path.join(args.output_dir, f'{stem}{sfx}.json')

    vis_path = None
    if args.save_video:
        vis_dir = os.path.join(args.output_dir, 'visualization')
        os.makedirs(vis_dir, exist_ok=True)
        vis_path = os.path.join(vis_dir, f'{stem}{sfx}.mp4')
        ensure_ffmpeg_on_path()

    # Same model/pipeline setup as demo_video_eocbench.main(): pipeline[0]
    # is swapped to LoadImageFromWebcam so decoded cv2 frames can be fed
    # directly to test_pipeline with no temp file.
    model = init_detector(args.model_config, args.checkpoint, device=args.device)
    model.eval()
    cfg = model.cfg.copy()
    cfg.data.test.pipeline[0].type = 'LoadImageFromWebcam'
    test_pipeline      = Compose(cfg.data.test.pipeline)
    interaction_branch = find_interaction_branch(model.query_head)
    print(f"[INFO] Interaction MLP input dim: "
          f"{interaction_branch.mlp[0].in_features}")

    meta = process_video_keyframes(
        args.video_path, model, test_pipeline, interaction_branch, args,
        vis_path=vis_path)

    with open(output_json, 'w') as f:
        json.dump(meta, f)

    report(meta, json_path=output_json)


if __name__ == '__main__':
    main()
