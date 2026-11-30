"""Run GEBD inference on ONE video (or one folder of extracted frames).

Runs inside the EfficientGEBD repository: copy this file into its root (it imports EfficientGEBD's
`modeling` and `utils` packages and reads config-files/ relative to it). run_train_gt.py calls it
there with --mode long (stage 2 event boundaries).

This is a standalone entry point:`train.py --test-only` runs the whole test split
through `datasets/`, this script skips the dataset/dataloader entirely and feeds a
single video to the same model. `train.py` is left untouched.

Two sampling modes:
  single (default)  one clip = INPUT.SEQUENCE_LENGTH frames uniformly sampled over the
                    whole video, i.e. exactly what validate_end_to_end() feeds for the
                    test split. Frame indices are 1-based, like datasets/dataset.py.
  long              long-video inference ported from VADTree
                    (EfficientGEBD/GEBD_split100.py + autoshot_utils.py): sample the
                    whole video at up to 10 fps, replicate-pad 25 frames on both edges,
                    slide a 100-frame window with stride 50 and keep only the central
                    [25:75] scores of each window. Frame indices are 0-based, as in
                    VADTree. Model/preprocessing/post-processing are unchanged.

Usage:
    python inference_single_video.py \
        --video /path/to/video.mp4 --mode long \
        --resume output/x2x3x4_csn_eff/model_best.pth \
        MODEL.BACKBONE.NAME 'csn' MODEL.CAT_PREV True \
        MODEL.FPN_START_IDX 1 MODEL.HEAD_CHOICE [3] MODEL.IS_BASIC False
"""
import argparse
import json
import os
import pickle
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# utils/eval.py imports the `pickle5` backport; the stdlib pickle of Python >= 3.8
# already supports protocol 5, so alias it instead of patching the original file.
sys.modules.setdefault('pickle5', pickle)

from modeling import cfg, build_model  # noqa: E402
from utils.eval import get_idx_from_score_by_threshold  # noqa: E402

IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD = [0.229, 0.224, 0.225]

# long mode constants, following VADTree autoshot_utils.get_batches()
LONG_WINDOW = 100   # frames per model input
LONG_STRIDE = 50    # window stride
LONG_PAD = 25       # replicated frames on each edge / discarded context per window
LONG_MAX_FPS = 10.  # VADTree samples at min(10, fps)
# Long-video default, checked on EgoTaskQA videos: at 0.5 every reported boundary has a
# score peak >= 0.5, the boundary density is close to the TAPOS ground-truth density and the
# peaks are well localized. TEST.THRESHOLD (0.3) stays the default of the single mode, where
# it reproduces the F1-tuned Kinetics-GEBD test setting.
LONG_THRESHOLD = 0.5


def video_stem(path):
    """File name of the video without its extension (folder name for a frame folder)."""
    return os.path.splitext(os.path.basename(os.path.normpath(path)))[0]


def build_transform(size):
    """Eval-time transform of datasets/dataset.py:GEBDDataset (no augmentation)."""
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMG_MEAN, std=IMG_STD)
    ])


def select_frame_indices_single(vlen, fps, seq_len):
    """1-based frame indices, same sampling as prepare_gebd_annotations(END_TO_END)."""
    frame_idx = np.linspace(1, vlen, seq_len, dtype=int)
    return frame_idx, frame_idx - 1  # (reported indices, 0-based decode positions)


def select_frame_indices_long(vlen, fps, max_sample_fps=LONG_MAX_FPS):
    """VADTree get_split_100frames_opencv_trans(): whole video at up to 10 fps."""
    if fps <= 0:
        raise RuntimeError('cannot sample at a fixed rate without a valid fps, pass --fps')
    sample_fps = min(max_sample_fps, fps)
    num_samples = max(int((vlen / fps) * sample_fps), 1)
    frame_idx = np.linspace(0, vlen - 1, num_samples, dtype=int)
    return frame_idx, frame_idx  # VADTree reports 0-based frame numbers


def load_frame_dir(frame_dir, index_fn, template, fps):
    """Load pre-extracted frames, i.e. the exact input GEBDDataset would build."""
    vlen = len([f for f in os.listdir(frame_dir) if not f.startswith('.')])
    if vlen == 0:
        raise RuntimeError(f'No frame found in {frame_dir}')

    frame_idx, positions = index_fn(vlen, fps)
    images = []
    for pos in positions:
        path = os.path.join(frame_dir, template.format(pos + 1))  # files are 1-based
        with open(path, 'rb') as f:
            images.append(Image.open(f).convert('RGB'))
    return images, frame_idx, fps, vlen


def load_video_decord(video_path, index_fn, fps_override=None):
    from decord import VideoReader, cpu

    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    vlen = len(vr)
    fps = float(fps_override or vr.get_avg_fps())
    if vlen == 0:
        raise RuntimeError(f'{video_path} has no decodable frame')

    frame_idx, positions = index_fn(vlen, fps)
    frames = vr.get_batch(positions.tolist()).asnumpy()  # (t, h, w, 3), RGB
    images = [Image.fromarray(frame) for frame in frames]
    return images, frame_idx, fps, vlen


def load_video_opencv(video_path, index_fn, fps_override=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f'{video_path} not successfully loaded')

    fps = float(fps_override or cap.get(cv2.CAP_PROP_FPS))
    vlen = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if vlen <= 0:  # broken metadata: count the frames by decoding once
        vlen = 0
        while cap.grab():
            vlen += 1
        cap.release()
        cap = cv2.VideoCapture(video_path)
    if vlen == 0:
        raise RuntimeError(f'{video_path} has no decodable frame')

    frame_idx, positions = index_fn(vlen, fps)

    # decode sequentially, retrieving only the sampled frames
    frames = {}
    num_consumed = 0  # frames already pulled out of the stream
    last_image = None
    for pos in sorted(set(positions.tolist())):
        while num_consumed < pos and cap.grab():
            num_consumed += 1
        success, frame = cap.read()
        if not success:
            if last_image is None:
                raise RuntimeError(f'Failed to decode frame {pos} of {video_path}')
            frames[pos] = last_image  # replicate the last valid frame
            continue
        num_consumed += 1
        last_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frames[pos] = last_image
    cap.release()

    images = [frames[pos] for pos in positions]
    return images, frame_idx, fps, vlen


def load_input(args, index_fn):
    """Return (PIL images, reported frame indices, fps, num frames of the video)."""
    if os.path.isdir(args.video):
        return load_frame_dir(args.video, index_fn, args.frame_template, args.fps or 30.0)

    if not os.path.isfile(args.video):
        raise FileNotFoundError(args.video)

    backend = args.decode_backend
    if backend == 'opencv':
        return load_video_opencv(args.video, index_fn, args.fps)
    if backend == 'decord':
        # explicitly requested: let import/decode errors propagate
        return load_video_decord(args.video, index_fn, args.fps)

    # 'auto': prefer decord, fall back to OpenCV on any import or decoding failure
    try:
        return load_video_decord(args.video, index_fn, args.fps)
    except Exception as e:
        print('WARNING: decord failed on {} ({}: {}), falling back to the OpenCV decoder'.format(
            args.video, type(e).__name__, e), flush=True)
        return load_video_opencv(args.video, index_fn, args.fps)


def build_windows(imgs, window=LONG_WINDOW, stride=LONG_STRIDE, pad=LONG_PAD):
    """VADTree autoshot_utils.get_batches(): edge padding + sliding windows.

    The first/last frame is replicated `pad` times (plus enough copies of the last one
    to make the sequence a multiple of `stride`), then windows of `window` frames are
    taken every `stride` frames. Window i therefore carries `pad` frames of context on
    each side of the `stride` frames it is responsible for.
    """
    reminder = stride - imgs.shape[0] % stride
    if reminder == stride:
        reminder = 0
    imgs = torch.cat([imgs[:1]] * pad + [imgs] + [imgs[-1:]] * (reminder + pad), dim=0)
    return [imgs[i:i + window] for i in range(0, imgs.shape[0] - stride, stride)]


@torch.no_grad()
def infer_long(model, imgs, num_samples, device, batch_size=1):
    """Score every window and keep only its central [pad:pad+stride] predictions."""
    windows = build_windows(imgs)
    scores = []
    for start in range(0, len(windows), batch_size):
        batch = torch.stack(windows[start:start + batch_size], dim=0).to(device)
        out = model({'imgs': batch})  # (b, num_heads, window)
        out = out[:, :, LONG_PAD:LONG_PAD + LONG_STRIDE]  # central predictions only
        scores.append(out.float().cpu().numpy())
    # (num_windows, num_heads, stride) -> (num_heads, num_windows * stride)
    scores = np.concatenate(scores, axis=0).transpose(1, 0, 2).reshape(scores[0].shape[1], -1)
    return scores[:, :num_samples], len(windows)


@torch.no_grad()
def main(cfg, args):
    assert cfg.INPUT.END_TO_END, 'single-video inference expects INPUT.END_TO_END True'
    assert not cfg.TEST.DYNAMIC, 'dynamic inference is not supported here, set TEST.DYNAMIC False'

    long_mode = args.mode == 'long'
    if long_mode:
        if args.num_frames is not None:
            raise ValueError('--num-frames is a single-mode option, the long mode derives the '
                             'number of sampled frames from the video length and --max-sample-fps')
        if cfg.INPUT.SEQUENCE_LENGTH != LONG_WINDOW:
            raise ValueError('the long mode slides a {}-frame window, so INPUT.SEQUENCE_LENGTH '
                             'must be {} (got {})'.format(LONG_WINDOW, LONG_WINDOW,
                                                          cfg.INPUT.SEQUENCE_LENGTH))
        index_fn = lambda vlen, fps: select_frame_indices_long(vlen, fps, args.max_sample_fps)
    else:
        # one video sample is exactly INPUT.SEQUENCE_LENGTH uniformly sampled frames,
        # same as validate_end_to_end() in train.py
        seq_len = cfg.INPUT.SEQUENCE_LENGTH
        if args.num_frames is not None and args.num_frames != seq_len:
            raise ValueError(
                '--num-frames must be {0} (INPUT.SEQUENCE_LENGTH), got {1}. The model scores exactly {0} '
                'frames per video, change INPUT.SEQUENCE_LENGTH if you really need another length.'.format(
                    seq_len, args.num_frames))
        index_fn = lambda vlen, fps: select_frame_indices_single(vlen, fps, seq_len)

    default_threshold = LONG_THRESHOLD if long_mode else cfg.TEST.THRESHOLD
    threshold = default_threshold if args.threshold is None else args.threshold

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # ------------ model ----------
    model = build_model(cfg)
    state_dict = torch.load(args.resume, map_location='cpu')
    model.load_state_dict(state_dict['model'] if 'model' in state_dict else state_dict)
    print('Loaded from {}, Epoch: {}'.format(args.resume, state_dict.get('epoch', -1)), flush=True)
    model = model.to(device)
    model.eval()

    # ------------ inputs ----------
    images, frame_indices, fps, vlen = load_input(args, index_fn)
    transform = build_transform(cfg.INPUT.RESOLUTION)
    imgs = torch.stack([transform(img) for img in images], dim=0)  # (t, c, h, w)
    num_heads = len(cfg.MODEL.HEAD_CHOICE)

    # ------------ forward ----------
    start_time = time.time()
    if long_mode:
        scores, num_windows = infer_long(model, imgs, len(frame_indices), device,
                                         batch_size=args.window_batch_size)
    else:
        num_windows = 1
        scores = model({'imgs': imgs.unsqueeze(0).to(device)})
        scores = scores[0].float().cpu().numpy()
    if device.type == 'cuda':
        torch.cuda.synchronize()
    total_time = time.time() - start_time

    assert scores.shape == (num_heads, len(frame_indices)), \
        'unexpected score shape {}'.format(scores.shape)

    # ------------ post process ----------
    base = 0 if long_mode else 1  # frame numbering of the reported indices
    duration = vlen / fps if fps else 0.
    print('Video path: {}'.format(args.video))
    print('Total frames: {}, FPS: {:.2f}, Duration: {:.2f}s'.format(vlen, fps, duration))
    if long_mode:
        print('Mode: long (VADTree-style), sample fps: {:.2f}, window/stride/pad: {}/{}/{}'.format(
            min(args.max_sample_fps, fps), LONG_WINDOW, LONG_STRIDE, LONG_PAD))
    else:
        print('Mode: single')
    print('Sampled frames: {}, Windows: {}, Threshold: {}{}'.format(
        len(frame_indices), num_windows, threshold,
        '' if args.threshold is not None else ' (default, config TEST.THRESHOLD={})'.format(
            cfg.TEST.THRESHOLD)))
    print('Cost {:.3f}s for this video, {:.3f}ms/frame'.format(
        total_time, total_time * 1000 / len(frame_indices)))

    result = {
        'video': args.video,
        'mode': args.mode,
        'num_frames': vlen,
        'fps': fps,
        'duration': duration,
        'threshold': threshold,
        'frame_index_base': base,
        'num_sampled_frames': len(frame_indices),
        'num_windows': num_windows,
        'frame_idx': frame_indices.tolist(),
        'heads': {},
    }
    if long_mode:
        result['sample_fps'] = min(args.max_sample_fps, fps)
        result['window'] = LONG_WINDOW
        result['stride'] = LONG_STRIDE
        result['edge_pad'] = LONG_PAD

    for i, head in enumerate(cfg.MODEL.HEAD_CHOICE):
        det_idx, _ = get_idx_from_score_by_threshold(threshold=threshold,
                                                     seq_indices=frame_indices,
                                                     seq_scores=scores[i])
        det_idx = [int(idx) for idx in det_idx]
        det_t = [round((idx - base) / fps, 3) for idx in det_idx] if fps else []

        print('-' * 60)
        print('head_x{:d}: {} boundaries'.format(head + 1, len(det_idx)))
        print('  frame_idx: {}'.format(det_idx))
        print('  time(s)  : {}'.format(det_t))

        result['heads']['head_x{:d}'.format(head + 1)] = {
            'boundary_frame_idx': det_idx,
            'boundary_time': det_t,
            'scores': [round(float(s), 6) for s in scores[i]],
        }

        if long_mode:
            # VADTree splits the video into the segments between two boundaries
            segments, seg_start = [], base
            for idx in det_idx:
                segments.append([seg_start, idx])
                seg_start = idx
            segments.append([seg_start, vlen - 1 + base])
            result['heads']['head_x{:d}'.format(head + 1)]['segments'] = segments
            result['heads']['head_x{:d}'.format(head + 1)]['segment_time'] = [
                [round((s - base) / fps, 3), round((e - base) / fps, 3)] for s, e in segments
            ] if fps else []
            print('  segments : {} spans, seconds {}'.format(
                len(segments),
                [round((e - s) / fps, 1) for s, e in segments] if fps else []))

    out_path = args.output or os.path.join(
        args.output_dir, '{}_{}.json'.format(video_stem(args.video), args.mode))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    print('Saved results to {}'.format(out_path))

    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", type=str, default='config-files/baseline.yaml')
    parser.add_argument("--video", type=str, required=True,
                        help='path to one video file, or to one folder of extracted frames')
    parser.add_argument("--resume", type=str, required=True, help='trained checkpoint (model_best.pth)')
    parser.add_argument("--mode", type=str, default='single', choices=['single', 'long'],
                        help="'single': one INPUT.SEQUENCE_LENGTH-frame clip covering the whole video "
                             "(the test-split setting); 'long': VADTree-style sliding-window inference "
                             "for long videos (<=10 fps sampling, 100-frame window, stride 50)")
    parser.add_argument("--threshold", type=float, default=None,
                        help='boundary threshold; default {} in the long mode and TEST.THRESHOLD of the '
                             'config ({} in config-files/baseline.yaml) in the single mode'.format(
                                 LONG_THRESHOLD, 0.3))
    parser.add_argument("--num-frames", type=int, default=None,
                        help='single mode only: number of uniformly sampled frames, must equal '
                             'INPUT.SEQUENCE_LENGTH of the config (which is the default)')
    parser.add_argument("--max-sample-fps", type=float, default=LONG_MAX_FPS,
                        help='long mode only: sampling rate cap, min(this, video fps) as in VADTree')
    parser.add_argument("--window-batch-size", type=int, default=1,
                        help='long mode only: how many windows to score in one forward pass')
    parser.add_argument("--fps", type=float, default=None, help='override the fps read from the video')
    parser.add_argument("--frame-template", type=str, default='frame{:d}.jpg',
                        help='file name template, only used when --video is a frame folder')
    parser.add_argument("--decode-backend", type=str, default='auto', choices=['auto', 'decord', 'opencv'])
    parser.add_argument("--device", type=str, default='cuda')
    parser.add_argument("--output", type=str, default='',
                        help='explicit json path; by default the results go to '
                             '<output-dir>/<video name without extension>_<mode>.json')
    parser.add_argument("--output-dir", type=str, default='output/single_video',
                        help='directory of the automatically named json (ignored when --output is given)')
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)
    args = parser.parse_args()

    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    print('Args: \n{}'.format(args))
    print('Configs: \n{}'.format(cfg))

    main(cfg, args)
