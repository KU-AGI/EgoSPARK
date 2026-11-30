"""Video input of the models (training and inference):
native frame pairs every 2 / context_fps seconds (4 fps: a pair every 0.5 s -> one temporal patch with one
"<t seconds>" per 0.5 s), the processor's metadata on the video's own timeline, no resampling.

Masks of the trace types, rebuilt from the sample record on the native frames sent:
  temporal          mask_hidden = [t, ...] (2 fps grid times): a frame whose time is within 0.25 s of a hidden
                    time is black
  temporal_spatial  mask_hidden = [[t, rect or [rect, ...]], ...], rect [x0, y0, x1, y1] in 0-1000 of the frame
                    (mask_trigger: one rectangle per time, mask_random: a list): the rectangles of the nearest grid
                    time (within 0.25 s) are black
"""
import math

import cv2
import numpy as np

GRID = 0.5          # the traces' grid (2 fps)


def open_capture(path):
    """cv2.VideoCapture with optional retries (env EGO_VIDEO_OPEN_RETRIES, default 0 = a single attempt), for transient
    open failures on shared network filesystems"""
    import os
    import time
    n = int(os.environ.get('EGO_VIDEO_OPEN_RETRIES', '0'))
    cap = cv2.VideoCapture(path)
    for k in range(n):
        if cap.isOpened():
            break
        cap.release()
        print('video open retry {}/{}: {}'.format(k + 1, n, path), flush=True)
        time.sleep(5 * (k + 1))
        cap = cv2.VideoCapture(path)
    return cap


def video_info(path):
    cap = open_capture(path)
    try:
        if not cap.isOpened():
            raise RuntimeError('{} not opened'.format(path))
        return float(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()


def context_frames(num_frames, fps, context_fps):
    """native frame ids of the context input: a pair of consecutive native frames every 2 / context_fps seconds"""
    starts = {int(t) // 2 * 2 for t in np.arange(0, num_frames, 2 * fps / context_fps)}
    return sorted({f for p in starts for f in (p, p + 1) if f < num_frames})


def decode(path, frame_ids, strict=False):
    """the frames (RGB uint8, H x W x 3) in one sequential pass: grab every frame, decode the wanted ones;
    a video shorter than its header says repeats its last decoded frame"""
    want, out = set(frame_ids), {}
    cap = open_capture(path)
    try:
        last = max(frame_ids)
        for i in range(last + 1):
            if not cap.grab():
                break
            if i in want:
                ok, bgr = cap.retrieve()
                if ok:
                    out[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
    if not out:
        raise RuntimeError('{}: no frame decoded'.format(path))
    if strict and set(frame_ids) - out.keys():
        raise RuntimeError('{}: missing exact input frames {}'.format(path, sorted(set(frame_ids)-out.keys())[:10]))
    frames, prev = [], None
    for f in frame_ids:
        prev = out.get(f, prev if prev is not None else next(iter(out.values())))
        frames.append(prev)
    return frames


def apply_mask(frames, frame_ids, fps, mode, hidden):
    """black frames / rectangles of a masked trace type (see the module docstring), in place"""
    if not hidden:
        return frames
    if mode == 'temporal':
        grid = {round(float(t) / GRID) for t in hidden}
        for i, f in enumerate(frame_ids):
            if round(f / fps / GRID) in grid:
                frames[i] = np.zeros_like(frames[i])
    elif mode == 'temporal_spatial':
        rects = {round(float(t) / GRID): r for t, r in hidden}
        for i, f in enumerate(frame_ids):
            r = rects.get(round(f / fps / GRID))
            if not r:
                continue
            h, w = frames[i].shape[:2]
            frames[i] = frames[i].copy()
            for x0, y0, x1, y1 in (r if isinstance(r[0], (list, tuple)) else [r]):   # one rectangle or several
                x0, y0 = int(x0 * w // 1000), int(y0 * h // 1000)
                x1, y1 = -(-int(x1 * w) // 1000), -(-int(y1 * h) // 1000)       # outward to whole pixels
                if x1 > x0 and y1 > y0:
                    frames[i][y0:y1, x0:x1] = 0
    else:
        raise ValueError('mask mode {}'.format(mode))
    return frames


def load_video(ex, context_fps):
    """-> (frames as T x H x W x 3 uint8, metadata dict for transformers' VideoMetadata)"""
    fps, num_frames = video_info(ex['video_path'])
    native = ex.get('mask_spec') is not None
    ids = ex['frame_ids'] if native else context_frames(num_frames, fps, context_fps)
    if native and (abs(fps-ex['fps']) > 1e-4 or num_frames != ex['num_frames']):
        raise ValueError('role input video timeline changed: ' + ex['video_path'])
    frames = decode(ex['video_path'], ids, strict=native)
    if native:
        spec = ex['mask_spec']
        blank = set(spec['blank_frames'])
        regions = {int(f): boxes for f, boxes in spec['regions']}
        if not (blank | regions.keys()) <= set(ids):
            raise ValueError('role mask refers to a frame outside the input')
        for i, f in enumerate(ids):
            if f in blank:
                frames[i] = np.zeros_like(frames[i])
            elif f in regions:
                h, w = frames[i].shape[:2]
                frames[i] = frames[i].copy()
                for x0, y0, x1, y1 in regions[f]:
                    a, b = math.floor(x0*w/1000), math.floor(y0*h/1000)
                    c, d = math.ceil(x1*w/1000), math.ceil(y1*h/1000)
                    frames[i][b:d, a:c] = 0
    elif ex.get('mask_mode'):
        frames = apply_mask(frames, ids, fps, ex['mask_mode'], ex['mask_hidden'])
    meta = dict(total_num_frames=num_frames, fps=fps, frames_indices=ids, duration=num_frames / fps,
                width=frames[0].shape[1], height=frames[0].shape[0])
    return np.stack(frames), meta


def video_tokens(num_frames, height, width, total_pixels, min_pixels, factor=32, temporal=2):
    """the number of video tokens the Qwen3-VL video processor gives (its smart_resize)"""
    h, w = round(height / factor) * factor, round(width / factor) * factor
    t = math.ceil(num_frames / temporal) * temporal
    if t * h * w > total_pixels:
        beta = math.sqrt(num_frames * height * width / total_pixels)
        h, w = max(factor, math.floor(height / beta / factor) * factor), max(factor, math.floor(width / beta / factor) * factor)
    elif t * h * w < min_pixels:
        beta = math.sqrt(min_pixels / (num_frames * height * width))
        h, w = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return (t // temporal) * (h // factor) * (w // factor)
