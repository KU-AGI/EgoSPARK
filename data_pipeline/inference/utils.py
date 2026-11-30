"""Helpers of the stage 2-5 scripts: video payload, vLLM requests, JSON extraction.

openai_compat.py (data_pipeline/stage3_key_events) wraps post_chat / server_up to send the same requests to the OpenAI
API for an OpenAI model."""
import json
import os
import re
import sys
import time

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # frame_reader.py next to this file
from frame_reader import FrameReader, _encode_jpeg_base64  # noqa: E402

DECODE_CHUNK = 128         # frames decoded at a time; a 167 s video is 2.3 GB as raw RGB


def interval_to_stem(interval):
    """29k-11-5-2|P1|492|1030 -> 29k-11-5-2_P1_492_1030 (the mp4 name on disk)."""
    return interval.replace('|', '_')


def video_stem(video_path):
    return os.path.splitext(os.path.basename(video_path))[0]


def video_info(video_path):
    """-> (fps, num_frames), read the same way the frames are decoded."""
    reader = FrameReader(video_path)
    try:
        if reader._vr is not None:
            return float(reader._vr.get_avg_fps()), len(reader._vr)
        return (float(reader._cap.get(reader._cv2.CAP_PROP_FPS)),
                int(reader._cap.get(reader._cv2.CAP_PROP_FRAME_COUNT)))
    finally:
        reader.close()


def context_evidence_frames(num_frames, fps, ranges, context_fps=4.0):
    """Sparse context over the whole video plus every native frame of the given ranges.

    Everything is built from native pairs (2k, 2k+1): Qwen3-VL merges every two
    consecutive frames of the sent list into one temporal patch with one timestamp, so
    sending pairs keeps each patch made of two adjacent native frames, exactly as in the
    native-frames input, instead of fusing frames that are far apart. Context takes one
    pair every 2/context_fps seconds (4 fps -> a pair every 0.5 s); each range [s, e) is
    widened to whole pairs. The union is deduplicated and sorted.
    """
    starts = {int(t) // 2 * 2 for t in np.arange(0, num_frames, 2 * fps / context_fps)}
    for s, e in ranges:
        starts.update(range(s // 2 * 2, e, 2))
    return sorted({f for p in starts for f in (p, p + 1) if f < num_frames})


def patch_timestamps(frame_ids, fps):
    """frame index -> the "<t seconds>" value vLLM shows for the patch holding that frame.

    Mirrors Qwen3VLProcessingInfo._calculate_timestamps: consecutive sent frames are
    paired (the last one repeated when the count is odd), t = mean of the pair / fps,
    and the prompt prints it with one decimal.
    """
    ids = list(frame_ids) + ([frame_ids[-1]] if len(frame_ids) % 2 else [])
    out = {}
    for i in range(0, len(ids), 2):
        t = round((ids[i] / fps + ids[i + 1] / fps) / 2, 1)
        out[ids[i]] = out[ids[i + 1]] = t
    return out


def mask_regions(img, mode, boxes):
    """img with its pixels outside ('keep') or inside ('black') the boxes set black. Boxes are
    [x_min, y_min, x_max, y_max] in [0, 1000] of the frame, widened outward to whole pixels;
    'keep' with no box blacks the whole frame."""
    w, h = img.size
    px = [(int(x0 * w // 1000), int(y0 * h // 1000), -(-int(x1 * w) // 1000), -(-int(y1 * h) // 1000))
          for x0, y0, x1, y1 in boxes]
    if mode == 'keep':
        out = Image.new('RGB', img.size)
        for x0, y0, x1, y1 in px:
            if x1 > x0 and y1 > y0:
                out.paste(img.crop((x0, y0, x1, y1)), (x0, y0))
        return out
    if mode == 'black':
        out = img.copy()
        for x0, y0, x1, y1 in px:
            if x1 > x0 and y1 > y0:
                out.paste((0, 0, 0), (x0, y0, x1, y1))
        return out
    raise ValueError('mask mode {}'.format(mode))


def draw_boxes(img, boxes):
    """img with labelled boxes drawn on it (optional box overlay of build_video). boxes: [(box, rgb, label)],
    box [x_min, y_min, x_max, y_max] in [0, 1000] of the frame; the label sits on a tag of the
    box colour above the box's top-left corner (inside it when there is no room above)."""
    out = img.copy()
    w, h = out.size
    draw = ImageDraw.Draw(out)
    lw = max(2, round(min(w, h) / 160))
    font = ImageFont.load_default(size=max(12, round(h / 24)))
    for box, rgb, label in boxes:
        x0, y0, x1, y1 = (box[0] * w / 1000, box[1] * h / 1000, box[2] * w / 1000, box[3] * h / 1000)
        draw.rectangle((x0, y0, x1, y1), outline=rgb, width=lw)
        l, t, r, b = draw.textbbox((0, 0), label, font=font)
        tw, th = r - l + 4, b - t + 4
        ty = y0 - th if y0 - th >= 0 else y0
        tx = min(max(0, x0), w - tw)
        draw.rectangle((tx, ty, tx + tw, ty + th), fill=rgb)
        dark = sum(rgb) > 382                     # black text on light tags, white on dark
        draw.text((tx + 2 - l, ty + 2 - t), label, fill=(0, 0, 0) if dark else (255, 255, 255), font=font)
    return out


def build_video(video_path, frame_ids, fps, num_frames, jpeg_quality=95, blank_frames=(), region_masks=None,
                overlays=None):
    """The given native frames, in order, as one data:video/jpeg frame sequence.

    blank_frames: native indices sent as all-black frames of the same size (optional masking
    conditions): the frame list, timestamps and token count stay those of the video.
    region_masks: {native index: (mode, boxes)}, mask_regions applied to that frame (optional
    region masking); a blank frame stays black.
    overlays: {native index: [(box, rgb, label)]}, draw_boxes on that frame (optional box
    overlay), after any mask.

    -> (video_part, media_io_kwargs)

    Nothing is resampled on either side of the request:
      - media_io_kwargs goes to vLLM's jpeg-sequence loader (VideoMediaIO.load_base64).
        num_frames=-1 reads every JPEG sent (the class default, 32, would truncate), and
        fps / frames_indices / total_num_frames / duration become the video metadata.
        frames_indices are the true native indices, so the "<t seconds>" token in front
        of every temporal patch (2 frames) stays on the video's own timeline even when
        only some frames are sent (see patch_timestamps).
      - do_sample_frames=False, here and in mm_processor_kwargs (see chat_payload), keeps
        the Qwen3-VL processor from resampling to its default 2 fps. It also bypasses the
        processor's 768-frame cap, which only applies when it samples.
    Spatially, the processor fits all the frames sent into one pixel budget
    (size.longest_edge; the server's is 402653184 px, ~192k video tokens, see
    data_pipeline/stage2_event_units/vllm_server.sh), downscaling them only when they do not fit.
    """
    blank = set(blank_frames)
    region_masks = region_masks or {}
    overlays = overlays or {}
    reader = FrameReader(video_path)
    try:
        frames_b64 = []
        for start in range(0, len(frame_ids), DECODE_CHUNK):
            ids = frame_ids[start:start + DECODE_CHUNK]
            images = reader.read(ids)
            for f, img in zip(ids, images):
                img = Image.new('RGB', img.size) if f in blank else \
                    mask_regions(img, *region_masks[f]) if f in region_masks else img
                if overlays.get(f):
                    img = draw_boxes(img, overlays[f])
                frames_b64.append(_encode_jpeg_base64(img, jpeg_quality))
    finally:
        reader.close()
    video_part = {'type': 'video_url', 'video_url': {'url': 'data:video/jpeg;base64,' + ','.join(frames_b64)}}
    media_io_kwargs = {
        'video': {
            'num_frames': -1,
            'fps': fps,
            'frames_indices': list(frame_ids),
            'total_num_frames': num_frames,
            'duration': num_frames / fps,
            'do_sample_frames': False,
        }
    }
    return video_part, media_io_kwargs


def chat_payload(system_prompt, video_part, media_io_kwargs, user_text, args):
    """Chat request with thinking off and Qwen3.6 non-thinking sampling. video_part None
    sends the text alone (question-only probes).

    args.video_max_pixels > 0 lowers the per-video pixel budget for this request only;
    0 keeps the server's (a request cannot go above it: the encoder cache is sized to it).
    """
    if video_part is None:                       # question only: a text turn, no media arguments
        payload = chat_payload(system_prompt, {}, None, user_text, args)
        payload['messages'][1]['content'] = [{'type': 'text', 'text': user_text}]
        for k in ('media_io_kwargs', 'mm_processor_kwargs'):
            del payload[k]
        return payload
    mm_processor_kwargs = {'do_sample_frames': False}
    if args.video_max_pixels > 0:
        mm_processor_kwargs['size'] = {'longest_edge': args.video_max_pixels, 'shortest_edge': 4096}
    return {
        'model': args.model,
        'messages': [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': [video_part, {'type': 'text', 'text': user_text}]},
        ],
        'temperature': args.temperature,
        'top_p': args.top_p,
        'top_k': args.top_k,
        'presence_penalty': args.presence_penalty,
        'seed': args.seed,
        'max_completion_tokens': args.max_tokens,
        'chat_template_kwargs': {'enable_thinking': False},
        'media_io_kwargs': media_io_kwargs,
        'mm_processor_kwargs': mm_processor_kwargs,
    }


def post_chat(base_url, payload, retries=2, timeout=600.):
    """-> the response body. Retries transient failures with exponential backoff."""
    for attempt in range(retries + 1):
        try:
            resp = requests.post(base_url.rstrip('/') + '/chat/completions', json=payload,
                                 timeout=timeout)
            if resp.status_code >= 400:
                raise RuntimeError('HTTP {}: {}'.format(resp.status_code, resp.text[:500]))
            return resp.json()
        except Exception:
            if attempt == retries:
                raise
            time.sleep(2 ** attempt)


def server_up(base_url, model):
    try:
        resp = requests.get(base_url.rstrip('/') + '/models', timeout=5)
        return any(m['id'] == model for m in resp.json()['data'])
    except Exception:
        return False


def extract_json(text):
    """-> (obj, note). obj is None when nothing parses; note says why, or what was recovered.

    Tolerates a code fence, think block or stray text around the JSON. When the reply is
    not valid JSON, the first complete object in it is kept instead: the long grounding
    replies sometimes close one bracket too many, which ends {"grounding": [...]} before
    "answer". An answer string left in the rest of the reply is then recovered too.
    """
    body = re.sub(r'<think>.*?</think>', '', text or '', flags=re.S).strip()
    match = re.search(r'\{.*\}', body, re.S)
    if not match:
        return None, 'no json object'
    try:
        return json.loads(match.group(0)), None
    except json.JSONDecodeError as e:
        error = 'json: {}'.format(e)
    try:
        obj, end = json.JSONDecoder().raw_decode(body[match.start():])
    except json.JSONDecodeError:
        return None, error
    if not isinstance(obj, dict):
        return None, error
    note = 'recovered the first complete object ({})'.format(error)
    if 'answer' not in obj:
        tail = re.search(r'"answer"\s*:\s*("(?:[^"\\]|\\.)*")', body[match.start() + end:])
        if tail:
            obj['answer'] = json.loads(tail.group(1))
            note += ', answer recovered from the rest'
    return obj, note


def as_answer(value):
    return value if isinstance(value, str) else ('' if value is None else str(value))
