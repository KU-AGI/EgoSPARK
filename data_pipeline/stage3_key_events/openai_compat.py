"""The vLLM chat requests of the grounding-GT stages, sent to the OpenAI API instead when the model is an OpenAI one
(--model gpt-..., e.g. gpt-5.4-mini). Drop-in for post_chat / server_up of data_pipeline/inference/utils.py: a vLLM
model goes through them unchanged.

What changes for an OpenAI model (to_openai):
  - the URL is the OpenAI API (whatever base_url the caller picked), with the environment variable OPENAI_API_KEY
  - vLLM-only fields are dropped: chat_template_kwargs, media_io_kwargs, mm_processor_kwargs, top_k, min_p,
    repetition_penalty, presence_penalty, seed, and top_p (with reasoning_effort set, the reasoning models take
    temperature only); max_tokens -> max_completion_tokens; reasoning_effort = OPENAI_REASONING_EFFORT ('none')
  - a video part (data:video/jpeg;base64,... with media_io_kwargs) has no OpenAI equivalent: it becomes, per temporal
    patch (every 2 sent frames, as Qwen3-VL merges them), the patch's first frame as an image after the
    "<t seconds>" text Qwen3-VL would show for it (the mean time of the pair, on the video's timeline)
    OPENAI_VIDEO_FRAMES=all (environment; default first, the above): every sent frame as an image instead, after
    "<t seconds>" with its own time (2 decimals, the trajectory text's format), so that each frame the prompt
    gives a track point for is seen; about twice the image tokens
    OPENAI_MAX_IMAGES=<n> (environment; default 0, no limit): a video part with more images than n (the API takes at
    most 500 per request) keeps every k-th of them, k = ceil(images / n), each with its own "<t seconds>" as above
    OPENAI_MAX_IMAGE_MB=<m> (environment; default 0, no limit): likewise, k raised until the kept images' JPEG bytes
    are at most m MB (the API takes at most 50 MB of images per request)
    OPENAI_USAGE_LOG=<file> (environment): one JSON line of token usage per OpenAI request
"""
import importlib.util
import json
import os
import sys
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))  # repo root
from egospark_paths import REPO  # noqa: E402
# data_pipeline/inference/utils.py by path: a plain "import utils" may find another utils (EfficientGEBD has a utils package)
_spec = importlib.util.spec_from_file_location('benchmark_inference_utils', os.path.join(REPO, 'data_pipeline', 'inference', 'utils.py'))
_iu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_iu)
_vllm_post_chat, _vllm_server_up = _iu.post_chat, _iu.server_up

OPENAI_URL = 'https://api.openai.com/v1'
OPENAI_REASONING_EFFORT = 'none'
VIDEO_FRAMES = os.environ.get('OPENAI_VIDEO_FRAMES', 'first')
if VIDEO_FRAMES not in ('first', 'all'):
    sys.exit('OPENAI_VIDEO_FRAMES must be first or all, not {!r}'.format(VIDEO_FRAMES))
MAX_IMAGES = int(os.environ.get('OPENAI_MAX_IMAGES', '0'))
MAX_IMAGE_MB = float(os.environ.get('OPENAI_MAX_IMAGE_MB', '0'))
USAGE_LOG = os.environ.get('OPENAI_USAGE_LOG', '')


def _log_usage(body, r):
    if USAGE_LOG:
        with open(USAGE_LOG, 'a') as f:
            f.write(json.dumps(dict(time=time.time(), model=r.get('model', body.get('model')), usage=r.get('usage'),
                                    images=sum(c.get('type') == 'image_url' for m in body['messages']
                                               if isinstance(m.get('content'), list) for c in m['content']))) + '\n')


def _stride(images):
    """the smallest k such that images[::k] is within OPENAI_MAX_IMAGES and OPENAI_MAX_IMAGE_MB (base64 JPEGs)"""
    k = -(-len(images) // MAX_IMAGES) if MAX_IMAGES and len(images) > MAX_IMAGES else 1
    while MAX_IMAGE_MB and k < len(images) and sum(len(x) * 3 // 4 for x in images[::k]) > MAX_IMAGE_MB * 1e6:
        k += 1
    return k
VLLM_ONLY = ('chat_template_kwargs', 'media_io_kwargs', 'mm_processor_kwargs', 'top_k', 'min_p', 'repetition_penalty',
             'presence_penalty', 'seed', 'top_p')
_headers = None


def is_openai(model):
    return str(model).startswith(('gpt-', 'o1', 'o3', 'o4'))


def openai_headers():
    global _headers
    if _headers is None:
        key = os.environ.get('OPENAI_API_KEY')
        if not key:
            sys.exit('OPENAI_API_KEY not set: export it')
        _headers = {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key}
    return _headers


def video_to_images(part, media_io_kwargs):
    """a vLLM video part -> [text "<t seconds>", image] per temporal patch (its first frame)"""
    frames = part['video_url']['url'].split(',', 1)[1].split(',') if part['video_url']['url'].startswith(
        'data:video/jpeg;base64,') else None
    if frames is None:
        raise ValueError('only data:video/jpeg;base64 video parts can be converted for the OpenAI API')
    meta = (media_io_kwargs or {}).get('video') or {}
    fps, ids = float(meta.get('fps') or 1.0), list(meta.get('frames_indices') or range(len(frames)))
    if VIDEO_FRAMES == 'all':
        k = _stride(frames)
        ids, frames = ids[::k], frames[::k]
        out = []
        for i, frame in zip(ids, frames):
            out += [{'type': 'text', 'text': '<{:.2f} seconds>'.format(i / fps)},
                    {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + frame}}]
        return out
    if len(ids) % 2:
        ids, frames = ids + ids[-1:], frames + frames[-1:]
    out, step = [], 2 * _stride(frames[::2])
    for i in range(0, len(frames), step):
        t = (ids[i] + ids[i + 1]) / 2 / fps
        out += [{'type': 'text', 'text': '<{:.1f} seconds>'.format(t)},
                {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + frames[i]}}]
    return out


def to_openai(payload):
    out = {k: v for k, v in payload.items() if k not in VLLM_ONLY and k != 'messages'}
    if 'max_tokens' in out:
        out['max_completion_tokens'] = out.pop('max_tokens')
    out['reasoning_effort'] = OPENAI_REASONING_EFFORT
    mio = payload.get('media_io_kwargs')
    msgs = []
    for m in payload['messages']:
        if isinstance(m.get('content'), list):
            content = []
            for c in m['content']:
                content += video_to_images(c, mio) if c.get('type') == 'video_url' else [c]
            m = dict(m, content=content)
        msgs.append(m)
    out['messages'] = msgs
    return out


def post_chat(base_url, payload, retries=2, timeout=600.):
    """-> the response body; an OpenAI model goes to the OpenAI API (to_openai), anything else to base_url"""
    if not is_openai(payload.get('model')):
        return _vllm_post_chat(base_url, payload, retries=retries, timeout=timeout)
    body, last = to_openai(payload), None
    for attempt in range(retries + 3):                   # 429s get a few more tries
        try:
            resp = requests.post(OPENAI_URL + '/chat/completions', headers=openai_headers(), json=body,
                                 timeout=timeout)
            if resp.status_code == 429:
                time.sleep(float(resp.headers.get('Retry-After') or 20 * (attempt + 1)))
                continue
            if resp.status_code >= 400:
                raise RuntimeError('HTTP {}: {}'.format(resp.status_code, resp.text[:500]))
            r = resp.json()
            _log_usage(body, r)
            return r
        except Exception as e:                           # noqa: BLE001
            last = e
            time.sleep(2 ** min(attempt, 5))
    raise last if last else RuntimeError('OpenAI request failed')


def server_up(base_url, model):
    """an OpenAI model is always 'up' (no local server to check)"""
    return True if is_openai(model) else _vllm_server_up(base_url, model)


class Session:
    """requests.Session look-alike for caption_segments_with_tracks.py: post(url, json=payload) goes through
    post_chat (OpenAI model -> OpenAI API) and returns a response-like object"""

    def __init__(self, session):
        self.session = session

    def post(self, url, json=None, timeout=600., **kw):
        if not is_openai((json or {}).get('model')):
            return self.session.post(url, json=json, timeout=timeout, **kw)
        try:
            return _Resp(200, post_chat(OPENAI_URL, json, retries=2, timeout=timeout))
        except Exception as e:                           # noqa: BLE001
            return _Resp(599, None, str(e))


class _Resp:
    def __init__(self, status, body, text=''):
        self.status_code, self._body, self.text = status, body, text

    def json(self):
        return self._body
