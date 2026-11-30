"""GPT (gpt-6.1-sol) zero-shot run under the Table 3 zero-shot protocol, through the OpenAI Batch API (Responses endpoint).
Same as the open-source MLLMs: system prompt 'e2e_v3j_json', user text 'Question: ...', the e2e JSON schema (structured output), the same input
frames (src.data.video.load_video at context_fps 4: a pair of native frames every 0.5 s, the same frame ids as inference.py), resized with the
same pixel budget as the Qwen3-VL video processor (video_tokens' smart_resize, total_pixels 33554432, min_pixels 4096), and the same timestamp
text per frame pair as the Qwen3-VL processor ('<{t:.1f} seconds>', t = mean time of the pair). Frames are JPEG (quality 90) images, detail 'high'.
--frames uniform4 (default; the run used for Table 3): frames evenly spaced at 4 fps (native frame round(k * fps / 4), k = 0, 1, ...;
0.25 s apart) instead of the native pairs, each with its own timestamp text '<{t:.2f} seconds>'; same pixel budget (the same frame count
per second as the pairs, so the same resolution).
--reasoning: reasoning effort sent with each request; empty (default) = no effort field, i.e. the API default (medium), as in Table 3.
The user text is the record's user_text, else USER_TEMPLATE; Table 3 used user_text 'Question: <question>' (see the eval README).
Output (collect) = inference.py format {question_id, reply, ...} jsonl for eval/scoring/g1_rescore_gemini.py.
Key: environment variable OPENAI_API_KEY (never printed).
  python gpt_e2e_batch.py build   <questions json> <work dir> [--n N] [--max_mb 180]     -> work/req_XXX.jsonl (one request per question)
  python gpt_e2e_batch.py count   <work dir> [--n 20]                                      -> exact input tokens of sample requests (free endpoint)
  python gpt_e2e_batch.py submit  <work dir>                                               -> uploads + creates one batch per shard (batches.json)
  python gpt_e2e_batch.py status  <work dir>
  python gpt_e2e_batch.py collect <work dir> <out jsonl>"""
import argparse, base64, io, json, math, os, sys, time
import requests

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')))  # repo root (src/)
from egospark_paths import REPO  # noqa: E402
API = 'https://api.openai.com/v1'
SCHEMA = os.path.join(REPO, 'eval', 'prompts', 'e2e_schema.json')


def key():
    if os.environ.get('OPENAI_API_KEY'):
        return os.environ['OPENAI_API_KEY'].strip()
    raise SystemExit('no OPENAI_API_KEY')


def H():
    return {'Authorization': 'Bearer ' + key()}


def resize_hw(n, height, width, total_pixels=33554432, min_pixels=4096, factor=32, temporal=2):
    h, w = round(height / factor) * factor, round(width / factor) * factor
    t = math.ceil(n / temporal) * temporal
    if t * h * w > total_pixels:
        beta = math.sqrt(n * height * width / total_pixels)
        h, w = max(factor, math.floor(height / beta / factor) * factor), max(factor, math.floor(width / beta / factor) * factor)
    elif t * h * w < min_pixels:
        beta = math.sqrt(min_pixels / (n * height * width))
        h, w = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return h, w


def request_body(q, a):
    from PIL import Image
    from src.data.video import load_video
    from src.data.prompts import SYSTEM_PROMPTS, USER_TEMPLATE
    if a.frames == 'uniform4':
        from src.data.video import video_info, decode
        fps, nf = video_info(q['video_path'])
        ids = sorted({min(nf - 1, int(round(k * fps / 4.0))) for k in range(int(math.floor((nf - 1) / fps * 4.0)) + 1)})
        frames = decode(q['video_path'], ids); h0, w0 = frames[0].shape[:2]
        h, w = resize_hw(len(frames), h0, w0)
        content = []
        for k, f in enumerate(frames):
            content.append({'type': 'input_text', 'text': '<%.2f seconds>' % (ids[k] / fps)})
            buf = io.BytesIO(); Image.fromarray(f).resize((w, h), Image.BICUBIC).save(buf, 'JPEG', quality=90)
            content.append({'type': 'input_image', 'detail': 'high', 'image_url': 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()})
        text = USER_TEMPLATE.format(question=q['question']) if q.get('user_text') is None else q['user_text']
        content.append({'type': 'input_text', 'text': text})
        body = {'model': a.model, 'instructions': SYSTEM_PROMPTS['e2e_v3j_json'], 'input': [{'role': 'user', 'content': content}],
                'max_output_tokens': a.max_tokens, 'text': {'format': {'type': 'json_schema', 'name': 'evidence_answer', 'schema': json.load(open(SCHEMA)), 'strict': False}}}
        if a.reasoning:
            body['reasoning'] = {'effort': a.reasoning}
        return body, dict(n_frames=len(frames), h=h, w=w, first=ids[:3], last=ids[-1], fps=fps)
    frames, meta = load_video({'video_path': q['video_path'], 'mask_mode': None}, 4.0)
    ids, fps = meta['frames_indices'], meta['fps']
    h, w = resize_hw(len(frames), meta['height'], meta['width'])
    content = []
    for i in range(0, len(frames), 2):
        pair = list(range(i, min(i + 2, len(frames))))
        t = sum(ids[k] / fps for k in pair) / len(pair)
        content.append({'type': 'input_text', 'text': '<%.1f seconds>' % t})
        for k in pair:
            buf = io.BytesIO(); Image.fromarray(frames[k]).resize((w, h), Image.BICUBIC).save(buf, 'JPEG', quality=90)
            content.append({'type': 'input_image', 'detail': 'high', 'image_url': 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()})
    text = USER_TEMPLATE.format(question=q['question']) if q.get('user_text') is None else q['user_text']
    content.append({'type': 'input_text', 'text': text})
    body = {'model': a.model, 'instructions': SYSTEM_PROMPTS['e2e_v3j_json'], 'input': [{'role': 'user', 'content': content}],
            'max_output_tokens': a.max_tokens, 'text': {'format': {'type': 'json_schema', 'name': 'evidence_answer', 'schema': json.load(open(SCHEMA)), 'strict': False}}}
    if a.reasoning:
        body['reasoning'] = {'effort': a.reasoning}
    return body, dict(n_frames=len(frames), h=h, w=w)


def build(a):
    Q = json.load(open(a.questions)); Q = Q[:a.n] if a.n else Q
    os.makedirs(a.work, exist_ok=True); meta = {}
    shard, size, fo = 0, 0, None
    for i, q in enumerate(Q):
        body, m = request_body(q, a); line = json.dumps({'custom_id': q['question_id'], 'method': 'POST', 'url': '/v1/responses', 'body': body}) + '\n'
        if fo is None or size + len(line) > a.max_mb * 1e6:
            if fo: fo.close(); shard += 1
            fo = open(os.path.join(a.work, 'req_%03d.jsonl' % shard), 'w'); size = 0
        fo.write(line); size += len(line); meta[q['question_id']] = dict(m, shard=shard)
        if i % 50 == 0: print(i, q['question_id'], m, 'shard', shard, flush=True)
    fo.close(); json.dump(dict(model=a.model, frames=a.frames, reasoning=a.reasoning, max_tokens=a.max_tokens, n=len(Q), shards=shard + 1, per_q=meta), open(os.path.join(a.work, 'build.json'), 'w'))
    print('built', len(Q), 'requests in', shard + 1, 'shards')


def count(a):
    import glob, random
    lines = [l for f in sorted(glob.glob(os.path.join(a.work, 'req_*.jsonl'))) for l in open(f)]
    random.Random(0).shuffle(lines); out = []
    for l in lines[:a.n]:
        r = json.loads(l); b = {k: r['body'][k] for k in ('model', 'instructions', 'input', 'text') if k in r['body']}
        d = requests.post(API + '/responses/input_tokens', headers=H(), json=b, timeout=300).json()
        out.append(dict(q=r['custom_id'], tokens=d.get('input_tokens'), err=d.get('error')))
        print(out[-1], flush=True)
    json.dump(out, open(os.path.join(a.work, 'count_sample.json'), 'w'), indent=1)


def submit(a):
    import glob
    B = json.load(open(os.path.join(a.work, 'batches.json'))) if os.path.exists(os.path.join(a.work, 'batches.json')) else {}
    for f in sorted(glob.glob(os.path.join(a.work, 'req_*.jsonl'))):
        k = os.path.basename(f)
        if k in B: continue
        with open(f, 'rb') as fh:
            up = requests.post(API + '/files', headers=H(), files={'file': (k, fh)}, data={'purpose': 'batch'}, timeout=3600).json()
        if 'id' not in up: print(k, 'upload failed', up); break
        b = requests.post(API + '/batches', headers=H(), json={'input_file_id': up['id'], 'endpoint': '/v1/responses', 'completion_window': '24h'}, timeout=120).json()
        if 'id' not in b: print(k, 'batch failed', b); break
        B[k] = dict(file=up['id'], batch=b['id']); json.dump(B, open(os.path.join(a.work, 'batches.json'), 'w'), indent=1); print(k, B[k], flush=True)


def status(a):
    B = json.load(open(os.path.join(a.work, 'batches.json')))
    for k, v in B.items():
        b = requests.get(API + '/batches/' + v['batch'], headers=H(), timeout=60).json(); v['status'] = b.get('status'); v['output'] = b.get('output_file_id'); v['error_file'] = b.get('error_file_id')
        print(k, b.get('status'), b.get('request_counts'), (b.get('errors') or {}).get('data', '')[:2] if b.get('errors') else '')
    json.dump(B, open(os.path.join(a.work, 'batches.json'), 'w'), indent=1)


def collect(a):
    B = json.load(open(os.path.join(a.work, 'batches.json'))); n = 0; usage = dict(input=0, output=0, reasoning=0)
    with open(a.out, 'w') as fo:
        for k, v in B.items():
            for fid in [v.get('output'), v.get('error_file')]:
                if not fid: continue
                txt = requests.get(API + '/files/%s/content' % fid, headers=H(), timeout=600).text
                for l in txt.splitlines():
                    r = json.loads(l); resp = (r.get('response') or {}).get('body') or {}
                    reply = ''.join(c.get('text', '') for o in resp.get('output', []) if o.get('type') == 'message' for c in o.get('content', []) if c.get('type') == 'output_text')
                    u = resp.get('usage') or {}
                    usage['input'] += u.get('input_tokens', 0); usage['output'] += u.get('output_tokens', 0)
                    usage['reasoning'] += (u.get('output_tokens_details') or {}).get('reasoning_tokens', 0)
                    fo.write(json.dumps(dict(question_id=r['custom_id'], reply=reply, model=resp.get('model'), status=resp.get('status'),
                                             incomplete=resp.get('incomplete_details'), usage=u, error=r.get('error'))) + '\n'); n += 1
    print('collected', n, usage)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('args', nargs='*')
    ap.add_argument('--n', type=int, default=0); ap.add_argument('--max_mb', type=float, default=180)
    ap.add_argument('--model', default='gpt-6.1-sol'); ap.add_argument('--max_tokens', type=int, default=32768); ap.add_argument('--reasoning', default=''); ap.add_argument('--frames', default='uniform4', choices=['uniform4', 'pairs'])
    a = ap.parse_args()
    if a.cmd == 'build': a.questions, a.work = a.args
    elif a.cmd == 'collect': a.work, a.out = a.args
    else: a.work = a.args[0]
    if a.cmd == 'count' and not a.n: a.n = 20
    dict(build=build, count=count, submit=submit, status=status, collect=collect)[a.cmd](a)
