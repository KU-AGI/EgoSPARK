"""Gemini 3.8 Flash / Gemini Robotics-ER 2 / Gemini 3.1 Pro on the gold-labeled evaluation questions (Table 3, proprietary rows),
through the Gemini Batch API.
Protocol: native video input through the Files API (no audio track in the evaluation clips), videoMetadata fps=4
(static video processing), mediaResolution HIGH (~258 tokens per frame), the same system prompt as the open-source MLLMs
('e2e_v3j_json'), user text 'Question: ...', the e2e JSON schema as responseJsonSchema, temperature left at the API default,
lowest available thinking level per model (Flash low, Robotics-ER 2 minimal, Pro low). Robotics-ER 2 has a 131,072-token input
limit: for a video whose 4-fps input would exceed it, fps is lowered for that question only (recorded per question).
Output (collect) = inference.py format {question_id, reply, ...} jsonl for eval/scoring/g1_rescore_gemini.py. Box order: decide and
convert with gemini_box_order.py before scoring (in the paper's runs it chose yxyx for Flash and Pro, xyxy for Robotics-ER 2).
Model ids: gemini-3.8-flash, gemini-robotics-er-2-preview, gemini-3.1-pro-preview. Key: environment variable GEMINI_API_KEY (or GOOGLE_API_KEY).
Questions json: [{question_id, question, video_path, user_text (optional)}].
  python gemini_video_batch.py upload  <questions json> <work>             -> work/files.json (video path -> file name/uri), reused by all models
  python gemini_video_batch.py pilot   <questions json> <work> <model> [--n 20]  -> work/pilot_<model>.jsonl (synchronous calls)
  python gemini_video_batch.py submit  <questions json> <work> <model>     -> work/<model>/req_*.jsonl + batches.json
  python gemini_video_batch.py status  <work> <model>
  python gemini_video_batch.py collect <work> <model> <out jsonl>"""
import argparse, json, os, sys, time, concurrent.futures as cf
import requests

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')))  # repo root (src/)
from egospark_paths import REPO  # noqa: E402
API = 'https://generativelanguage.googleapis.com'
SCHEMA = os.path.join(REPO, 'eval', 'prompts', 'e2e_schema.json')
THINK = {'gemini-3.8-flash': 'low', 'gemini-robotics-er-2-preview': 'minimal', 'gemini-3.1-pro-preview': 'low'}
IN_LIMIT = {'gemini-robotics-er-2-preview': 131072}
TOK_PER_FRAME = 258      # measured: 32,896 video tokens for 128 frames at HIGH (+ timestamps)
TEXT_MARGIN = 6000       # system prompt + question + safety margin (tokens)
MAX_OUT = 32768


def H():
    k = os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')
    if not k:
        raise SystemExit('set GEMINI_API_KEY (or GOOGLE_API_KEY)')
    return {'x-goog-api-key': k.strip()}


def duration(path):
    import cv2
    c = cv2.VideoCapture(path); n = c.get(cv2.CAP_PROP_FRAME_COUNT); f = c.get(cv2.CAP_PROP_FPS) or 30.; c.release()
    return n / f


def upload_one(path):
    size = os.path.getsize(path)
    for k in range(5):
        try:
            r = requests.post(API + '/upload/v1beta/files', headers={**H(), 'X-Goog-Upload-Protocol': 'resumable', 'X-Goog-Upload-Command': 'start',
                              'X-Goog-Upload-Header-Content-Length': str(size), 'X-Goog-Upload-Header-Content-Type': 'video/mp4', 'Content-Type': 'application/json'},
                              json={'file': {'display_name': os.path.basename(path)}}, timeout=120)
            r.raise_for_status(); url = r.headers['X-Goog-Upload-URL']
            with open(path, 'rb') as fh:
                f = requests.post(url, headers={'X-Goog-Upload-Offset': '0', 'X-Goog-Upload-Command': 'upload, finalize'}, data=fh, timeout=1800).json()['file']
            for _ in range(240):
                if f.get('state') == 'ACTIVE':
                    return dict(name=f['name'], uri=f['uri'], t=time.time())
                if f.get('state') == 'FAILED':
                    raise RuntimeError('processing failed')
                time.sleep(5); f = requests.get(API + '/v1beta/' + f['name'], headers=H(), timeout=60).json()
            raise RuntimeError('not active')
        except Exception as ex:
            err = ex; time.sleep(10 * (k + 1))
    raise RuntimeError('%s: %s' % (path, err))


def upload(a):
    Q = json.load(open(a.questions)); fp = os.path.join(a.work, 'files.json'); os.makedirs(a.work, exist_ok=True)
    F = json.load(open(fp)) if os.path.exists(fp) else {}
    todo = sorted({q['video_path'] for q in Q if q['video_path'] not in F or time.time() - F[q['video_path']]['t'] > 40 * 3600})
    print('to upload', len(todo), flush=True)
    with cf.ThreadPoolExecutor(8) as ex:
        for i, (p, r) in enumerate(zip(todo, ex.map(upload_one, todo))):
            F[p] = dict(r, dur=duration(p))
            if i % 50 == 0:
                json.dump(F, open(fp, 'w')); print(i, len(todo), flush=True)
    json.dump(F, open(fp, 'w')); print('uploaded', len(F))


def request(q, F, model):
    from src.data.prompts import SYSTEM_PROMPTS
    f = F[q['video_path']]; fps = 4.0
    if model in IN_LIMIT:
        cap = (IN_LIMIT[model] - TEXT_MARGIN) / TOK_PER_FRAME / max(f['dur'], 1e-3)
        fps = min(4.0, float('%.2f' % (cap - 0.005)))
    text = q.get('user_text') or 'Question: ' + q['question']
    req = {'systemInstruction': {'parts': [{'text': SYSTEM_PROMPTS['e2e_v3j_json']}]},
           'contents': [{'role': 'user', 'parts': [{'fileData': {'mimeType': 'video/mp4', 'fileUri': f['uri']}, 'videoMetadata': {'fps': fps}}, {'text': text}]}],
           'generationConfig': {'mediaResolution': 'MEDIA_RESOLUTION_HIGH', 'maxOutputTokens': MAX_OUT, 'responseMimeType': 'application/json',
                                'responseJsonSchema': json.load(open(SCHEMA)), 'thinkingConfig': {'thinkingLevel': THINK[model]}}}
    return req, fps


def parse(d):
    c = (d.get('candidates') or [{}])[0]
    reply = ''.join(p.get('text', '') for p in (c.get('content') or {}).get('parts', []) if not p.get('thought'))
    return dict(reply=reply, finish_reason=c.get('finishReason'), usage=d.get('usageMetadata'), model_version=d.get('modelVersion'))


def pilot(a):
    Q = json.load(open(a.questions))[:a.n]; F = json.load(open(os.path.join(a.work, 'files.json'))); out = os.path.join(a.work, 'pilot_%s.jsonl' % a.model)

    def one(q):
        req, fps = request(q, F, a.model); t0 = time.time()
        for k in range(4):
            r = requests.post(API + '/v1beta/models/%s:generateContent' % a.model, headers=H(), json=req, timeout=1800)
            if r.status_code in (429, 500, 503) and k < 3:
                time.sleep(20 * (k + 1)); continue
            break
        d = r.json(); rec = dict(question_id=q['question_id'], model=a.model, fps=fps, sec=round(time.time() - t0, 1))
        rec.update(parse(d) if 'error' not in d else dict(reply='', error=str(d['error'])[:300]))
        return rec
    with cf.ThreadPoolExecutor(10) as ex, open(out, 'w') as fo:
        for rec in ex.map(one, Q):
            fo.write(json.dumps(rec) + '\n'); print(rec['question_id'], rec.get('finish_reason'), rec.get('error', ''), rec.get('usage'), flush=True)


def submit(a):
    Q = json.load(open(a.questions)); F = json.load(open(os.path.join(a.work, 'files.json'))); W = os.path.join(a.work, a.model); os.makedirs(W, exist_ok=True)
    meta = {}
    with open(W + '/req_000.jsonl', 'w') as fo:
        for q in Q:
            req, fps = request(q, F, a.model); meta[q['question_id']] = fps
            fo.write(json.dumps({'key': q['question_id'], 'request': req}) + '\n')
    json.dump(dict(model=a.model, thinking=THINK[a.model], fps=meta, n=len(Q)), open(W + '/build.json', 'w'))
    p = W + '/req_000.jsonl'; size = os.path.getsize(p)
    r = requests.post(API + '/upload/v1beta/files', headers={**H(), 'X-Goog-Upload-Protocol': 'resumable', 'X-Goog-Upload-Command': 'start',
                      'X-Goog-Upload-Header-Content-Length': str(size), 'X-Goog-Upload-Header-Content-Type': 'application/jsonl', 'Content-Type': 'application/json'},
                      json={'file': {'display_name': 'egospark_%s_req' % a.model}}, timeout=120)
    r.raise_for_status(); url = r.headers['X-Goog-Upload-URL']
    up = requests.post(url, headers={'X-Goog-Upload-Offset': '0', 'X-Goog-Upload-Command': 'upload, finalize'}, data=open(p, 'rb'), timeout=1800).json()['file']
    b = requests.post(API + '/v1beta/models/%s:batchGenerateContent' % a.model, headers=H(),
                      json={'batch': {'display_name': 'egospark_gold_%s' % a.model, 'input_config': {'file_name': up['name']}}}, timeout=300).json()
    json.dump(dict(input_file=up['name'], batch=b), open(W + '/batches.json', 'w'), indent=1); print(json.dumps(b)[:500])


def status(a):
    W = os.path.join(a.work, a.model); B = json.load(open(W + '/batches.json')); name = B['batch'].get('name')
    d = requests.get(API + '/v1beta/' + name, headers=H(), timeout=60).json(); B['last'] = d; json.dump(B, open(W + '/batches.json', 'w'), indent=1)
    md = d.get('metadata') or d
    print(a.model, md.get('state'), md.get('batchStats'), (d.get('error') or ''))


def collect(a):
    W = os.path.join(a.work, a.model); B = json.load(open(W + '/batches.json')); d = requests.get(API + '/v1beta/' + B['batch']['name'], headers=H(), timeout=60).json()
    md = d.get('metadata') or d; rf = ((md.get('output') or d.get('response') or {}).get('responsesFile')) or ((d.get('response') or {}).get('responsesFile'))
    txt = requests.get(API + '/download/v1beta/%s:download?alt=media' % rf, headers=H(), timeout=1800).text
    fps = json.load(open(W + '/build.json'))['fps']; n = 0; U = dict(prompt=0, out=0, thoughts=0)
    with open(a.out, 'w') as fo:
        for l in txt.splitlines():
            if not l.strip():
                continue
            r = json.loads(l); resp = r.get('response') or {}
            rec = dict(question_id=r.get('key'), model=a.model, fps=fps.get(r.get('key')))
            rec.update(parse(resp) if resp else dict(reply='', error=str(r.get('error') or r.get('status'))[:300]))
            u = rec.get('usage') or {}; U['prompt'] += u.get('promptTokenCount', 0); U['out'] += u.get('candidatesTokenCount', 0); U['thoughts'] += u.get('thoughtsTokenCount', 0)
            fo.write(json.dumps(rec) + '\n'); n += 1
    print('collected', n, U)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('args', nargs='*'); ap.add_argument('--n', type=int, default=20); a = ap.parse_args()
    if a.cmd in ('upload',):
        a.questions, a.work = a.args
    elif a.cmd in ('pilot', 'submit'):
        a.questions, a.work, a.model = a.args
    elif a.cmd == 'status':
        a.work, a.model = a.args
    elif a.cmd == 'collect':
        a.work, a.model, a.out = a.args
    dict(upload=upload, pilot=pilot, submit=submit, status=status, collect=collect)[a.cmd](a)
