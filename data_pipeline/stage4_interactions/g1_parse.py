"""Stage 4, step 1: parse every key-unit caption of the listed questions into interactions (actions with hand / tool /
target track ids) with the prompt SYS of interaction_prompt.py (Qwen3.6-27B on a vLLM server, text only, temperature 0,
up to 3 attempts with seeds 0-2). One file per question: <out dir>/<qid>.json {qid, units: {K: {actions, ok, ids,
attempts, caption, roles, start_sec, end_sec}}}. Reruns skip finished questions.

Input: the key units of stage 3 (<key units dir>/<qid>_key_units.json, select_key_units.py). Default directory: the
config key train_key_units_dir. Environment: G1_KU = key-units file pattern with {} for the question id (e.g. the
verified key units of the evaluation split), G1_PAR = concurrent requests (default 16).

    python g1_parse.py http://localhost:8004/v1 /path/to/interaction_parse /path/to/question_ids.json [more lists ...]
"""
import json, os, re, sys, requests, importlib.util
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))  # repo root
from egospark_paths import path  # noqa: E402
URL, OUT = sys.argv[1:3]; MODEL = 'Qwen/Qwen3.6-27B'
KU = os.environ['G1_KU'] if 'G1_KU' in os.environ else os.path.join(path('train_key_units_dir'), '{}_key_units.json')
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'interaction_prompt.py')).read(); SYS = re.search(r'SYS = """(.*?)"""', src, re.S).group(1)
qs = sorted({q for f in sys.argv[3:] for q in json.load(open(f))})
def ask(u):
    H, Ta, To = u['roles'].get('hand', []), u['roles'].get('target', []), u['roles'].get('tool', [])
    ids = sorted(set(H + Ta + To) | set(re.findall(r'\b[HO]_\d+\b', u['caption'])))
    for k in range(3):
        b = requests.post(URL + '/chat/completions', json=dict(model=MODEL, temperature=0, seed=k, max_tokens=1500, messages=[dict(role='system', content=SYS), dict(role='user', content='Caption: {}\nentity_ids: {}\nrole_hints: hand {}; tool {}; target {}'.format(u['caption'], ids, H, To, Ta))], response_format=dict(type='json_object'), chat_template_kwargs=dict(enable_thinking=False)), timeout=600).json()
        try:
            A = json.loads(b['choices'][0]['message']['content'])['actions']; assert isinstance(A, list); return dict(actions=A, ok=True, ids=ids, attempts=k + 1)
        except Exception:
            pass
    return dict(actions=[], ok=False, ids=ids, attempts=3)
def one(q):
    fn = os.path.join(OUT, q + '.json')
    if os.path.exists(fn): return 0
    p = KU.format(q)   # G1_KU or <train_key_units_dir>/<qid>_key_units.json
    if not os.path.exists(p): return -1
    k = json.load(open(p)); o = dict(qid=q, units={u['id']: dict(ask(u), caption=u['caption'], roles=u['roles'], start_sec=u['start_sec'], end_sec=u['end_sec']) for u in k['key_units']})
    json.dump(o, open(fn + '.tmp', 'w'), ensure_ascii=False); os.replace(fn + '.tmp', fn); return len(o['units'])
with ThreadPoolExecutor(int(os.environ.get('G1_PAR', 16))) as ex:   # G1_PAR: concurrent requests
    n = 0
    for i, c in enumerate(ex.map(one, qs)):
        n += max(c, 0)
        if i % 200 == 0: print(i, len(qs), n, flush=True)
print('done', len(qs), n, flush=True)
