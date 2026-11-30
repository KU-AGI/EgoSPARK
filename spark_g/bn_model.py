"""Evidence-bottleneck answering: the answering module of SPARK-G (class BN). The answer LM (Qwen3.5-2B or 9B + LoRA_A, initialised from
the grounder checkpoint as in ec_model.EC) does NOT see the full video; it reads only the evidence package, per event in time order:
  "E1 [s-e s]: <description>"  (arm 'full'; arm 'vis' omits the description)
  <clip: frames of the event interval, original timestamps>   fixed total NF=48 frames over all events (>= 2 per event, <= 8 fps, never
        more than the native frames), events beyond NF/2 truncated in time order (logged); every frame resized to longest side 448
  "E1.I1 at t s: [{"bbox_2d": [...], "label": "hand"}, ...]" + <crop still at tau>  (one per interaction, <= NC=8 in time order; union box
        of the participants +10 % each side, longest side 448; boxes relative to the crop, 0-1000)
  arm 'full' only: "Relations: E1 [s-e s] (<desc>) enables E2 [s-e s] (<desc>); ..." (causes / enables; 'none' if empty)
  "Question: ..."
Conditions: 'oracle' (own evidence), 'donor<k>' (the whole package of a matched donor question of the same list: nearest number of
events, then nearest total duration, k-th candidate; its frames come from the donor's video), 'shift<k>' (own video, every event moved
to a random interval of the same length, frames / crops / header times from the moved interval, boxes and text kept; for arm 'vis').
System prompt: sys_prompt='bn' -> SYS_BN (sys_bn(arm) for the evidence-component ablation arms), default 'a' = ib_model.SYS_A.
Frames are never written to disk or shown."""
import json, math, os, random, sys
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ec_model as EM
from stage_g import VideoMetadata, TP, MP
from src.data.video import decode, video_info, context_frames

NF, NC, MINE, MAXFPS, SIDE = 48, 8, 2, 8.0, 448
SYS_BN = ("Your task is to answer a question about an egocentric video using the evidence provided. "
          "The evidence lists the key events in time order. Each event E has its time interval in seconds, a short description and a clip of its frames. "
          "Each interaction E.I inside an event is one set of participants acting together, shown as a close-up image taken at the given time with one box per participant "
          "labeled with its role: hand (the hand that performs the manipulation), tool (an object that a hand uses to manipulate the target), "
          "target (the object manipulated directly by a hand or through a tool); boxes are relative to the close-up image (0-1000). "
          "Relations state how one event depends on an earlier one: causes (the earlier event physically produces a state or result that the later event shows) "
          "or enables (the earlier event establishes a condition, such as access, a tool in hand or an available material, that the later event requires). "
          "Base your answer on this evidence. Answer concisely.")   # option sys='bn' (the SPARK-G setting); default 'a' = EM.SYS_A
_SYS_PARTS = ("Your task is to answer a question about an egocentric video using the evidence provided. ",
              "The evidence lists the key events in time order. Each event E has its time interval in seconds, a short description and a clip of its frames. ",
              "Each interaction E.I inside an event is one set of participants acting together, shown as a close-up image taken at the given time with one box per participant "
              "labeled with its role: hand (the hand that performs the manipulation), tool (an object that a hand uses to manipulate the target), "
              "target (the object manipulated directly by a hand or through a tool); boxes are relative to the close-up image (0-1000). ",
              "Relations state how one event depends on an earlier one: causes (the earlier event physically produces a state or result that the later event shows) "
              "or enables (the earlier event establishes a condition, such as access, a tool in hand or an available material, that the later event requires). ",
              "Base your answer on this evidence. Answer concisely.")
assert ''.join(_SYS_PARTS) == SYS_BN
def sys_bn(arm):
    """the system prompt of an evidence-component arm describes only the components it receives; 'full' = SYS_BN unchanged"""
    t, e, i, r, b = _SYS_PARTS
    return t + e + ('' if arm in ('nocrop', 'evonly') else i) + ('' if arm in ('nodep', 'evonly') else r) + b
ROLES = ('hand', 'tool', 'target'); RELW = ('causes', 'enables')


def _resize(img, side=SIDE):
    h, w = img.shape[:2]; s = side / max(h, w)
    return np.asarray(Image.fromarray(img).resize((max(2, round(w * s)), max(2, round(h * s))), Image.BILINEAR))


def input_ids(r):
    """the 4 fps input frame ids of the grounding labels (token k = frames 2k, 2k+1), as src.data.video.load_video"""
    fps, n = video_info(r['video_path'])
    ms = r.get('mask_spec')
    ids = r['frame_ids'] if ms is not None else context_frames(n, fps, 4.0)
    if isinstance(ids, str): ids = json.loads(ids)
    return [int(i) for i in ids], float(fps), int(n)


def build_spec(S, desc, fi, fps, n, mode='oracle', seed=0):
    T = max(len(fi) // 2, 1); tok2f = lambda k: fi[min(2 * max(k, 0), len(fi) - 1)]
    ev = []
    for i, e in enumerate(S['events']):
        s, t = float(e['span'][0]), float(e['span'][1]); f0, f1 = max(0, int(round(s * fps))), min(n - 1, int(round(t * fps)))
        if f1 < f0: f1 = f0
        ev.append(dict(i=i, s=s, t=t, f0=f0, f1=f1, desc=desc[i] if i < len(desc) else '', acts=e['actions']))
    st = dict(events=len(ev), events_truncated=max(0, len(ev) - NF // MINE), crops_truncated=0)
    ev = ev[:NF // MINE]
    cap = lambda x: max(MINE, min(int((x['f1'] - x['f0']) / fps * MAXFPS) + 1, x['f1'] - x['f0'] + 1))
    dur = [max(x['t'] - x['s'], 1e-3) for x in ev]; tot = sum(dur) or 1.
    k = [max(MINE, min(cap(x), round(NF * d / tot))) for x, d in zip(ev, dur)]
    while sum(k) > NF and max(k) > MINE: k[k.index(max(k))] -= 1
    while sum(k) < NF and any(k[j] < cap(ev[j]) for j in range(len(k))):
        j = max((j for j in range(len(k)) if k[j] < cap(ev[j])), key=lambda j: dur[j] / k[j]); k[j] += 1
    rng = random.Random(seed)
    for x, kk in zip(ev, k):
        if mode == 'shift':   # same length, random place in the same video
            L = x['f1'] - x['f0']; a = rng.randint(0, max(n - 1 - L, 0)); off = a - x['f0']; x.update(f0=a, f1=a + L, s=a / fps, t=(a + L) / fps)
        else: off = 0
        x['ids'] = sorted({int(round(v)) for v in np.linspace(x['f0'], x['f1'], kk)}); x['off'] = off
    crops = []
    for x in ev:
        x['crops'] = []
        for ai, a in enumerate(x['acts']):
            if not a['members']: continue
            if len(crops) >= NC: st['crops_truncated'] += 1; continue
            bs = [b for _, b in a['members']]; x1, y1, x2, y2 = min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)
            w, h = x2 - x1, y2 - y1; rc = [max(0, x1 - .1 * w), max(0, y1 - .1 * h), min(1000, x2 + .1 * w), min(1000, y2 + .1 * h)]
            if rc[2] - rc[0] < 20: rc[0], rc[2] = max(0, rc[0] - 10), min(1000, rc[2] + 10)
            if rc[3] - rc[1] < 20: rc[1], rc[3] = max(0, rc[1] - 10), min(1000, rc[3] + 10)
            cw, ch = rc[2] - rc[0], rc[3] - rc[1]
            rel = [(role, [round((b[0] - rc[0]) / cw * 1000), round((b[1] - rc[1]) / ch * 1000), round((b[2] - rc[0]) / cw * 1000), round((b[3] - rc[1]) / ch * 1000)]) for role, b in a['members']]
            fid = min(max(tok2f(min(a['tau'], T - 1)) + x['off'], 0), n - 1)
            c = dict(e=x['i'], a=ai, fid=fid, t=fid / fps, rect=rc, boxes=rel); x['crops'].append(c); crops.append(c)
    st.update(n_frames=sum(len(x['ids']) for x in ev), n_crops=len(crops), events_used=len(ev))
    keep = {x['i'] for x in ev}
    rels = [(i, j, RELW[t]) for i, j, t in S['rels'] if i in keep and j in keep]
    return dict(ev=ev, rels=rels, stats=st)


_NDEC = {}
def _decode_clamped(path, want):
    """a video shorter than its header (e.g. 152 of 361 frames decodable) with evidence lying only in the missing tail: such frames
    repeat the last decodable frame (instead of raising 'no frame decoded'), the same policy as src.data.video.decode for the
    grounding input. Valid requests are unchanged."""
    try:
        return decode(path, want)
    except RuntimeError as ex:
        if 'no frame decoded' not in str(ex): raise
    if path not in _NDEC:
        import cv2
        c = cv2.VideoCapture(path); k = 0
        while c.grab(): k += 1
        c.release(); _NDEC[path] = k
    last = max(_NDEC[path] - 1, 0)
    fr = decode(path, sorted({min(f, last) for f in want}))
    m = dict(zip(sorted({min(f, last) for f in want}), fr))
    return [m[min(f, last)] for f in want]


def build_content(spec, arm, path, fps, n):
    want = sorted({f for x in spec['ev'] for f in x['ids']} | {c['fid'] for x in spec['ev'] for c in x['crops']})
    fr = dict(zip(want, _decode_clamped(path, want))) if want else {}
    content, videos, images = [{'type': 'text', 'text': 'Evidence:'}], [], []
    tag = {x['i']: x for x in spec['ev']}; num = {x['i']: k + 1 for k, x in enumerate(spec['ev'])}
    hdr = lambda x: 'E{} [{:.1f}-{:.1f} s]'.format(num[x['i']], x['s'], x['t'])
    for x in spec['ev']:
        content.append({'type': 'text', 'text': '\n' + hdr(x) + (': ' + x['desc'] if arm in ('full', 'nodep', 'nocrop', 'evonly') and x['desc'] else '')})
        frames = np.stack([_resize(fr[f]) for f in x['ids']])
        content.append({'type': 'video'}); videos.append((frames, dict(total_num_frames=n, fps=fps, frames_indices=list(x['ids']), duration=n / fps, width=frames.shape[2], height=frames.shape[1])))
        for k, c in enumerate(x['crops'] if arm not in ('nocrop', 'evonly') else []):   # arm 'nocrop' (ablation): no interaction close-ups and no role boxes
            img = fr[c['fid']]; h, w = img.shape[:2]; rc = c['rect']
            x1, y1, x2, y2 = int(math.floor(rc[0] * w / 1000)), int(math.floor(rc[1] * h / 1000)), int(math.ceil(rc[2] * w / 1000)), int(math.ceil(rc[3] * h / 1000))
            images.append(_resize(img[y1:max(y2, y1 + 2), x1:max(x2, x1 + 2)]))
            content += [{'type': 'text', 'text': '\nE{}.I{} at {:.1f} s: {}'.format(num[x['i']], k + 1, c['t'], json.dumps([{'bbox_2d': b, 'label': r} for r, b in c['boxes']]))}, {'type': 'image'}]
    if arm in ('full', 'nocrop'):   # arm 'nodep' (ablation): no dependency line
        rel = ['{} ({}) {} {} ({})'.format(hdr(tag[i]), tag[i]['desc'], t, hdr(tag[j]), tag[j]['desc']) for i, j, t in spec['rels']]
        content.append({'type': 'text', 'text': '\nRelations: ' + ('; '.join(rel) if rel else 'none')})
    return content, videos, images


class BN(EM.EC):
    def __init__(self, g1_ckpt, arm='full', sys_prompt='a', grounder_kind='g1'):
        super().__init__(g1_ckpt, use_evidence=False, grounder_kind=grounder_kind); self.arm = arm; self.cur = None; self.last = {}; self.sys = sys_bn(arm) if sys_prompt == 'bn' else EM.SYS_A

    def set_input(self, r, S, desc, mode='oracle', seed=0):
        self.cur = (r, S, desc, mode, seed)

    def batch(self, r, n, tail='', video=None):
        r0, S, desc, mode, seed = self.cur; src = r0   # evidence source (the donor for 'donor' conditions)
        fi, fps, nf = input_ids(src)
        spec = build_spec(S, desc, fi, fps, nf, 'shift' if mode == 'shift' else 'oracle', seed)
        content, videos, images = build_content(spec, self.arm, src['video_path'], fps, nf)
        content.append({'type': 'text', 'text': '\nQuestion: ' + r['question']})
        if not spec['ev']: content.insert(1, {'type': 'text', 'text': ' none'})   # a prediction without events
        txt = self.P.apply_chat_template([{'role': 'system', 'content': self.sys}, {'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + tail
        kw = dict(text=[txt], return_tensors='pt')
        if videos: kw.update(videos=[v[0] for v in videos], video_metadata=[VideoMetadata(**v[1]) for v in videos], do_sample_frames=False, size={'longest_edge': TP, 'shortest_edge': MP})
        if images: kw['images'] = images
        b = self.P(**kw); b = {k: v.to(self.dev) for k, v in b.items()}
        g = b.get('video_grid_thw'); vt = int((g[:, 0] * g[:, 1] * g[:, 2]).sum()) // 4 if g is not None else 0; it = int(b['image_grid_thw'].prod(-1).sum()) // 4 if 'image_grid_thw' in b else 0
        self.last = dict(stats=spec['stats'], visual_tokens=vt + it, n_input=int(b['input_ids'].shape[1]), src=src['question_id'], mode=mode)
        if g is None: return b, (0, 0, 0), None
        t, Hg, Wg = [int(x) for x in g[0]]
        return b, (t, Hg // 2, Wg // 2), None
