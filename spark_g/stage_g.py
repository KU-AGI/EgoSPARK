"""Stage G: direct joint grounding of key events (T), interactions (S) and dependencies (R), the base of the SPARK-G grounder.
Official Qwen3.5-2B (or 9B, environment variable C2_BASE) + custom LoRA (r16, alpha 32; q/k/v/o, in_proj_qkv, in_proj_z, out_proj =
c2model.LoRALinear), vision + merger frozen, new heads: FullTraceAux (spatial + temporal, src/models/fulltrace_aux.py), S1 instant
scorer (t1_s1.Head), K=2 interaction-slot set head B3 (b3_train.SetHead, arm 'b') sharing the aux spatial head (sv, role queries) and
its box readout (b1_train.Readout), event-conditioning gate (0-init gate, random projection), event fusion, visual relation head.
The SPARK-G modules (g1_model, g2_model, g2b_model, ec_model, bn_model) build on GModel, the LM pass, the relation head and load_rows
of this module; main() below is the standalone Stage-G trainer.
Locations: backbone = $C2_BASE or <models_dir>/Qwen3.5-2B; head config = $C2_CFG or spark_g/configs/backbone_config.yaml (section aux);
training rows = $C2_DATA / $C2_S2 / $C2_FTAUX or rows/fulltrace.jsonl, rows/stage2.jsonl, ftaux/ under <sparkg_data_dir>
(configs/paths.yaml keys models_dir, sparkg_data_dir).
Pass-1 sequence: system 'sft_temporal' (events only) + video + question + GT event block teacher-forced + <|im_end|>; no grounding
or answer text. Losses per question:
  L_T  CE on the event-block tokens            (weight 1)
  L_aux aux patch (valid patches, ignore boxes) .1 + temporal relevance .05   (FullTraceAux)
  L_I  S1 BCE on event-internal patches: positive = GT t* patch, ignore = other patches of that interaction's segment, pos_weight
       min(n_neg / n_pos, 10)
  L_S  B3 at every GT t* patch: tuple Hungarian (cost: 5 L1 + 2 (1 - GIoU) over roles present (tool only if GT tool) - log o
       + presence BCE), losses box 1 / patch 8 (balanced BCE of each matched slot's map vs its GT box coverage) / objectness 6
       (all slots) / presence 2 (matched)
  L_R  relation CE on GT event pairs (class weights 1/3/1), event rep = fuse(mean video state in the interval, mean description
       state, h_Q)
  total = L_T + .1 patch + .05 temporal + w_I L_I + w_S L_S + w_R L_R; w_* fixed from a short gradient-norm probe (--auto_w)
GT boxes / instants / relations enter only as targets. Learning rates: LoRA 1e-4, aux 1e-4, new heads 3e-4.
Eval (--eval_every): (a) GT event + GT instant: B3 tuple F1@.3; (b) GT event + predicted instants (S1 NMS): S1 recall / precision
@+-1 patch and pipeline tuple F1; (c) free-run events (greedy to </evidence>) mTIoU / F1@.3 + predicted instants + B3 tuple F1;
relation macro-F1 on GT pairs + confusion.
  python stage_g.py <out dir> --qids <json> [--held <json>] [--epochs N] [--smoke]"""
import argparse, json, math, os, random, re, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy.optimize import linear_sum_assignment

ENV = os.environ.get
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))  # repo root
from egospark_paths import path, REPO  # noqa: E402
for p in (REPO, os.path.join(REPO, 'spark_g')):   # src/ package (repo root) and the SPARK-G modules
    if p not in sys.path:
        sys.path.insert(0, p)
from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402
from transformers.video_utils import VideoMetadata  # noqa: E402
from src.data.collator import prompt_text  # noqa: E402
from src.data.prompts import SYSTEM_PROMPTS  # noqa: E402
from src.data.video import load_video as _load_video, video_info  # noqa: E402


def _records(fn):
    """the records of a json list or of a jsonl file"""
    with open(fn) as f:
        c = f.read(1)
        while c.isspace():
            c = f.read(1)
        f.seek(0)
        if c == '[':
            yield from json.load(f)
        else:
            for l in f:
                if l.strip():
                    yield json.loads(l)


def read_rows(fn, only=None):
    """question rows (inference input) from a jsonl file or a json list, e.g. <test_gt_root>/test_questions.json of the data
    pipeline; only: the question ids to keep. A row without them gets user_text 'Question: <question>' (the user text of the
    training rows), gt_answer = its answer, and the fps and frame count of its video (event times are frame / fps)."""
    for r in _records(fn):
        if only is not None and r['question_id'] not in only:
            continue
        r.setdefault('user_text', 'Question: ' + r['question'])
        if 'gt_answer' not in r and 'answer' in r:
            r['gt_answer'] = r['answer']
        if 'fps' not in r:
            r['fps'], r['num_frames'] = video_info(r['video_path'])
        yield r


def read_qids(fn):
    """question ids from a json list of ids, or from the question_id of each record of a jsonl / json list
    (e.g. the Hugging Face eval.jsonl)"""
    return [x if isinstance(x, str) else x['question_id'] for x in _records(fn)]


def load_video(r, fps, tries=6):
    """transient filesystem errors ('not opened') are retried instead of killing a long run"""
    for i in range(tries):
        try:
            return _load_video(r, fps)
        except RuntimeError as e:
            if 'not opened' not in str(e) or i == tries - 1:
                raise
            print('video retry', i + 1, e, flush=True); time.sleep(60)


from src.models.fulltrace_aux import FullTraceAux, coverage, pos2d  # noqa: E402
from b1_train import Readout, giou  # noqa: E402
from b3_train import SetHead  # noqa: E402
from t1_s1 import Head as S1Head  # noqa: E402
from c2model import LoRALinear, add_lora, fourier  # noqa: E402

CFG = ENV('C2_CFG', os.path.join(REPO, 'spark_g', 'configs', 'backbone_config.yaml'))   # head config (section aux)


def base_model():
    """backbone folder (HF format): $C2_BASE, else <models_dir>/Qwen3.5-2B (C2_BASE=<models_dir>/Qwen3.5-9B for the 9B model)"""
    return ENV('C2_BASE') or path('models_dir', 'Qwen3.5-2B')


def data_paths():
    """training rows -> (fulltrace rows jsonl, stage2 rows jsonl, ftaux label dir): $C2_DATA / $C2_S2 / $C2_FTAUX, else
    rows/fulltrace.jsonl, rows/stage2.jsonl and ftaux/ under <sparkg_data_dir> (the output of spark_g/data/bundle.py)"""
    return (ENV('C2_DATA') or path('sparkg_data_dir', 'rows', 'fulltrace.jsonl'), ENV('C2_S2') or path('sparkg_data_dir', 'rows', 'stage2.jsonl'),
            ENV('C2_FTAUX') or path('sparkg_data_dir', 'ftaux'))


ROLES = ('hand', 'tool', 'target')
TP, MP = 33554432, 4096
B3_SCALE = None   # option: None = default (loss weight w_b3 scales head and backbone); float s = B3 loss weight 1 for the heads,
                  # backbone / shared-input gradient scaled by s (x_s = sg(x) + s (x - sg(x))), set to the probe weight
def gscale(x, s):
    return x if s is None else x.detach() + s * (x - x.detach())


EV_RE = re.compile(r'<event id="(E\d+)">\s*<start>([\d.]+)</start>\s*<end>([\d.]+)</end>\s*<description>(.*?)</description>', re.S)


def parse_events(t):
    return [dict(id=m.group(1), start=float(m.group(2)), end=float(m.group(3)), description=m.group(4).strip()) for m in EV_RE.finditer(t)]


class GModel(nn.Module):
    def __init__(self, r=16, alpha=32, dev='cuda'):
        super().__init__()
        self.dev = dev
        self.P = AutoProcessor.from_pretrained(base_model())
        self.lm = AutoModelForImageTextToText.from_pretrained(base_model(), dtype=torch.bfloat16).to(dev)
        self.lm.requires_grad_(False)
        self.lora_names = add_lora_r(self.lm.model.language_model, r, alpha)
        cfg = yaml.safe_load(open(CFG))['aux']
        torch.manual_seed(0)
        self.D = int(getattr(self.lm.config, 'text_config', self.lm.config).hidden_size)   # 2048 for 2B, 4096 for 9B
        self.aux = FullTraceAux(cfg, self.D)                      # fresh init
        self.b3 = SetHead(self.aux, Readout(), 'b', 2)            # shares aux spatial head (sv, sq_roles, role_e, role_b)
        self.s1 = S1Head()
        D, d = self.D, self.aux.d
        self.ev_gate = nn.Parameter(torch.zeros(1))
        self.ev_proj = nn.ModuleList([nn.Linear(D, d) for _ in ROLES])
        self.ev_fuse = nn.Sequential(nn.LayerNorm(3 * D), nn.Linear(3 * D, D))
        self.rel = nn.Sequential(nn.LayerNorm(3 * D + 5), nn.Linear(3 * D + 5, 512), nn.GELU(), nn.Linear(512, 3))
        for m in (self.aux, self.b3, self.s1, self.ev_proj, self.ev_fuse, self.rel):
            m.to(dev)
        self.ev_gate.data = self.ev_gate.data.to(dev)
        self.vid = self.P.tokenizer.convert_tokens_to_ids('<|video_pad|>')

    def groups(self):
        lora = [p for n, p in self.named_parameters() if n.startswith('lm.') and n.endswith(('.A', '.B'))]
        aux = [p for n, p in self.named_parameters() if n.startswith('aux.')]
        new = [p for n, p in self.named_parameters() if not n.startswith(('lm.', 'aux.'))]   # b3 non-shared, s1, gate, fuse, rel
        return lora, aux, new

    # -------------------------------------------------------------------------------------------------- Pass 1 forward
    def encode(self, r, events_text, with_target=True):
        frames, meta = load_video(r, 4.0)
        prompt = prompt_text(self.P, SYSTEM_PROMPTS[os.environ.get('C2_SYSKEY', 'sft_temporal')], r['question'], r.get('user_text'))
        tgt = events_text + ('<|im_end|>' if with_target else '')
        b = self.P(text=[prompt + tgt], videos=[frames], video_metadata=[VideoMetadata(**meta)], do_sample_frames=False,
                   return_tensors='pt', size={'longest_edge': TP, 'shortest_edge': MP})
        b = {k: v.to(self.dev) for k, v in b.items()}
        n_t = len(self.P.tokenizer(tgt, add_special_tokens=False).input_ids)
        assert '<grounding>' not in tgt and '<answer>' not in tgt
        return b, n_t, meta

    def forward_seq(self, r, events, ce=True):
        ev_text = '<evidence>\n' + ''.join('  <event id="{}">\n    <start>{}</start>\n    <end>{}</end>\n    <description>{}</description>\n  </event>\n'.format(
            e['id'], e['start'], e['end'], e['description']) for e in events) + '</evidence>'
        b, n_t, meta = self.encode(r, ev_text, with_target=True)
        ids = b['input_ids'][0]; L = len(ids)
        out = self.lm(**b, output_hidden_states=True, use_cache=False, logits_to_keep=n_t + 1 if ce else 1)
        celoss = None
        if ce:                                   # logits of positions L-n_t-1 .. L-2 predict the n_t target tokens
            lg = out.logits[0, :n_t].float()
            celoss = F.cross_entropy(lg, b['input_ids'][0, L - n_t:])
        H = out.hidden_states[-1][0]
        t, Hg, Wg = [int(x) for x in b['video_grid_thw'][0]]; h, w = Hg // 2, Wg // 2
        vpos = (ids == self.vid).nonzero().flatten()
        V = H[vpos].reshape(t, h, w, -1)
        base = L - n_t
        qpos = torch.arange(int(vpos[-1]) + 1, base - 5, device=ids.device)
        hq = H[qpos].mean(0)
        enc = self.P.tokenizer(ev_text, add_special_tokens=False, return_offsets_mapping=True)
        ev_states = []
        for e in events:
            c0 = ev_text.index('<description>' + e['description']) + len('<description>'); c1 = c0 + len(e['description'])
            toks = [i for i, (a_, z_) in enumerate(enc['offset_mapping']) if a_ < c1 and z_ > c0]
            ev_states.append(H[base + torch.tensor(toks, device=ids.device)].mean(0))
        fi = meta['frames_indices']
        ts = [((fi[2 * k] + fi[min(2 * k + 1, len(fi) - 1)]) / 2) / r.get('fps', 4.0) for k in range(t)]
        self.lm.model.rope_deltas = None
        return dict(ce=celoss, V=V, hq=hq, ev_states=ev_states, ts=ts, t=t, h=h, w=w, events=events)

    # -------------------------------------------------------------------------------------------------- heads
    def s1_feats(self, V, hq, idx, ts, e):
        aux = self.aux; t, h, w, D = V.shape
        Vi = V[idx].float()
        v = aux.sv(Vi.reshape(len(idx), h * w, D)) + pos2d(h, w, aux.d, V.device)[None]
        qr = aux.role_queries(hq.float())
        z = torch.einsum('tpd,rd->trp', v, qr) / math.sqrt(aux.d) + aux.role_b.float()[None, :, None]
        sz = z.sigmoid()
        tv = aux.tv(Vi.reshape(len(idx), h * w, D).mean(1)); tq = aux.tq(hq.float())
        a = aux.tmlp(torch.cat([tv, tq[None].expand(len(idx), -1)], -1)).squeeze(-1)
        rel_ = torch.tensor([(ts[k] - e['start']) / max(e['end'] - e['start'], 1e-6) for k in idx], device=V.device)[:, None]
        return torch.cat([tv, v.mean(1), sz.amax(-1), sz.mean(-1), a[:, None], rel_, tq[None].expand(len(idx), -1)], 1)

    def b3_at(self, Vk, hq, hi):
        net = self.b3; head = net.head; h, w, D = Vk.shape; dev = Vk.device
        v = head.sv(Vk.float().reshape(h * w, D)) + pos2d(h, w, head.d, dev)
        qr = head.role_queries(hq.float())
        yy, xx = torch.meshgrid((torch.arange(h, device=dev) + .5) / h, (torch.arange(w, device=dev) + .5) / w, indexing='ij')
        out = {}
        for ri, r in enumerate(ROLES):
            q = qr[ri][None] + net.slots + self.ev_gate * self.ev_proj[ri](hi)[None]
            zz = q @ v.T / math.sqrt(head.d) + head.role_b[ri]
            al = zz.softmax(-1)
            c = torch.stack([(al * xx.flatten()).sum(-1), (al * yy.flatten()).sum(-1)], -1)
            u = torch.cat([al @ v, c, q], -1)
            out[r] = (zz, net.ro(u, torch.full((len(q),), ri, device=dev, dtype=torch.long)), u)
        U = torch.cat([out[r][2] for r in ROLES], -1)
        return {r: (out[r][0], out[r][1]) for r in ROLES}, net.obj(U).squeeze(-1), net.pres(U).squeeze(-1)

    def event_reps(self, p):
        reps = []
        for i, e in enumerate(p['events']):
            idx = [k for k in range(p['t']) if e['start'] - 1e-6 <= p['ts'][k] <= e['end'] + 1e-6]
            vis = p['V'][idx].float().mean((0, 1, 2)) if idx else p['V'].float().mean((0, 1, 2))
            reps.append((idx, self.ev_fuse(torch.cat([vis, p['ev_states'][i].float(), p['hq'].float()]))))
        return reps

    def rel_logits(self, p, reps):
        ev = p['events']; out = []
        for i in range(len(ev)):
            for j in range(i + 1, len(ev)):
                a, b = ev[i], ev[j]
                tau = torch.tensor([j - i, b['start'] - a['end'], a['end'] - a['start'], b['end'] - b['start'],
                                    max(0., min(a['end'], b['end']) - max(a['start'], b['start']))], device=self.dev) / 10.
                hi, hj = reps[i][1], reps[j][1]
                out.append(((i, j), self.rel(torch.cat([hi, hj, hi * hj, tau.float()]))))
        return out


def add_lora_r(lm, r, alpha):
    names = []
    for name, mod in list(lm.named_modules()):
        for child, sub in list(mod.named_children()):
            if child in ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv', 'in_proj_z', 'out_proj') and isinstance(sub, nn.Linear):
                lo = LoRALinear(sub, r, alpha).to(sub.weight.device); setattr(mod, child, lo); names.append(name + '.' + child)
    return names


def gt_tuples_at(lab, k, eid):
    out = []
    for g in lab.get('gt_interactions') or []:
        if g['token'] == k and g['event'] == eid:
            out.append({r: g['roles'][r]['box'] for r in ROLES if r in g['roles']})
    return out


def box_l(pb, gb):
    """pb, gb (4,) in [0,1] xyxy -> 5 L1 + 2 (1 - GIoU)"""
    return 5 * (pb - gb).abs().mean() + 2 * (1 - giou(pb[None], gb[None])[0])


def b3_loss(G, Vk, hq, hi, tuples, h, w):
    """tuple Hungarian set loss at one patch; returns (loss dict, n matched)"""
    maps, obj, pres = G.b3_at(Vk, hq, hi)
    K = obj.shape[0]; dev = obj.device
    if not tuples:
        return dict(obj=F.binary_cross_entropy_with_logits(obj, torch.zeros_like(obj))), 0
    C = torch.zeros(K, len(tuples), device=dev)
    for j, tp in enumerate(tuples):
        yt = torch.tensor(1.0 if 'tool' in tp else 0.0, device=dev)
        for s in range(K):
            c = sum(box_l(maps[r][1][s], torch.tensor(tp[r], device=dev, dtype=torch.float32) / 1000) for r in tp)
            C[s, j] = c - F.logsigmoid(obj[s]) + F.binary_cross_entropy_with_logits(pres[s], yt)
    rows, cols = linear_sum_assignment(C.detach().cpu().numpy())
    lb, lp, lpr = [], [], []
    tgt = torch.zeros(K, device=dev)
    for s, j in zip(rows, cols):
        tp = tuples[j]; tgt[s] = 1
        for r in tp:
            gb = torch.tensor(tp[r], device=dev, dtype=torch.float32) / 1000
            lb.append(box_l(maps[r][1][s], gb))
            m = coverage([tp[r]], h, w, device=dev).flatten()
            zz = maps[r][0][s]; pos, neg = m, 1 - m
            lp.append(0.5 * (-(pos * F.logsigmoid(zz)).sum() / pos.sum().clamp_min(1e-6)) + 0.5 * (-(neg * F.logsigmoid(-zz)).sum() / neg.sum().clamp_min(1e-6)))
        lpr.append(F.binary_cross_entropy_with_logits(pres[s], torch.tensor(1.0 if 'tool' in tp else 0.0, device=dev)))
    n_un = K - len(rows)
    pw = torch.tensor(math.sqrt(max(n_un, 1) / max(len(rows), 1)), device=dev)
    return dict(box=torch.stack(lb).mean(), patch=torch.stack(lp).mean(), obj=F.binary_cross_entropy_with_logits(obj, tgt, pos_weight=pw),
                pres=torch.stack(lpr).mean()), len(rows)


def losses(G, r, lab, rel_lab, events, w):
    p = G.forward_seq(r, events)
    out = {'ce': p['ce']}
    a = G.aux(p['V'].float(), p['hq'].float(), lab)
    out['patch'] = a.get('patch', torch.zeros((), device=G.dev)); out['temporal'] = a.get('temporal', torch.zeros((), device=G.dev))
    reps = G.event_reps(p)
    ls1, lb3 = [], []
    tok_of = {}
    for k, tk in enumerate(lab['tokens']):
        tok_of[tk[0]] = k; tok_of[tk[1]] = k
    for i, e in enumerate(events):
        idx = reps[i][0]
        if not idx:
            continue
        gts = [g for g in lab.get('gt_interactions') or [] if g['event'] == e['id']]
        pos_k = {g['token'] for g in gts}
        ign = set()
        for g in gts:
            for fr in g.get('segment_frames', []):
                k = tok_of.get(fr)
                if k is not None and k not in pos_k:
                    ign.add(k)
        X = G.s1_feats(p['V'], p['hq'], idx, p['ts'], e)
        s = G.s1(X)
        y = torch.tensor([1.0 if k in pos_k else 0.0 for k in idx], device=G.dev)
        m = torch.tensor([0.0 if (k in ign and k not in pos_k) else 1.0 for k in idx], device=G.dev)
        npos = float(y.sum()); nneg = float(((1 - y) * m).sum())
        pw = torch.tensor(min(nneg / npos, 10.) if npos > 0 else 1.0, device=G.dev)
        ls1.append(((F.binary_cross_entropy_with_logits(s, y, pos_weight=pw, reduction='none') * m).sum() / m.sum().clamp_min(1)))
        for k in sorted(pos_k):
            if k >= p['t']:
                continue
            d, nm = b3_loss(G, gscale(p['V'][k], B3_SCALE), gscale(p['hq'], B3_SCALE), gscale(reps[i][1], B3_SCALE), gt_tuples_at(lab, k, e['id']), p['h'], p['w'])
            for ck_ in ('box', 'patch', 'obj', 'pres'):           # diagnostics: B3 components (logged only)
                out.setdefault('b3_' + ck_, []).append(float(d.get(ck_, 0.)))
            lb3.append(1.0 * d.get('box', 0.) + 8.0 * d.get('patch', 0.) + 6.0 * d['obj'] + 2.0 * d.get('pres', 0.))
    out['s1'] = torch.stack(ls1).mean() if ls1 else torch.zeros((), device=G.dev)
    out['b3'] = torch.stack(lb3).mean() if lb3 else torch.zeros((), device=G.dev)
    rl = G.rel_logits(p, reps)
    lab_r = [rel_lab.get((events[i]['id'], events[j]['id']), -1) for (i, j), _ in rl]
    if rl and any(x >= 0 for x in lab_r):
        Lg = torch.stack([g for _, g in rl]); yy = torch.tensor(lab_r, device=G.dev)
        out['rel'] = F.cross_entropy(Lg[yy >= 0], yy[yy >= 0], weight=torch.tensor([1., 3., 1.], device=G.dev))
    else:
        out['rel'] = torch.zeros((), device=G.dev)
    out['total'] = out['ce'] + .1 * out['patch'] + .05 * out['temporal'] + w['s1'] * out['s1'] + (1.0 if B3_SCALE is not None else w['b3']) * out['b3'] + w['rel'] * out['rel']
    return out


def load_rows(qids):
    DATA, S2, FTAUX = data_paths()
    S = set(qids); rows, s2 = {}, {}
    for l in open(DATA):
        r = json.loads(l)
        if r['question_id'] in S:
            rows[r['question_id']] = r
    for l in open(S2):
        r = json.loads(l)
        if r['question_id'] in S:
            s2[r['question_id']] = r
    out = []
    for q in qids:
        r = rows[q]; ev = parse_events(r['gt_evidence'])
        rel = {}
        ids = [e['id'] for e in ev]
        lab_txt = {(m.group(1), m.group(3)): (1 if m.group(2) == 'causes' else 2) for m in re.finditer(r'<relation>(E\d+) (causes|enables) (E\d+)</relation>', s2[q]['target'])}
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                rel[(a, b)] = lab_txt.get((a, b), 0)
        out.append(dict(r=r, events=ev, rel=rel, lab=json.load(open(os.path.join(FTAUX, q + '.json')))))
    return out


# -------------------------------------------------------------------------------------------------- evaluation
def tiou(a, b):
    i = max(0., min(a['end'], b['end']) - max(a['start'], b['start'])); u = max(a['end'], b['end']) - min(a['start'], b['start'])
    return i / u if u > 0 else 0.


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.


def tuple_match(pred, gt):
    """greedy one-to-one: same role set, IoU >= .3 for every role -> tp"""
    used, tp = set(), 0
    for pt in pred:
        for j, g in enumerate(gt):
            if j in used or set(pt) != set(g):
                continue
            if all(iou(pt[r], g[r]) >= .3 for r in g):
                used.add(j); tp += 1; break
    return tp


@torch.no_grad()
def predict_tuples(G, p, reps, i, k, to=.5, tt=.5):
    maps, obj, pres = G.b3_at(p['V'][k], p['hq'], reps[i][1])
    out = []
    for s in range(len(obj)):
        if float(obj[s].sigmoid()) < to:
            continue
        tp = {r: [float(x) for x in (maps[r][1][s].clamp(0, 1) * 1000).tolist()] for r in ('hand', 'target')}
        if float(pres[s].sigmoid()) >= tt:
            tp['tool'] = [float(x) for x in (maps['tool'][1][s].clamp(0, 1) * 1000).tolist()]
        out.append(tp)
    return out


@torch.no_grad()
def evaluate(G, items, free_run=True):
    G.eval(); agg = dict(a_tp=0, a_np=0, a_ng=0, s1_hit=0, s1_ngt=0, s1_np=0, s1_tp=0, b_tp=0, b_np=0, b_ng=0, rel_y=[], rel_p=[],
                         f_miou=[], f_tp=0, f_np=0, f_ng=0, c_tp=0, c_tp1=0, c_np=0, c_ng=0, c_ng_nopev=0)
    for it in items:
        r, lab, ev = it['r'], it['lab'], it['events']
        p = G.forward_seq(r, ev, ce=False); reps = G.event_reps(p)
        for i, e in enumerate(ev):
            idx = reps[i][0]
            gts = [g for g in lab.get('gt_interactions') or [] if g['event'] == e['id'] and g['token'] < p['t']]
            gt_k = sorted({g['token'] for g in gts})
            for k in gt_k:                                   # (a) GT event + GT instant
                pt = predict_tuples(G, p, reps, i, k); gt = gt_tuples_at(lab, k, e['id'])
                agg['a_tp'] += tuple_match(pt, gt); agg['a_np'] += len(pt); agg['a_ng'] += len(gt)
            if not idx:
                continue
            s = G.s1(G.s1_feats(p['V'], p['hq'], idx, p['ts'], e)).sigmoid()      # (b) GT event + predicted instants
            order = sorted(range(len(idx)), key=lambda j: -float(s[j])); kept = []
            for j in order:
                if len(kept) >= 5 or float(s[j]) < .5:
                    break
                if all(abs(j - q) > 1 for q in kept):
                    kept.append(j)
            pk = [idx[j] for j in kept]
            agg['s1_ngt'] += len(gt_k); agg['s1_hit'] += sum(any(abs(k - q) <= 1 for q in pk) for k in gt_k)
            agg['s1_np'] += len(pk); agg['s1_tp'] += sum(any(abs(k - q) <= 1 for q in gt_k) for k in pk)
            gt_all = [gt_tuples_at(lab, k, e['id']) for k in gt_k]
            pred_all = []
            for k in pk:
                pred_all += [(k, t_) for t_ in predict_tuples(G, p, reps, i, k)]
            used = set()
            for k, t_ in pred_all:                            # pipeline tuple F1: GT t* within +-1 patch of the proposal
                for gi, gk in enumerate(gt_k):
                    if abs(gk - k) > 1:
                        continue
                    for gj, g in enumerate(gt_all[gi]):
                        if (gi, gj) in used or set(t_) != set(g):
                            continue
                        if all(iou(t_[r_], g[r_]) >= .3 for r_ in g):
                            used.add((gi, gj)); agg['b_tp'] += 1; break
                    else:
                        continue
                    break
            agg['b_np'] += len(pred_all); agg['b_ng'] += sum(len(x) for x in gt_all)
        for (i, j), lg in G.rel_logits(p, reps):              # relation on GT pairs
            y = it['rel'].get((ev[i]['id'], ev[j]['id']), -1)
            if y >= 0:
                agg['rel_y'].append(y); agg['rel_p'].append(int(lg.argmax()))
        if free_run:                                          # (c) free-run events
            b, n_t, _ = G.encode(r, '', with_target=False)
            g = G.lm.generate(**b, max_new_tokens=400, do_sample=False, stop_strings=['</evidence>'], tokenizer=G.P.tokenizer)
            G.lm.model.rope_deltas = None
            pev = parse_events(G.P.tokenizer.decode(g[0, b['input_ids'].shape[1]:], skip_special_tokens=True))
            m, used = {}, set()
            for v_, i_, j_ in sorted(((tiou(a_, b_), i_, j_) for i_, a_ in enumerate(pev) for j_, b_ in enumerate(ev)), reverse=True):
                if v_ > 0 and i_ not in m and j_ not in used:
                    m[i_] = j_; used.add(j_)
            agg['f_miou'].append(sum(tiou(pev[i_], ev[j_]) for i_, j_ in m.items()) / max(len(pev), len(ev), 1))
            hit = sum(tiou(pev[i_], ev[j_]) >= .3 for i_, j_ in m.items()); agg['f_tp'] += hit; agg['f_np'] += len(pev); agg['f_ng'] += len(ev)
            if pev:
                pf = G.forward_seq(r, pev, ce=False); rf = G.event_reps(pf)
                for i_, e_ in enumerate(pev):
                    idx = rf[i_][0]
                    gj = m.get(i_) if m.get(i_) is not None and tiou(pev[i_], ev[m[i_]]) >= .3 else None
                    gk = sorted({g_['token'] for g_ in lab.get('gt_interactions') or [] if gj is not None and g_['event'] == ev[gj]['id'] and g_['token'] < pf['t']})
                    gt_all = [gt_tuples_at(lab, k, ev[gj]['id']) for k in gk] if gj is not None else []
                    if idx:
                        s = G.s1(G.s1_feats(pf['V'], pf['hq'], idx, pf['ts'], e_)).sigmoid()
                        order = sorted(range(len(idx)), key=lambda j: -float(s[j])); kept = []
                        for j in order:
                            if len(kept) >= 5 or float(s[j]) < .5:
                                break
                            if all(abs(j - q) > 1 for q in kept):
                                kept.append(j)
                        used_c = set()
                        for k in [idx[j] for j in kept]:
                            for t_ in predict_tuples(G, pf, rf, i_, k):
                                agg['c_np'] += 1
                                if any(abs(k - k2) <= 1 and any(set(t_) == set(g) and all(iou(t_[r_], g[r_]) >= .3 for r_ in g) for g in gt_all[n_]) for n_, k2 in enumerate(gk)):
                                    agg['c_tp'] += 1                         # legacy (not one-to-one: same GT can be counted repeatedly)
                                hit_ = next(((n_, m_) for n_, k2 in enumerate(gk) if abs(k - k2) <= 1 for m_, g in enumerate(gt_all[n_]) if (n_, m_) not in used_c and set(t_) == set(g) and all(iou(t_[r_], g[r_]) >= .3 for r_ in g)), None)
                                if hit_ is not None:
                                    used_c.add(hit_); agg['c_tp1'] += 1      # same one-to-one rule as (b)
                    agg['c_ng'] += sum(len(x) for x in gt_all)
                agg['c_ng'] += sum(len(gt_tuples_at(lab, k, e2['id'])) for j2, e2 in enumerate(ev) if j2 not in m.values() or not any(m[i2] == j2 and tiou(pev[i2], ev[j2]) >= .3 for i2 in m)
                                   for k in sorted({g_['token'] for g_ in lab.get('gt_interactions') or [] if g_['event'] == e2['id']}))
            else:                                             # no predicted event -> every GT tuple is a miss (legacy counts skipped them)
                agg['c_ng_nopev'] += sum(1 for g_ in lab.get('gt_interactions') or [])
    f1 = lambda tp, np_, ng: round(2 * tp / max(np_ + ng, 1), 3)
    ys, ps = agg['rel_y'], agg['rel_p']
    macro = []
    for c in range(3):
        tp = sum(1 for y, q in zip(ys, ps) if y == c and q == c); fp = sum(1 for y, q in zip(ys, ps) if y != c and q == c); fn = sum(1 for y, q in zip(ys, ps) if y == c and q != c)
        if tp + fp + fn:
            macro.append(2 * tp / (2 * tp + fp + fn))
    G.train()
    return dict(gtE_gtI_tupleF1=f1(agg['a_tp'], agg['a_np'], agg['a_ng']), s1_recall=round(agg['s1_hit'] / max(agg['s1_ngt'], 1), 3),
                s1_precision=round(agg['s1_tp'] / max(agg['s1_np'], 1), 3), s1_props_per_event=round(agg['s1_np'] / max(len(items), 1), 2),
                gtE_predI_tupleF1=f1(agg['b_tp'], agg['b_np'], agg['b_ng']),
                rel_macroF1=round(sum(macro) / max(len(macro), 1), 3), rel_counts=[ys.count(c) for c in range(3)],
                rel_confusion=[[sum(1 for y, q in zip(ys, ps) if y == a_ and q == b_) for b_ in range(3)] for a_ in range(3)],
                free_mTIoU=round(sum(agg['f_miou']) / max(len(agg['f_miou']), 1), 3) if free_run else None,
                free_F1_30=f1(agg['f_tp'], agg['f_np'], agg['f_ng']) if free_run else None,
                free_predI_tupleF1=f1(agg['c_tp'], agg['c_np'], agg['c_ng']) if free_run else None,
                free_predI_tupleF1_1to1=f1(agg['c_tp1'], agg['c_np'], agg['c_ng'] + agg['c_ng_nopev']) if free_run else None,
                n_questions=len(items), free_tp_legacy=agg['c_tp'], free_tp_1to1=agg['c_tp1'], free_np=agg['c_np'], free_ng=agg['c_ng'], free_ng_nopev=agg['c_ng_nopev'],
                b_tp=agg['b_tp'], b_np=agg['b_np'], b_ng=agg['b_ng'], a_tp=agg['a_tp'], a_np=agg['a_np'], a_ng=agg['a_ng'])



def check(G, items, out):
    """32-64 smoke checks: (1) per-loss gradient routing over parameter groups; (2) one optimizer step changes only trainables;
    (3) save -> fresh instance -> identical losses on 3 questions"""
    G.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); G.train()
    lora, aux, new = G.groups()
    for q in lora + aux + new:
        q.requires_grad_(True)
    names = {id(q): n for n, q in G.named_parameters()}
    def gsum(prefixes):
        return sum(float(q.grad.abs().sum()) for n, q in G.named_parameters() if q.grad is not None and n.startswith(prefixes))
    grp = {'lora': ('lm.',), 'aux_spatial': ('aux.sv', 'aux.sq_roles', 'aux.role_e', 'aux.role_b'), 'aux_temporal': ('aux.tv', 'aux.tq', 'aux.tmlp'),
           'b3_own': ('b3.slots', 'b3.ro', 'b3.obj', 'b3.pres'), 's1': ('s1.',), 'rel': ('rel.',), 'ev_fuse': ('ev_fuse.',), 'ev_gate': ('ev_gate', 'ev_proj')}
    w = dict(s1=1.0, b3=1.0, rel=1.0); res = {}
    it = next(x for x in items if len(x['events']) > 1 and any(v >= 0 for v in x['rel'].values()))
    for k in ('ce', 'patch', 'temporal', 's1', 'b3', 'rel'):
        for cand in [it] + items:                      # first question on which this loss is active (nonzero)
            G.zero_grad(set_to_none=True)
            o = losses(G, cand['r'], cand['lab'], cand['rel'], cand['events'], w)
            if float(o[k].detach()) != 0:
                break
        o[k].backward()
        res[k] = {g: round(gsum(pf), 4) for g, pf in grp.items()}
        print('grad', k, 'loss %.3f' % float(o[k]), json.dumps(res[k]), flush=True)
    expect = {'ce': {'lora'}, 'patch': {'lora', 'aux_spatial'}, 'temporal': {'lora', 'aux_temporal'}, 's1': {'lora', 'aux_spatial', 'aux_temporal', 's1'},
              'b3': {'lora', 'aux_spatial', 'b3_own', 'ev_gate', 'ev_fuse'}, 'rel': {'lora', 'rel', 'ev_fuse'}}
    route_ok = True
    for k, gset in expect.items():
        nz = {g for g, v in res[k].items() if v > 0}
        extra = nz - gset; missing = {g for g in gset if res[k][g] == 0 and g not in ('ev_proj', 'ev_fuse')}
        if k == 'b3':
            missing -= {'ev_fuse'}                     # gate 0: ev_proj / ev_fuse get no gradient until the gate moves
        print('route', k, 'unexpected', sorted(extra), 'missing', sorted(missing), flush=True)
        route_ok &= not extra and not missing
    lr_groups = [dict(params=lora, lr=1e-4), dict(params=aux, lr=1e-4), dict(params=new, lr=3e-4)]
    opt = torch.optim.AdamW(lr_groups, weight_decay=0.)
    before = {n: q.detach().clone() for n, q in G.named_parameters()}
    G.zero_grad(set_to_none=True)
    o = losses(G, it['r'], it['lab'], it['rel'], it['events'], w); o['total'].backward(); opt.step()
    changed = [n for n, q in G.named_parameters() if not torch.equal(before[n], q.detach())]
    base_changed = [n for n in changed if n.startswith('lm.') and not n.endswith(('.A', '.B'))]
    print('optimizer step: changed tensors %d, base weights changed %d' % (len(changed), len(base_changed)), flush=True)
    G.eval()
    with torch.no_grad():
        la = [float(losses(G, x['r'], x['lab'], x['rel'], x['events'], w)['total']) for x in items[:3]]
    sd = {n: q.detach().cpu() for n, q in G.named_parameters() if q.requires_grad}
    torch.save(sd, os.path.join(out, 'check_trainables.pt'))
    G2 = GModel(); r_ = G2.load_state_dict(torch.load(os.path.join(out, 'check_trainables.pt')), strict=False); G2.eval()
    with torch.no_grad():
        lb = [float(losses(G2, x['r'], x['lab'], x['rel'], x['events'], w)['total']) for x in items[:3]]
    print('reload: unexpected %d, losses %s vs %s' % (len(r_.unexpected_keys), [round(x, 5) for x in la], [round(x, 5) for x in lb]), flush=True)
    ok = route_ok and not base_changed and len(changed) > 0 and not r_.unexpected_keys and all(abs(x - y) < 1e-3 * max(1, abs(x)) for x, y in zip(la, lb))
    print('CHECK', 'PASS' if ok else 'FAIL', flush=True)



def bench(items, mode, n=6):
    """peak VRAM / step time: LoRA (r16) vs full FT of the language model (+ merger), same heads, same examples, AdamW, checkpointing"""
    G = GModel(); G.train(); G.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    lora, aux, new = G.groups()
    if mode == 'full':
        for nm, q in G.lm.named_parameters():
            q.requires_grad_((('language_model' in nm) and not nm.endswith(('.A', '.B'))) or '.merger.' in nm)
        bb = [q for q in G.lm.parameters() if q.requires_grad]
    else:
        bb = lora
        for q in lora:
            q.requires_grad_(True)
    for q in aux + new:
        q.requires_grad_(True)
    opt = torch.optim.AdamW([dict(params=bb, lr=1e-5 if mode == 'full' else 1e-4), dict(params=aux + new, lr=1e-4)])
    w = dict(s1=.47, b3=.026, rel=.077); times = []
    torch.cuda.reset_peak_memory_stats()
    for k, it in enumerate(items[:n]):
        torch.cuda.synchronize(); t0 = time.time()
        o = losses(G, it['r'], it['lab'], it['rel'], it['events'], w); o['total'].backward(); opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); times.append(time.time() - t0)
    print('BENCH', mode, 'trainable backbone params %.1fM' % (sum(q.numel() for q in bb) / 1e6), 'step time mean %.2fs (excluding first %.2fs)' % (sum(times[1:]) / max(len(times) - 1, 1), times[0]),
          'peak %.1f GB' % (torch.cuda.max_memory_allocated() / 1e9), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--qids', required=True); ap.add_argument('--ckpt_at_eval', action='store_true'); ap.add_argument('--held')
    ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--accum', type=int, default=8)
    ap.add_argument('--lr_lora', type=float, default=1e-4); ap.add_argument('--lr_aux', type=float, default=1e-4); ap.add_argument('--lr_new', type=float, default=3e-4)
    ap.add_argument('--eval_every', type=int, default=5); ap.add_argument('--free_every', type=int, default=10); ap.add_argument('--eval_n', type=int, default=64); ap.add_argument('--free_n', type=int, default=32); ap.add_argument('--auto_w', type=int, default=8); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--b3_head_full', action='store_true', help='option: B3 head loss weight 1, backbone gradient scaled by the probe weight'); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--check', action='store_true'); ap.add_argument('--bench', choices=['lora', 'full'])
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=False)
    random.seed(a.seed); torch.manual_seed(a.seed)
    items = load_rows(json.load(open(a.qids))); held = load_rows(json.load(open(a.held))) if a.held else []
    if a.check:
        check(GModel(), items, a.out); return
    if a.bench:
        bench(items, a.bench); return
    G = GModel(); G.train()
    G.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    lora, aux, new = G.groups()
    for q in lora + aux + new:
        q.requires_grad_(True)
    stats = dict(lora_modules=len(G.lora_names), lora_params=sum(q.numel() for q in lora), aux_params=sum(q.numel() for q in aux), new_params=sum(q.numel() for q in new),
                 n_items=len(items), causes=sum(v == 1 for it in items for v in it['rel'].values()), enables=sum(v == 2 for it in items for v in it['rel'].values()),
                 before=sum(v == 0 for it in items for v in it['rel'].values()))
    print('stats', json.dumps(stats), flush=True)
    # loss weights from a gradient-norm probe on the LoRA parameters (several questions), then fixed
    w = dict(s1=1.0, b3=1.0, rel=1.0)
    if a.auto_w:
        norms = {k: [] for k in ('ce', 's1', 'b3', 'rel')}
        for it in items[:a.auto_w]:
            for k in norms:
                G.zero_grad(set_to_none=True)
                o = losses(G, it['r'], it['lab'], it['rel'], it['events'], w)
                if float(o[k]) == 0:
                    continue
                o[k].backward()
                norms[k].append(math.sqrt(sum(float(q.grad.float().pow(2).sum()) for q in lora if q.grad is not None)))
        mean = {k: sum(v) / max(len(v), 1) for k, v in norms.items()}
        for k in ('s1', 'b3', 'rel'):
            w[k] = round(min(10., max(.01, 0.1 * mean['ce'] / max(mean[k], 1e-8))), 3) if mean[k] > 0 else 1.0
        G.zero_grad(set_to_none=True)
        print('grad-norm probe', json.dumps({k: round(v, 4) for k, v in mean.items()}), 'weights', w, flush=True)
    global B3_SCALE
    if a.b3_head_full:
        B3_SCALE = w['b3']; print('b3_head_full: head weight 1, backbone scale', B3_SCALE, flush=True)
    opt = torch.optim.AdamW([dict(params=lora, lr=a.lr_lora), dict(params=aux, lr=a.lr_aux), dict(params=new, lr=a.lr_new)], weight_decay=0.)
    log = dict(args=vars(a), stats=stats, weights=w, epochs=[])
    torch.cuda.reset_peak_memory_stats(); t0 = time.time(); step = 0
    for ep in range(1, a.epochs + 1):
        order = list(range(len(items))); random.shuffle(order)
        acc = {k: 0. for k in ('ce', 'patch', 'temporal', 's1', 'b3', 'rel', 'total', 'b3_box', 'b3_patch', 'b3_obj', 'b3_pres')}; n = 0; st = time.time()
        for bi, i in enumerate(order):
            it = items[i]
            o = losses(G, it['r'], it['lab'], it['rel'], it['events'], w)
            (o['total'] / a.accum).backward()
            for k in acc:
                acc[k] += (sum(o[k]) / max(len(o[k]), 1) if isinstance(o.get(k), list) else float(o.get(k, 0.)))
            n += 1
            if (bi + 1) % a.accum == 0 or bi == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(lora + aux + new, 1.0); opt.step(); opt.zero_grad(set_to_none=True); step += 1
            if a.smoke and bi == 0 and ep == 1:
                print('first example step ok, total %.3f' % float(o['total']), flush=True)
        e = dict(epoch=ep, steps=step, **{k: round(v / n, 4) for k, v in acc.items()}, sec_epoch=round(time.time() - st),
                 peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
        if ep % a.eval_every == 0 or ep == a.epochs:
            if a.ckpt_at_eval:                                    # comparable checkpoints at the same optimizer steps
                torch.save({n_: q.detach().cpu() for n_, q in G.named_parameters() if q.requires_grad}, os.path.join(a.out, 'trainables_step%05d.pt' % step))
            e['train_eval'] = evaluate(G, items[:a.eval_n], free_run=False)
            if held:
                e['held_eval'] = evaluate(G, held[:a.eval_n], free_run=False)
        if ep % a.free_every == 0 or ep == a.epochs:
            e['train_free'] = evaluate(G, items[:a.free_n], free_run=True)
            if held:
                e['held_free'] = evaluate(G, held[:a.free_n], free_run=True)
        log['epochs'].append(e); print(json.dumps(e), flush=True)
        json.dump(log, open(os.path.join(a.out, 'log.json'), 'w'), indent=1)
    torch.save({n_: q.detach().cpu() for n_, q in G.named_parameters() if q.requires_grad}, os.path.join(a.out, 'trainables.pt'))
    print('done', a.out, 'total %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
