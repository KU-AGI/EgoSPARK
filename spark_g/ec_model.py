"""Evidence-conditioned answering with evidence TOKENS (EC). The answering module of SPARK-G (bn_model.BN) is built on EC: it reuses its
dual-LoRA language model and LoRA_A initialisation from the grounder checkpoint (with use_evidence=False), and structure_from_gt.
One Qwen3.5-2B with a frozen vision encoder; LoRA_G (A, B; from a G1 action-set grounder checkpoint) and LoRA_A (A_a, B_a,
initialized as a copy of LoRA_G). Pass A reads [video, question, "Evidence:" + K placeholder tokens]; the placeholder embeddings are
replaced (embedding forward hook) by evidence tokens built from an evidence structure:
  event token   : spatial-mean visual feature of the event's input tokens + time (start, end, duration) + event index
  action token  : participants pooled permutation-invariantly WITHIN each role (role-wise mean of: box-pooled visual feature at the
                  action's token tau, box geometry, role embedding), the three role summaries + role counts + support (start, end,
                  length) -> MLP; tau = the support token with the most visible participants (ties -> closest to the support centre)
  relation token: dependency type (causes / enables) + source and target event indices; 'before' pairs get no token
Order: per event in time order [event, its actions], then relations; budget K=64 (priority events > actions > relations; drops logged).
Visual values are the pre-LLM visual features H_V of Pass A's own video (no text from the evidence; no GT description states).
Interventions keep the token count, types and positions: 'disabled' (every evidence token = a learned null vector), 'value_swap'
(visual values from a donor question's tokens of the same type, own geometry / time / roles / relations kept).
Evidence structure here = ground-truth (oracle-selected) for the ceiling check; a predicted structure has the same fields."""
import math, os, sys, types
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_g as SG, ib_model as IM
from stage_g import load_video, VideoMetadata, TP, MP
from src.models.fulltrace_aux import coverage

PH = '<|quad_start|>'; KMAX = 64; D = 2048; ROLES = ('hand', 'tool', 'target')
SYS_A = IM.SYS_A


def structure_from_gt(events, rel, ts):
    """events: v3j GT events (actions with hand/tool/target, tokens, boxes{token:{track:box}}); rel: {(id_a, id_b): 0/1/2}"""
    out = []; idof = {e['id']: i for i, e in enumerate(events)}
    for i, e in enumerate(events):
        toks = [k for k in range(len(ts)) if e['start'] - 1e-6 <= ts[k] <= e['end'] + 1e-6] or [min(range(len(ts)), key=lambda k: abs(ts[k] - (e['start'] + e['end']) / 2))]
        acts = []
        for x in e['actions']:
            sup = sorted(x.get('tokens') or [int(k) for k in x['boxes']])
            if not sup: continue
            ctr = sup[len(sup) // 2]; tau = max(sup, key=lambda k: (len(x['boxes'].get(str(k), {})), -abs(k - ctr)))
            bx = x['boxes'].get(str(tau), {}); mem = [(r, bx[m]) for r in ROLES for m in x[r] if m in bx]
            acts.append(dict(tau=tau, members=mem, counts=[len(x[r]) for r in ROLES], support=(sup[0], sup[-1], len(sup))))
        out.append(dict(eidx=i, tokens=toks, span=(e['start'], e['end']), actions=acts))
    rels = [(idof[a], idof[b], 0 if y == 1 else 1) for (a, b), y in rel.items() if y in (1, 2) and a in idof and b in idof]
    return dict(events=out, rels=sorted(rels))


def layout(S):
    """token specs in order, with the K budget"""
    ev = [('event', e) for e in S['events']]; ac = [('action', (e, a)) for e in S['events'] for a in e['actions']]; rl = [('rel', r) for r in S['rels']]
    keep_e = ev[:KMAX]; room = KMAX - len(keep_e); keep_a = ac[:max(room, 0)]; room -= len(keep_a); keep_r = rl[:max(room, 0)]
    order = []
    for e in S['events']:
        if ('event', e) in keep_e: order.append(('event', e))
        order += [('action', (e, a)) for (ee, a) in [x[1] for x in keep_a] if ee is e]
    order += keep_r
    return order, dict(dropped_events=len(ev) - len(keep_e), dropped_actions=len(ac) - len(keep_a), dropped_rels=len(rl) - len(keep_r))


def geo8(b, dev):
    x1, y1, x2, y2 = [v / 1000. for v in b]; return torch.tensor([x1, y1, x2, y2, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], device=dev)


class EvidenceEncoder(nn.Module):
    def __init__(self, emb_rms, d=512):
        super().__init__()
        self.d = d; self.vis = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d)); self.geo = nn.Linear(8, d); self.time = nn.Linear(4, d)
        self.role = nn.Embedding(3, d); self.typ = nn.Embedding(3, d); self.idx = nn.Embedding(16, d); self.idx2 = nn.Embedding(16, d); self.rtype = nn.Embedding(2, d)
        self.empty = nn.Parameter(torch.zeros(3, d)); self.act = IM.mlp(3 * d + 6, d, d)
        self.out = nn.Linear(d, D); self.ln = nn.LayerNorm(D); self.gain = nn.Parameter(torch.tensor(float(emb_rms))); self.null = nn.Parameter(torch.zeros(D))

    def raw_visual(self, HV, order):
        """per token: the visual vector(s) it uses (event: mean over its tokens; action: list of box-pooled member vectors)"""
        t, h, w, _ = HV.shape; out = []
        for typ, x in order:
            if typ == 'event':
                out.append(HV[[k for k in x['tokens'] if k < t]].float().mean((0, 1, 2)) if any(k < t for k in x['tokens']) else HV.float().mean((0, 1, 2)))
            elif typ == 'action':
                e, a = x; k = min(a['tau'], t - 1); vs = []
                for r, b in a['members']:
                    m = coverage([b], h, w, device=HV.device).flatten(); vs.append((HV[k].float().reshape(h * w, -1) * m[:, None]).sum(0) / m.sum().clamp_min(1e-6))
                out.append(vs)
            else:
                out.append(None)
        return out

    def forward(self, order, vis, dur):
        dev = self.gain.device; toks = []
        tv = lambda s, e: self.time(torch.tensor([s / dur, e / dur, (e - s) / dur, 1.], device=dev))
        for (typ, x), v in zip(order, vis):
            if typ == 'event':
                z = self.typ.weight[0] + self.vis(v) + tv(*x['span']) + self.idx.weight[min(x['eidx'], 15)]
            elif typ == 'action':
                e, a = x; summ = []
                for ri, r in enumerate(ROLES):
                    ps = [self.vis(vv) + self.geo(geo8(b, dev)) + self.role.weight[ri]
                          for (rr, b), vv in zip(a['members'], v) if rr == r]
                    summ.append(torch.stack(ps).mean(0) if ps else self.empty[ri])
                s0, s1, n = a['support']; extra = torch.tensor([c / 2. for c in a['counts']] + [s0 / 64., s1 / 64., n / 32.], device=dev)
                z = self.typ.weight[1] + self.act(torch.cat(summ + [extra])) + self.idx.weight[min(e['eidx'], 15)]
            else:
                i, j, rt = x; z = self.typ.weight[2] + self.rtype.weight[rt] + self.idx.weight[min(i, 15)] + self.idx2.weight[min(j, 15)]
            toks.append(z)
        return self.ln(self.out(torch.stack(toks))) * self.gain if toks else torch.zeros(0, D, device=dev)


class EC(nn.Module):
    def __init__(self, g1_ckpt, use_evidence=True, d=512, video=True, grounder_kind='g1'):   # grounder_kind 'g2b': LoRA_A init from a SPARK-G (g2b) grounder checkpoint (same 'grounder' keys)
        super().__init__(); self.video = video  # video=False: the answer LM sees no video; evidence values still come from the video
        self.state = dict(lora='a'); self.G = SG.GModel(); IM.dualise(self.G.lm.model.language_model, self.state)
        S = torch.load(g1_ckpt, map_location='cpu') if grounder_kind == 'g1' else torch.load(g1_ckpt, map_location='cpu', weights_only=False)
        if grounder_kind == 'g2b': assert 'ps' in S and 'grounder' in S, 'not a g2b checkpoint: ' + g1_ckpt
        named = dict(self.G.named_parameters()); miss = [k for k in S['grounder'] if k not in named]; assert not miss, miss[:3]
        with torch.no_grad():
            for k, v in S['grounder'].items(): named[k].data.copy_(v.to(named[k].device, named[k].dtype))
            for mod in self.G.lm.modules():
                if isinstance(mod, IM.DualLoRALinear): mod.A_a.data.copy_(mod.A.data); mod.B_a.data.copy_(mod.B.data)
        self.G.requires_grad_(False); self.P = self.G.P; self.tok = self.P.tokenizer; self.lm = self.G.lm; self.dev = self.G.dev
        self.ph = self.tok.convert_tokens_to_ids(PH); emb = self.lm.model.language_model.embed_tokens
        rms = float(emb.weight.float().pow(2).mean().sqrt()); torch.manual_seed(2468); self.E = EvidenceEncoder(rms, d).to(self.dev); self.use_evidence = use_evidence
        eos = self.lm.generation_config.eos_token_id; self.eos = set(eos if isinstance(eos, list) else [eos]) | {self.tok.convert_tokens_to_ids('<|im_end|>')}
        self._ev = None; emb.register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        if self._ev is None: return out
        ids = inp[0]; m = ids == self.ph
        if not m.any(): return out
        out = out.clone(); out[m] = self._ev.to(out.dtype); return out

    def lora_a_params(self):
        return [p for n, p in self.G.lm.named_parameters() if n.endswith(('.A_a', '.B_a'))]

    def prompt(self, q, n):
        txt = 'Question: ' + q + (('\nEvidence: ' + PH * n) if n else '')
        c = ([{'type': 'video'}] if self.video else []) + [{'type': 'text', 'text': txt}]
        return self.P.apply_chat_template([{'role': 'system', 'content': SYS_A}, {'role': 'user', 'content': c}], tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def batch(self, r, n, tail='', video=None):
        if not (self.video if video is None else video):
            b = self.P(text=[self.prompt(r['question'], n) + tail], return_tensors='pt'); return {k: v.to(self.dev) for k, v in b.items()}, None, None
        frames, meta = load_video(r, 4.0)
        b = self.P(text=[self.prompt(r['question'], n) + tail], videos=[frames], video_metadata=[VideoMetadata(**meta)], do_sample_frames=False, return_tensors='pt', size={'longest_edge': TP, 'shortest_edge': MP})
        b = {k: v.to(self.dev) for k, v in b.items()}; t, Hg, Wg = [int(x) for x in b['video_grid_thw'][0]]
        return b, (t, Hg // 2, Wg // 2), meta

    @torch.no_grad()
    def visual(self, b, grid):
        x = self.lm.model.get_video_features(b['pixel_values_videos'].to(self.lm.dtype), b['video_grid_thw'], return_dict=True).pooler_output
        x = torch.cat(list(x), 0) if isinstance(x, (list, tuple)) else x
        t, h, w = grid; return x.reshape(t, h, w, -1)

    def n_ev(self, S):
        return len(layout(S)[0]) if (self.use_evidence and S is not None) else 0

    def evidence(self, r, S, cond, HV, donor=None):
        """-> (embeddings (n, D) or None, layout stats); cond in {intact, disabled, value_swap}; HV = visual features of this batch"""
        if not self.use_evidence or S is None: return None, {}
        order, st = layout(S)
        if not order: return None, st
        dur = max(float(r.get('num_frames', 0) or 0) / max(float(r.get('fps', 15) or 15), 1e-6), S['events'][-1]['span'][1] if S['events'] else 1., 1.)
        vis = self.E.raw_visual(HV, order)
        if cond == 'value_swap' and donor is not None:
            dr, dS = donor; db, dg, _ = self.batch(dr, 0, video=True); dHV = self.visual(db, dg); dord, _ = layout(dS); dvis = self.E.raw_visual(dHV, dord)
            pool_e = [v for (t_, _), v in zip(dord, dvis) if t_ == 'event'] or [HV.float().mean((0, 1, 2))]
            pool_m = [vv for (t_, _), v in zip(dord, dvis) if t_ == 'action' for vv in v] or [HV.float().mean((0, 1, 2))]
            ce = cm = 0; nv = []
            for (t_, x), v in zip(order, vis):
                if t_ == 'event': nv.append(pool_e[ce % len(pool_e)]); ce += 1
                elif t_ == 'action':
                    w_ = []
                    for _ in v: w_.append(pool_m[cm % len(pool_m)]); cm += 1
                    nv.append(w_)
                else: nv.append(None)
            vis = nv
        if cond == 'zero_visual':  # metadata-only: every pooled visual value -> 0 (times, boxes, roles, counts, relations kept)
            vis = [None if v is None else ([torch.zeros_like(u) for u in v] if isinstance(v, list) else torch.zeros_like(v)) for v in vis]
        z = self.E(order, vis, dur)
        if cond == 'disabled': z = self.E.null[None].expand_as(z)
        return z, dict(st, n_tokens=len(order))

    def hv(self, r, b, grid):
        if self.video: return self.visual(b, grid)
        vb, vg, _ = self.batch(r, 0, video=True); return self.visual(vb, vg)

    def answer_loss(self, r, S, cond='intact', donor=None):
        self.state['lora'] = 'a'; n = self.n_ev(S)
        tail = r['gt_answer'] + '<|im_end|>'; aid = self.tok(tail, add_special_tokens=False).input_ids; k = len(aid)
        b, grid, _ = self.batch(r, n, tail); assert b['input_ids'][0, -k:].tolist() == aid
        z, _ = self.evidence(r, S, cond, self.hv(r, b, grid), donor) if n else (None, {})
        self._ev = z; self.lm.model.rope_deltas = None
        try: out = self.lm(**b, use_cache=False, logits_to_keep=k + 1)
        finally: self._ev = None; self.lm.model.rope_deltas = None
        return F.cross_entropy(out.logits[0, :k].float(), torch.tensor(aid, device=self.dev))

    @torch.no_grad()
    def answer(self, r, S, cond='intact', donor=None, max_new=256):
        self.state['lora'] = 'a'; n = self.n_ev(S); b, grid, _ = self.batch(r, n)
        z, st = self.evidence(r, S, cond, self.hv(r, b, grid), donor) if n else (None, {})
        self._ev = z; self.lm.model.rope_deltas = None; res = []
        try:
            out = self.lm(**b, use_cache=True); past = out.past_key_values; self._ev = None
            for _ in range(max_new):
                nxt = out.logits[:, -1].argmax(-1)
                if int(nxt) in self.eos: break
                res.append(int(nxt)); out = self.lm(input_ids=nxt[:, None], past_key_values=past, use_cache=True); past = out.past_key_values
        finally: self._ev = None; self.lm.model.rope_deltas = None
        return self.tok.decode(res, skip_special_tokens=True).strip(), dict(st, n_answer_tokens=len(res))
