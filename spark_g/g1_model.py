"""G1 Action-centric Entity Set Grounding (the interaction heads f_S of SPARK-G): Stage G with S1 + B3 replaced by action queries, per-token action intervals and role-specific entity sets. Stage G code is not modified; head parameters are copies, so aux and b3 of the checkpoint stay as they were.
Shapes per event: V (T, h, w, D) hidden states, tokens idx (n); tv (n, d); action queries a (M, d); objectness (M); mask logits (M, n); slots at one token: for role r, zz (M, N_r, P), box (M, N_r, 4), presence (M, N_r)."""
import copy, json, math, os, sys
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_g as SG, ib_model as IM
from stage_g import ROLES, box_l, coverage, pos2d
DEF = dict(num_action_queries=4, max_hand_slots=2, max_tool_slots=1, max_target_slots=2, action_match_cost=dict(obj=1., time=1., box=1.), role_match_cost=dict(pres=1.), loss_weights=dict(action=2., time=2., box=1., patch=4., presence=2.), action_temporal_resolution='token')


def mlp(a, b, c):
    return nn.Sequential(nn.LayerNorm(a), nn.Linear(a, b), nn.GELU(), nn.Linear(b, c))


class ActionSetHead(nn.Module):
    def __init__(self, G, cfg):
        super().__init__()
        self.cfg = cfg; M = cfg['num_action_queries']; self.N = dict(hand=cfg['max_hand_slots'], tool=cfg['max_tool_slots'], target=cfg['max_target_slots'])
        ax = G.aux; d = ax.d; self.d = d; D = getattr(G, 'D', 2048)
        self.sv = copy.deepcopy(ax.sv); self.sq_roles = copy.deepcopy(ax.sq_roles); self.role_e = nn.Parameter(ax.role_e.data.clone()); self.role_b = nn.Parameter(ax.role_b.data.clone()); self.tv = copy.deepcopy(ax.tv); self.ro = copy.deepcopy(G.b3.ro)
        self.queries = nn.Parameter(torch.randn(M, d) * .02); self.ev = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d)); self.tq = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))
        self.time = nn.Linear(10, d); self.attn = nn.MultiheadAttention(d, 4, batch_first=True); self.n1 = nn.LayerNorm(d); self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)); self.n2 = nn.LayerNorm(d)
        self.obj = mlp(d, d, 1); self.mask_q = nn.Linear(d, d); self.mask_b = nn.Parameter(torch.zeros(1))
        self.slot = nn.ParameterDict({r: nn.Parameter(torch.randn(self.N[r], d) * .02) for r in ROLES}); self.link = nn.ModuleDict({r: nn.Linear(d, d) for r in ROLES}); self.pres = nn.ModuleDict({r: mlp(2 * d + 2, d, 1) for r in ROLES})
        self.requires_grad_(True)                               # the copies come from frozen modules

        self.qsa = None
        if cfg.get('query_self_attn', 0):   # queries exchange content after reading the event (DETR-style), created last so other inits are unchanged
            self.qsa = nn.MultiheadAttention(d, 4, batch_first=True); self.n_sa = nn.LayerNorm(d)
        self.shared = bool(cfg.get('shared_slots', 0))
        if self.shared:   # ablation (shared slots): role-agnostic slots (as many as all role slots together) + a 3-way role classifier, instead of role-specific slots; created last
            ns = sum(self.N.values()); self.sq_sh = copy.deepcopy(self.sq_roles[0]); self.slot_sh = nn.Parameter(torch.randn(ns, d) * .02); self.link_sh = nn.Linear(d, d)
            self.pres_sh = mlp(2 * d + 2, d, 1); self.role_sh = mlp(2 * d + 2, d, len(ROLES)); self.requires_grad_(True)

    def action_queries(self, V, hq, hi, idx, ts, e):
        """-> a (M, d), obj (M), Interaction Support Mask logits (M, n) on the event's tokens: tokens where the interaction of this action is observed, not the whole duration of the action"""
        dev = V.device; Vi = V[idx].float(); tv = self.tv(Vi.mean((1, 2)))
        rel = torch.tensor([(ts[k] - e['start']) / max(e['end'] - e['start'], 1e-6) for k in idx], device=dev, dtype=torch.float32)
        tf = torch.stack([rel, torch.sin(rel * math.pi), torch.cos(rel * math.pi), torch.sin(2 * rel * math.pi), torch.cos(2 * rel * math.pi), torch.sin(4 * rel * math.pi), torch.cos(4 * rel * math.pi), rel ** 2, torch.full_like(rel, len(idx) / 64.), torch.ones_like(rel)], -1)
        mem = tv + self.time(tf); q = self.queries + self.ev(hi.float())[None] + self.tq(hq.float())[None]
        at, _ = self.attn(q[None], mem[None], mem[None], need_weights=False); a = self.n1(q + at[0])
        if self.qsa is not None: sa, _ = self.qsa(a[None], a[None], a[None], need_weights=False); a = self.n_sa(a + sa[0])
        a = self.n2(a + self.ff(a))
        return a, self.obj(a).squeeze(-1), (self.mask_q(a) @ mem.T) / math.sqrt(self.d) + self.mask_b

    def slots(self, Vk, hq, a):
        """Vk (h, w, D), a (K, d) -> {role: (zz (K, N, P), box (K, N, 4), presence (K, N))}"""
        h, w, D = Vk.shape; dev = Vk.device; v = self.sv(Vk.float().reshape(h * w, D)) + pos2d(h, w, self.d, dev); yy, xx = torch.meshgrid((torch.arange(h, device=dev) + .5) / h, (torch.arange(w, device=dev) + .5) / w, indexing='ij'); out = {}
        if self.shared:   # -> {'shared': (zz (K, Ns, P), box (K, Ns, 4), presence (K, Ns), role logits (K, Ns, 3))}; one role-agnostic box readout (index 0)
            q = self.sq_sh(hq.float())[None, None] + self.slot_sh[None] + self.link_sh(a)[:, None]
            zz = q @ v.T / math.sqrt(self.d) + self.role_b.mean(); al = zz.softmax(-1); c = torch.stack([(al * xx.flatten()).sum(-1), (al * yy.flatten()).sum(-1)], -1); u = torch.cat([al @ v, c, q], -1)
            K, N = u.shape[:2]; bx = self.ro(u.reshape(K * N, -1), torch.zeros(K * N, device=dev, dtype=torch.long)).reshape(K, N, 4)
            out['shared'] = (zz, bx, self.pres_sh(u).squeeze(-1), self.role_sh(u)); return out
        for ri, r in enumerate(ROLES):
            qr = self.sq_roles[ri](hq.float()) + self.role_e[ri]; q = qr[None, None] + self.slot[r][None] + self.link[r](a)[:, None]
            zz = q @ v.T / math.sqrt(self.d) + self.role_b[ri]; al = zz.softmax(-1); c = torch.stack([(al * xx.flatten()).sum(-1), (al * yy.flatten()).sum(-1)], -1); u = torch.cat([al @ v, c, q], -1)
            K, N = u.shape[:2]; bx = self.ro(u.reshape(K * N, -1), torch.full((K * N,), ri, device=dev, dtype=torch.long)).reshape(K, N, 4)
            out[r] = (zz, bx, self.pres[r](u).squeeze(-1))
        return out


class G1(nn.Module):
    def __init__(self, ckpt, cfg=None, dev='cuda'):
        super().__init__()
        self.cfg = dict(DEF, **(cfg or {})); self.G = SG.GModel(dev=dev); self.dev = dev
        if ckpt:
            m = self.G.load_state_dict(torch.load(ckpt, map_location='cpu'), strict=False); assert not m.unexpected_keys
            miss = [k for k in m.missing_keys if (k.endswith(('.A', '.B')) or not k.startswith('lm.')) and not k.startswith('b3.head.')]; assert not miss, miss[:3]
        self.ckpt = ckpt; self.G.requires_grad_(False); torch.manual_seed(4321); self.H = ActionSetHead(self.G, self.cfg).to(dev)

    def set_mode(self, joint):
        self.G.requires_grad_(False)
        if joint:
            for n, p in self.G.named_parameters():
                if (n.startswith('lm.') and n.endswith(('.A', '.B'))) or n.startswith(('aux.', 'ev_', 'rel.')): p.requires_grad_(True)

    @torch.no_grad()
    def predict_event(self, p, reps, i, e, thr=.5, gt_tokens=None):
        """one event: [{p, tokens, tau, time, entities: [{role, box 0-1000, presence}]}]. Fixed thresholds; no GT. gt_tokens (diagnostic only): tau moved to the nearest of these tokens, to separate box quality from timing."""
        idx = reps[i][0]
        if not idx: return []
        H = self.H; a, ob, ml = H.action_queries(p['V'], p['hq'], reps[i][1], idx, p['ts'], e); pr = ob.sigmoid(); ms = ml.sigmoid(); out = []
        for k in range(len(a)):
            if float(pr[k]) < thr: continue
            tau_i = int(ms[k].argmax()); tau = idx[tau_i]; tau = min(gt_tokens, key=lambda t: abs(t - tau)) if gt_tokens else tau; S = H.slots(p['V'][tau], p['hq'], a[k:k + 1]); ents = []
            if 'shared' in S:
                z, b, q, rl = S['shared']
                for n in range(b.shape[1]):
                    if float(q[0, n].sigmoid()) >= thr: ents.append(dict(role=ROLES[int(rl[0, n].argmax())], box=[float(v) * 1000 for v in b[0, n].tolist()], presence=float(q[0, n].sigmoid())))
            for r in (ROLES if 'shared' not in S else ()):
                z, b, q = S[r]
                for n in range(b.shape[1]):
                    if float(q[0, n].sigmoid()) >= thr: ents.append(dict(role=r, box=[float(v) * 1000 for v in b[0, n].tolist()], presence=float(q[0, n].sigmoid())))
            out.append(dict(p=float(pr[k]), tokens=[idx[j] for j in range(len(idx)) if float(ms[k, j]) >= thr], tau=tau, time=p['ts'][tau], entities=ents))
        return out

    @torch.no_grad()
    def infer(self, video_path, question):
        """Video + Question only"""
        fps, _ = IM.video_info(video_path); r = dict(video_path=video_path, question=question, fps=fps); G = self.G; G.eval()
        b, _, _ = G.encode(r, '', with_target=False); gen = G.lm.generate(**b, max_new_tokens=400, do_sample=False, stop_strings=['</evidence>'], tokenizer=G.P.tokenizer); G.lm.model.rope_deltas = None
        pev, fmt = IM.safe_parse_events(G.P.tokenizer.decode(gen[0, b['input_ids'].shape[1]:], skip_special_tokens=True))
        if not pev: return dict(events=[], relations=[], format=fmt)
        p = G.forward_seq(r, pev, ce=False); reps = G.event_reps(p)
        return dict(format=fmt, events=[dict(e, actions=self.predict_event(p, reps, i, e)) for i, e in enumerate(pev)], relations=[dict(src=pev[i]['id'], dst=pev[j]['id'], probs=[round(float(v), 3) for v in l.float().softmax(-1).tolist()]) for (i, j), l in G.rel_logits(p, reps)])


def shared_match(zz, bx, pr, rl, x, boxes, cw):
    """ablation (shared slots): one Hungarian over all members of all roles on the role-agnostic slots: cost = box + presence + role CE for visible members; each invisible member takes a remaining slot by presence + role CE (no box loss); other slots absent. -> (cost, [(slot, (role, member))], {slot: role of an invisible member})"""
    N = bx.shape[0]; dev = bx.device; nl = -F.logsigmoid(-pr); pl = -F.logsigmoid(pr); lr = -F.log_softmax(rl.float(), -1); mem = [(ri, m) for ri, r in enumerate(ROLES) for m in x[r]]
    vis = [(ri, m) for ri, m in mem if m in boxes]; pairs = []; cost = torch.zeros((), device=dev); used = set()
    if vis:
        C = torch.stack([torch.stack([box_l(bx[s], torch.tensor(boxes[m], device=dev, dtype=torch.float32) / 1000).sum() + cw['pres'] * pl[s] - nl[s] + lr[s, ri] for ri, m in vis]) for s in range(N)])
        ro, co = linear_sum_assignment(C.detach().cpu().numpy()); pairs = [(int(a), vis[int(b)]) for a, b in zip(ro, co)]; used = {a for a, _ in pairs}; cost = C[torch.as_tensor(ro, device=dev), torch.as_tensor(co, device=dev)].sum() + 5. * (len(vis) - len(pairs))
    inv = {}
    for ri, m in [y for y in mem if y not in vis]:
        rest = [s for s in range(N) if s not in used and s not in inv]
        if not rest: cost = cost + 5.; continue
        s = min(rest, key=lambda s: float((cw['pres'] * pl[s] - nl[s] + lr[s, ri]).detach())); inv[s] = ri; cost = cost + cw['pres'] * pl[s] - nl[s] + lr[s, ri]
    return cost + nl.sum(), [(s, (ri, m)) for s, (ri, m) in pairs], inv


def role_match_fixed(zz, bx, pr, members, boxes, cw):
    """ablation (fixed_match=1): no role-level Hungarian; members take slots in their GT order (slot i <- i-th member); visible ones get box + presence, invisible ones presence only"""
    N = bx.shape[0]; dev = bx.device; nl = -F.logsigmoid(-pr); pl = -F.logsigmoid(pr); pairs = []; inv = set(); cost = torch.zeros((), device=dev)
    for s, m in enumerate(members[:N]):
        if m in boxes: pairs.append((s, m)); cost = cost + box_l(bx[s], torch.tensor(boxes[m], device=dev, dtype=torch.float32) / 1000).sum()
        else: inv.add(s)
        cost = cost + cw['pres'] * pl[s] - nl[s]
    return cost + nl.sum() + 5. * max(0, len(members) - N), pairs, inv


def role_match(zz, bx, pr, members, boxes, cw):
    """one query, one role: presence = Action Membership, the box is supervised only where the member is visible at this token. Visible members are matched on box + presence; each invisible member takes one remaining slot by presence only (no box loss); the other slots are absent. -> (cost, [(slot, visible member)], {slots of invisible members})"""
    vis = [m for m in members if m in boxes]; N = bx.shape[0]; dev = bx.device; nl = -F.logsigmoid(-pr); pl = -F.logsigmoid(pr); pairs = []; cost = torch.zeros((), device=dev); used = set()
    if vis:
        C = torch.stack([torch.stack([box_l(bx[s], torch.tensor(boxes[m], device=dev, dtype=torch.float32) / 1000).sum() + cw['pres'] * pl[s] - nl[s] for m in vis]) for s in range(N)])
        ro, co = linear_sum_assignment(C.detach().cpu().numpy()); pairs = [(int(a), vis[int(b)]) for a, b in zip(ro, co)]; used = {a for a, _ in pairs}; cost = C[torch.as_tensor(ro, device=dev), torch.as_tensor(co, device=dev)].sum() + 5. * (len(vis) - len(pairs))
    rest = sorted((s for s in range(N) if s not in used), key=lambda s: float((pl[s] - nl[s]).detach())); ninv = len(members) - len(vis); inv = set(rest[:ninv]); cost = cost + 5. * max(0, ninv - len(rest))
    return cost + nl.sum() + sum((cw['pres'] * pl[s] - nl[s] for s in inv), torch.zeros((), device=dev)), pairs, inv


def soft_tiou(ml, y):
    p = ml.sigmoid(); return (p * y).sum() / (p + y - p * y).sum().clamp_min(1e-6)


def event_loss(H, V, hq, hi, idx, ts, e, cfg, rng, h, w):
    """action-level Hungarian, then role-level Hungarian; GT used in the loss only. -> loss dict, diagnostics"""
    dev = V.device; a, ob, ml = H.action_queries(V, hq, hi, idx, ts, e); M = len(a); acts = e['actions']; zero = torch.zeros((), device=dev)
    if not acts:
        return dict(action=F.binary_cross_entropy_with_logits(ob, torch.zeros_like(ob)), time=zero, box=zero, patch=zero, presence=zero), dict(actions=0, matched=0)
    pos = {k: j for j, k in enumerate(idx)}; cw = cfg['action_match_cost']; rw = cfg['role_match_cost']; rec = []; C = torch.zeros(M, len(acts), device=dev)
    for j, x in enumerate(acts):
        cand = [int(k) for k in x['boxes'] if int(k) in pos]; tk = [k for k in x['tokens'] if k in pos] or cand     # any valid interaction token; visibility handled by the mask of each role
        if not tk: tk = [idx[len(idx) // 2]]
        tok = rng.choice(tk)                                    # same token for all queries of this GT action
        S = H.slots(V[tok], hq, a); y = torch.zeros(len(idx), device=dev); y[[pos[k] for k in x['tokens'] if k in pos]] = 1; boxes = x['boxes'].get(str(tok), {}); per = []
        for k in range(M):
            c = -cw['obj'] * F.logsigmoid(ob[k]); pk = {}
            if y.sum() > 0: c = c + cw['time'] * (1 - soft_tiou(ml[k], y))
            if 'shared' in S:
                cr, pairs, inv = shared_match(S['shared'][0][k], S['shared'][1][k], S['shared'][2][k], S['shared'][3][k], x, boxes, rw); c = c + cw['box'] * cr; pk['shared'] = (pairs, inv)
            for r in (ROLES if 'shared' not in S else ()):
                cr, pairs, inv = (role_match_fixed if cfg.get('fixed_match', 0) else role_match)(S[r][0][k], S[r][1][k], S[r][2][k], x[r], boxes, rw); c = c + cw['box'] * cr; pk[r] = (pairs, inv)
            C[k, j] = c; per.append(pk)
        rec.append(dict(S=S, y=y, per=per, boxes=boxes, x=x))
    if cfg.get('fixed_match', 0):   # ablation: no action-level Hungarian; query i <- i-th GT interaction in temporal order (first interaction token, then GT order)
        order = sorted(range(len(acts)), key=lambda j: (min([int(k) for k in acts[j]['tokens']] or [10 ** 9]), j)); n = min(M, len(acts))
        ro, co = list(range(n)), order[:n]
    else: ro, co = linear_sum_assignment(C.detach().cpu().numpy())
    tgt = torch.zeros(M, device=dev); lb, lp, lpr, lt = [], [], [], []
    for k, j in zip(ro, co):
        k, j = int(k), int(j); tgt[k] = 1; R = rec[j]
        if R['y'].sum() > 0:
            lt.append(F.binary_cross_entropy_with_logits(ml[k], R['y'], pos_weight=((len(idx) - R['y'].sum()) / R['y'].sum().clamp_min(1)).clamp(1, 10)) + (1 - soft_tiou(ml[k], R['y'])))
        if 'shared' in R['S']:   # presence BCE + role CE of the assigned slots (role CE folded into the presence term)
            zz, bx, pr, rl = (t[k] for t in R['S']['shared']); pairs, inv = R['per'][k]['shared']; lab = torch.zeros(pr.shape, device=dev); tr = []
            for s, ri in inv.items(): lab[s] = 1; tr.append((s, ri))
            for s, (ri, m) in pairs:
                lab[s] = 1; tr.append((s, ri)); gb = R['boxes'][m]; lb.append(box_l(bx[s], torch.tensor(gb, device=dev, dtype=torch.float32) / 1000).sum()); cov = coverage([gb], h, w, device=dev).flatten(); z = zz[s]
                lp.append(.5 * (-(cov * F.logsigmoid(z)).sum() / cov.sum().clamp_min(1e-6)) + .5 * (-((1 - cov) * F.logsigmoid(-z)).sum() / (1 - cov).sum().clamp_min(1e-6)))
            ce = F.cross_entropy(rl[[s for s, _ in tr]].float(), torch.tensor([ri for _, ri in tr], device=dev)) if tr else torch.zeros((), device=dev)
            lpr.append(F.binary_cross_entropy_with_logits(pr, lab) + ce)
        for r in (ROLES if 'shared' not in R['S'] else ()):
            zz, bx, pr = (t[k] for t in R['S'][r]); pairs, inv = R['per'][k][r]; lab = torch.zeros(pr.shape, device=dev)
            for s in inv: lab[s] = 1                            # membership without a box loss
            for s, m in pairs:
                lab[s] = 1; gb = R['boxes'][m]; lb.append(box_l(bx[s], torch.tensor(gb, device=dev, dtype=torch.float32) / 1000).sum()); cov = coverage([gb], h, w, device=dev).flatten(); z = zz[s]
                lp.append(.5 * (-(cov * F.logsigmoid(z)).sum() / cov.sum().clamp_min(1e-6)) + .5 * (-((1 - cov) * F.logsigmoid(-z)).sum() / (1 - cov).sum().clamp_min(1e-6)))
            lpr.append(F.binary_cross_entropy_with_logits(pr, lab))
    n_pos = max(len(ro), 1); pw = cfg.get('action_pos_weight', 'balanced'); pw = max((M - n_pos) / n_pos, 1.) if pw == 'balanced' else float(pw)   # 'balanced' weighting put every query above .5 at the fixed threshold
    act = F.binary_cross_entropy_with_logits(ob, tgt, pos_weight=torch.tensor(pw, device=dev))
    st = lambda v: torch.stack(v).mean() if v else zero
    return dict(action=act, time=st(lt), box=st(lb), patch=st(lp), presence=st(lpr)), dict(actions=len(acts), matched=len(ro), cost=float(C[torch.as_tensor(ro), torch.as_tensor(co)].mean()))


def forward_g(G1m, r, events, ce):
    """Stage G pass 1 with teacher-forced events (frozen under no_grad in phase 1)"""
    return G1m.G.forward_seq(r, events, ce=ce)


def spatial_loss(m, it, rng, grad_backbone=False):
    r, ev = it['r'], it['events']; ctx = torch.enable_grad() if grad_backbone else torch.no_grad()
    with ctx:
        p = forward_g(m, r, ev, grad_backbone); reps = m.G.event_reps(p)
    w = m.cfg['loss_weights']; tot = {k: [] for k in w}; dg = dict(actions=0, matched=0)
    dh = grad_backbone and m.cfg.get('detach_heads', 0)   # ablation (staged training): backbone trained by text/dependency losses only, heads read detached states
    V, hq = (p['V'], p['hq']) if grad_backbone and not dh else (p['V'].detach(), p['hq'].detach())
    for i, e in enumerate(ev):
        idx = reps[i][0]
        if not idx: continue
        hi = reps[i][1] if grad_backbone and not dh else reps[i][1].detach()
        d, g = event_loss(m.H, V, hq, hi, idx, p['ts'], e, m.cfg, rng, p['h'], p['w'])
        for k in tot: tot[k].append(d[k])
        dg['actions'] += g['actions']; dg['matched'] += g['matched']
    out = {k: torch.stack(v).mean() if v else torch.zeros((), device=m.dev) for k, v in tot.items()}; out['spatial'] = sum(w[k] * out[k] for k in w)
    return out, dg, p, reps
