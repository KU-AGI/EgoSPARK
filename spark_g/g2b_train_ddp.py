"""SPARK-G grounder training (g2b_model.G2b): fresh Qwen3.5-2B (or 9B, C2_BASE) + LoRA + all heads, torchrun on several GPUs with a
manual gradient all-reduce. Per question:
  pass 1 (no grad): [sys][video][question] -> video states (detached; candidate pooling inputs) + boundary probabilities (proposals, teacher
    ranking, context features);
  candidates: phase 1 (first --phase1 of steps) teacher (perturbed merged units, ranked by the pass-1 boundary probability, N_max cap);
    phase 2 predicted proposals with probability rising 0 -> 1 at the LOWERED training threshold --thr_train; phase 3 (last --phase3)
    predicted only at thr_b calibrated on the training items' pass-1 probabilities (boundary F1 at +-.5 s vs unit boundaries, all ranks,
    accumulated during phase 2) = the inference threshold;
  pass 2 (grad): one ordinary forward [..][candidates][SEL][fb x n]</select>[event blocks].
Losses: desc CE (description tokens, aux GT-interval blocks .3) weight 1; bnd soft-target BCE (Gaussian sigma 1 patch on unit boundaries) on
the PASS-2 video states, w_bnd; ptr pointer CE (soft / best labels, masks, END), mean over steps, w_ptr; qual smooth-L1 (q vs max tIoU) fixed
--w_qual; S (f_S, fixed --w_S, g1 value) and R (f_R CE 1/3/1, fixed --w_R, g1 value); aux .1 patch + .05 temporal; prior (joint only) CE.
w_bnd / w_ptr: gradient-norm ratio on the LoRA, w_k = clip(target_k |g_desc| / |g_k|, .05, 10): probe at step 0, re-estimated at
--warm_steps and FROZEN. Gradient norms of every loss on the LoRA are re-measured (logged, not used) at every --gn_every steps.
Checkpoints <out>/g2b_step<step>.pt at each epoch end and the last step (never overwritten); the last one is the final model.
Two code paths: main() (base options) and main_r2() / item_loss_r2(), used when any option listed in R2O (bottom of this file) differs
from its default; the paper recipe (spark_g/configs/sparkg_2b.args) does. main_r2 adds: --bal with R / S among the auto-balanced keys;
--bnd_arch tf; --rel_cw freq; --ptr_target set; --rel_interv 1|2|3 (relation intervention losses, key RI); --resume / --resume_every
(exact continuation from resume_latest.json); --monitor / --mon_every; --nccl_min; ablation options --query_self_attn 0, --shared_slots 1,
--detach_heads 1 (staged stage 1), --init_g2b <ckpt> --freeze_backbone 1 (staged stage 2), --w_from (multi-node: init_process_group with
device_id, barrier after rank-0 blocks).
Extra arguments are read from <out>.args when that file exists (appended after the command line; later values win).
  torchrun --nproc_per_node 4 g2b_train_ddp.py <out> --gt_dir <gt dir> --train <qids json> --cand_file <cand json> [--epochs 4 --accum 1 ...]
  (spark_g/scripts/train_grounding.sh)"""
import argparse, datetime, json, math, os, random, sys, time
import numpy as np
import torch, torch.distributed as dist, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g1_data as GD, g1_model as GM, g2_model as M2, g2_data as D2, g2b_model as GB, g2b_data as DB, stage_g as SG
WS = int(os.environ.get('WORLD_SIZE', 1)); RK = int(os.environ.get('RANK', 0)); LR_ = int(os.environ.get('LOCAL_RANK', 0))
BAL = ('bnd', 'ptr'); KEYS = ('desc', 'aux', 'bnd', 'ptr', 'qual', 'R', 'S', 'prior')
THR_GRID = [round(x, 2) for x in np.arange(.05, .91, .05)]


def allreduce_grads(params):
    if WS == 1: return
    has = torch.tensor([p.grad is not None for p in params], device='cuda', dtype=torch.float32); dist.all_reduce(has)
    gs = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]; flat = torch.cat([g.reshape(-1).float() for g in gs]); dist.all_reduce(flat); flat /= WS; o = 0
    for j, (p, g) in enumerate(zip(params, gs)):
        n = g.numel(); v = flat[o:o + n].view_as(g).to(g.dtype); o += n
        if has[j] == 0: p.grad = None
        elif p.grad is None: p.grad = v
        else: p.grad.copy_(v)


class Prefetch:
    """background video decoding; the last decoded video is kept (pass 1 and pass 2 decode once)"""
    def __init__(self, n=3):
        self.ex = ThreadPoolExecutor(n); self.fut = {}; self.orig = SG.load_video; SG.load_video = self.get; self.last = (None, None)
    def ahead(self, rows):
        for r in rows:
            k = (r['question_id'], 4.0)
            if k not in self.fut and k != self.last[0]: self.fut[k] = self.ex.submit(self.orig, r, 4.0)
    def get(self, r, fps):
        k = (r.get('question_id'), fps)
        if k == self.last[0]: return self.last[1]
        f = self.fut.pop(k, None); v = f.result() if f is not None else self.orig(r, fps); self.last = (k, v); return v


def avail(it):
    return dict(desc=1, aux=1, bnd=1, ptr=1, qual=1, prior=1, R=int(len(it['rel']) > 0), S=int(any(e['actions'] for e in it['events'])))


def item_loss(m, it, cand, a, phase, use_pred, thr, rng, bstat=None):
    """one question -> (loss dict, availability overrides, info)"""
    G, PS, dev, c = m.G, m.PS, m.dev, m.PS.cfg; r = it['r']; gt = it['events']; ids = [e['id'] for e in gt]; ev = [(e['start'], e['end']) for e in gt]; info = dict(pred=int(use_pred))
    with torch.no_grad():
        p0 = M2.lm_pass(G, r, [], ce=False); V1 = p0['V'].detach(); ts, T = p0['ts'], p0['T']; bprob = PS.boundary(V1.float().mean((1, 2))).sigmoid().float().cpu().numpy(); del p0
    bt = [x for x in cand['bt'] if 0 < x < T]
    if bstat is not None:   # thr_b calibration statistics (phase 2): boundary F1 at +-.5 s of the pass-1 peaks vs unit boundaries
        for k, th in enumerate(THR_GRID):
            tp, npred, ngt = DB.bnd_match([float(ts[i]) for i in M2.peaks(bprob, th)], bt, .5); bstat[k] += np.array([tp, npred, ngt])
    if use_pred: C, ci = M2.propose(bprob, ts, T, dict(c, thr_b=thr))
    else: C, ci = DB.teacher(bt, T, rng, bprob, ts, c)
    if not C: C = [(0., round(T, 1))]
    A, ai = DB.assign(C, ev, c['k_max'], c['nms']); steps, seq = DB.pointer_targets(C, ev, A, a.label, a.gamma, a.low_w, c['k_max'], c['nms']) if A else ([], [])
    B = DB.blocks_for(C, gt, A, phase == 1, a.aux_w)
    info.update(n_cand=len(C), capped=ci['capped'], n_gt=len(gt), assigned=len(A), lost_cov=ai['lost_cov'], lost_dup=ai['lost_dup'], lost_kmax=ai['lost_kmax'], nonexact=int(not ai['exact']),
                no_ptr=int(not A), n_steps=len(steps), soft_n=sum(len(t) for _, t, _ in steps), low_steps=sum(w < 1 for _, _, w in steps))
    E = PS.cand_emb(V1, ts, C, T, bprob)
    p = GB.pass2(G, PS, m.inj, r, C, E, seq, B, ce=True, w_blk=[b['w'] for b in B]); o = dict(desc=p['ce']); z = torch.zeros((), device=dev); info['desc_tok'] = p['n_desc_tok']
    V, hq = p['V'], p['hq']
    y = DB.boundary_soft(bt, p['ts']); o['bnd'] = F.binary_cross_entropy_with_logits(PS.boundary(V.float().mean((1, 2))), torch.tensor(y, device=dev))
    qt = torch.tensor(DB.quality_targets(C, ev), device=dev); o['qual'] = F.smooth_l1_loss(PS.quality(p['Z']).sigmoid(), qt, beta=.1)
    ov = {}
    if steps:
        TM = GB.tiou_mat(C); hs = [h for h, _, _ in steps]; cl, el = PS.content(p['Hs'][:len(steps)], p['Z']); lp, lpr = z, z
        for t_, (hist, tgt, w) in enumerate(steps):
            mk, end_ok, _ = GB.allowed(C, hist, c['k_max'], c['nms'], TM); aa, ee = cl[t_], el[t_]
            if PS.prior is not None:
                pa, pe = PS.prior_logits(C, T, hist, dev)
                if c['prior'] == 'joint': lpr = lpr + w * DB.step_ce(pa, pe, mk, end_ok, tgt); pa, pe = pa.detach(), pe.detach()
                aa, ee = aa + pa, ee + pe
            lp = lp + w * DB.step_ce(aa, ee, mk, end_ok, tgt)
        o['ptr'] = lp / len(steps); o['prior'] = lpr / len(steps)
    else: o['ptr'] = z; o['prior'] = z; ov.update(ptr=0, prior=0)
    if c['prior'] != 'joint': ov['prior'] = 0
    reps = M2.event_reps_on(G, p, B); ls, nS, masked = z, 0, 0
    for k, b in enumerate(B):
        idx = reps[k][0]
        if not idx: continue
        e = D2.restrict_actions(gt[b['gt']], idx)
        if e is None: masked += 1; continue
        d, g = GM.event_loss(m.H, V, hq, reps[k][1], idx, p['ts'], dict(e, start=b['start'], end=b['end']), m.cfg, rng, p['h'], p['w'])
        ls = ls + b['w'] * sum(m.cfg['loss_weights'][q] * d[q] for q in m.cfg['loss_weights']); nS += 1
    o['S'] = ls / max(nS, 1); info['S_masked'] = masked
    rl = G.rel_logits(dict(p, events=B), reps); yl, wl, gl = [], [], []
    for (i, j), lg in rl:
        gi, gj = B[i]['gt'], B[j]['gt']; yv = it['rel'].get((ids[gi], ids[gj]), -1) if gi < gj else -1
        if yv >= 0: yl.append(yv); wl.append(min(B[i]['w'], B[j]['w'])); gl.append(lg)
    if yl:
        cw = torch.tensor([1., 3., 1.], device=dev); Y = torch.tensor(yl, device=dev); l = F.cross_entropy(torch.stack(gl).float(), Y, reduction='none')
        o['R'] = (l * cw[Y] * torch.tensor(wl, device=dev)).sum() / cw[Y].sum()
    else: o['R'] = z
    ax = G.aux(V.float(), hq.float(), it['lab']); o['aux'] = .1 * ax.get('patch', z) + .05 * ax.get('temporal', z)
    info['e_norm'] = float(E.detach().float().norm(dim=-1).mean()); G.lm.model.rope_deltas = None
    return o, ov, info


def main(a):
    if WS > 1: torch.cuda.set_device(LR_); dist.init_process_group('nccl', timeout=datetime.timedelta(hours=3))
    if RK == 0: os.makedirs(a.out, exist_ok=False)
    if WS > 1: dist.barrier()
    random.seed(a.seed); torch.manual_seed(a.seed); rng = random.Random(a.seed * 1000 + 7 + RK)
    Q = json.load(open(a.train))
    if a.limit: Q = Q[:a.limit]
    T, rm = GD.load_items(Q, a.gt_dir); CAND = json.load(open(a.cand_file)); src = CAND['src']; CAND = CAND['cands']; T = [it for it in T if it['r']['question_id'] in CAND]
    cfg = dict(query_self_attn=1, num_action_queries=4, max_hand_slots=2, max_tool_slots=1, max_target_slots=2, action_temporal_resolution='token', action_match_cost=dict(obj=1., time=1., box=1.), role_match_cost=dict(pres=1.), loss_weights=dict(action=2., time=2., box=1., patch=4., presence=2.), action_pos_weight=1.)
    pcfg = dict(json.loads(a.pcfg) if a.pcfg else {}, prior=a.prior, ctx=a.ctx)
    m = GB.G2b(cfg, pcfg); m.cfg = m.g1.cfg; m.g1.set_mode(True); m.G.train()
    if m.PS.prior is not None and a.prior_ckpt: m.load_prior(a.prior_ckpt)
    if a.prior == 'frozen': assert a.prior_ckpt, 'prior=frozen needs --prior_ckpt'; m.PS.prior.requires_grad_(False)
    if a.grad_ckpt: m.G.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    hp = list(m.H.parameters()) + [p for p in m.PS.parameters() if p.requires_grad]; gp = [p for p in m.G.parameters() if p.requires_grad]
    names = {id(p): n for n, p in list(('H.' + n, p) for n, p in m.H.named_parameters()) + list(('PS.' + n, p) for n, p in m.PS.named_parameters()) + list(('G.' + n, p) for n, p in m.G.named_parameters())}
    lora = [p for n, p in m.G.named_parameters() if p.requires_grad and n.startswith('lm.')]
    if WS > 1:
        with torch.no_grad():
            for t in list(m.state_dict().values()):
                if torch.is_tensor(t) and t.is_cuda: dist.broadcast(t, 0)
    opt = torch.optim.AdamW([dict(params=hp, lr=a.lr_head)] + [dict(params=gp, lr=a.lr_backbone)], weight_decay=0.)
    nper = len(T) // WS; spe = math.ceil(nper / a.accum); S_tot = a.max_steps or spe * a.epochs
    logs = dict(args=vars(a), cand_src=src, cfg=cfg, pcfg=m.PS.cfg, n_train=len(T), removed=rm, steps_total=S_tot, emb_rms=GB.emb_rms(m.G), params=dict(heads=sum(p.numel() for p in hp), grounder_trainable=sum(p.numel() for p in gp)), weights={}, thr=dict(train=a.thr_train), gn=[], steps=[])
    if RK == 0: print(json.dumps({k: logs[k] for k in ('n_train', 'removed', 'steps_total', 'params', 'cand_src', 'pcfg', 'emb_rms')}), flush=True)
    w = dict(bnd=1., ptr=1., qual=a.w_qual, S=a.w_S, R=a.w_R, desc=1., aux=1., prior=1.); tgt_w = dict(bnd=a.wt_bnd, ptr=a.wt_ptr)
    pf = Prefetch(a.prefetch) if a.prefetch > 0 else None
    st = dict(thr=None); bstat = np.zeros((len(THR_GRID), 3))

    def phase(s):
        f = s / max(S_tot, 1)
        if f < a.phase1: return 1, 0.
        if f >= 1 - a.phase3: return 3, 1.
        return 2, (f - a.phase1) / max(1 - a.phase3 - a.phase1, 1e-9)

    def thr_of(ph): return st['thr'] if ph == 3 else a.thr_train

    def gnorms(items, s):
        """gradient norm of each loss on the LoRA (autograd.grad), averaged over items and ranks"""
        ph, fr = phase(s); acc = {k: [0., 0] for k in KEYS}
        for it in items:
            av = avail(it); o, ov, _ = item_loss(m, it, CAND[it['r']['question_id']], a, ph, rng.random() < fr, thr_of(ph) if ph == 3 else a.thr_train, rng); av.update(ov)
            for k in acc:
                if not av.get(k, 1) or not o[k].requires_grad or float(o[k]) == 0: continue
                g = torch.autograd.grad(o[k], lora, retain_graph=True, allow_unused=True); acc[k][0] += math.sqrt(sum(float(x.float().pow(2).sum()) for x in g if x is not None)); acc[k][1] += 1
            del o
        v = torch.tensor([x for k in acc for x in acc[k]], device='cuda', dtype=torch.float64)
        if WS > 1: dist.all_reduce(v)
        mean = {k: float(v[2 * j]) / max(float(v[2 * j + 1]), 1) for j, k in enumerate(acc)}
        return mean, {k: int(v[2 * j + 1]) for j, k in enumerate(acc)}

    def balance(mean):
        return {k: round(min(10., max(.05, tgt_w[k] * mean['desc'] / mean[k])), 4) if mean[k] > 0 else 1. for k in BAL}

    order_all = []
    for ep in range(1, a.epochs + 1):
        o_ = list(range(len(T))); random.Random(a.seed + ep).shuffle(o_); order_all += [(ep, i) for i in o_[RK * nper:(RK + 1) * nper]]
    step = 0; t0 = time.time(); torch.cuda.reset_peak_memory_stats(); unused_reported = False
    if a.probe0_n:
        mean, n = gnorms([T[i] for _, i in order_all[:a.probe0_n]], 0); w.update(balance(mean)); logs['weights']['warmup'] = dict(norms=mean, weights=dict(w), n=n)
        if RK == 0: print('probe0', json.dumps(logs['weights']['warmup']), flush=True)
    pos_ = 0; frozen = False
    while step < S_tot and pos_ < len(order_all):
        if not frozen and step >= a.warm_steps:
            mean, n = gnorms([T[i] for _, i in order_all[pos_:pos_ + a.probe_n]], step); w.update(balance(mean)); frozen = True
            logs['weights']['frozen'] = dict(step=step, norms=mean, weights=dict(w), n=n)
            if RK == 0: print('probe_frozen', json.dumps(logs['weights']['frozen']), flush=True)
        if a.gn_every and step > 0 and step % a.gn_every == 0:
            mean, n = gnorms([T[i] for _, i in order_all[pos_:pos_ + 2]], step); logs['gn'].append(dict(step=step, norms=mean, n=n))
            if RK == 0: print('gn', json.dumps(logs['gn'][-1]), flush=True)
        ph, fr = phase(step)
        if ph == 3 and st['thr'] is None:   # calibrate thr_b once, at the start of phase 3, from all ranks' phase-2 statistics
            v = torch.tensor(bstat, device='cuda', dtype=torch.float64)
            if WS > 1: dist.all_reduce(v)
            f1 = [2 * float(x[0]) / max(float(x[1] + x[2]), 1) for x in v]; k = int(np.argmax(f1)); st['thr'] = THR_GRID[k] if float(v[:, 2].sum()) > 0 else .5
            logs['thr'].update(final=st['thr'], step=step, f1={str(t): round(f, 4) for t, f in zip(THR_GRID, f1)}, n_gt_bounds=int(v[0, 2]))
            if RK == 0: print('thr_b calibrated', json.dumps(logs['thr']), flush=True)
        batch = order_all[pos_:pos_ + a.accum]; pos_ += a.accum; ep = batch[0][0]; tst = time.time()
        AV = [avail(T[i]) for _, i in batch]; outs = []
        cnt = torch.tensor([sum(x[k] for x in AV) for k in KEYS], device='cuda', dtype=torch.float32)   # label-level availability, before the forward
        if WS > 1: dist.all_reduce(cnt)
        coef = {k: (WS / float(cnt[j])) if float(cnt[j]) > 0 else 0. for j, k in enumerate(KEYS)}   # ptr / prior: over all questions of the global batch
        acc = {k: 0. for k in KEYS}; nacc = {k: 0 for k in KEYS}; inf = []
        for bi, (_, i) in enumerate(batch):
            if pf: pf.ahead([T[j]['r'] for _, j in order_all[pos_ - a.accum + bi:pos_ - a.accum + bi + a.prefetch + 1]])
            it = T[i]; up = rng.random() < fr
            o, ov, info = item_loss(m, it, CAND[it['r']['question_id']], a, ph, up, thr_of(ph), rng, bstat if ph == 2 else None); AV[bi].update(ov)
            assert all(math.isfinite(float(o[k])) for k in KEYS), {k: float(o[k]) for k in KEYS}
            outs.append((o, AV[bi])); inf.append(info)
            tot = sum(w[k] * coef[k] * o[k] for k in KEYS if AV[bi][k])   # every term = mean over the global batch's questions that have it
            tot.backward(); del o
            for k in KEYS:
                if AV[bi][k]: acc[k] += float(outs[-1][0][k]); nacc[k] += 1
            outs[-1] = None
        allreduce_grads(hp + gp)
        if not unused_reported:
            un = [names[id(p)] for p in hp + gp if p.grad is None]; logs['unused_after_step1'] = un; unused_reported = True
            if RK == 0: print('params without gradient after step 1 (all ranks):', len(un), un[:12], flush=True)
        gn = torch.nn.utils.clip_grad_norm_(hp, 5.); gb = torch.nn.utils.clip_grad_norm_(gp, 1.)
        assert math.isfinite(float(gn)) and math.isfinite(float(gb)), 'non-finite gradient'
        opt.step(); opt.zero_grad(set_to_none=True); step += 1
        F_ = ('pred', 'n_cand', 'n_gt', 'assigned', 'lost_cov', 'lost_dup', 'lost_kmax', 'nonexact', 'no_ptr', 'n_steps', 'soft_n', 'low_steps', 'capped', 'S_masked', 'desc_tok', 'e_norm')
        v = torch.tensor([acc[k] for k in KEYS] + [nacc[k] for k in KEYS] + [sum(x[f] for x in inf) for f in F_] + [len(inf)], device='cuda', dtype=torch.float64)
        if WS > 1: dist.all_reduce(v)
        nk = len(KEYS); e = dict(step=step, epoch=ep, phase=ph, pred_frac=round(fr, 3), thr=thr_of(ph), **{k: round(float(v[j]) / max(float(v[nk + j]), 1), 4) for j, k in enumerate(KEYS)})
        f = dict(zip(F_, [float(x) for x in v[2 * nk:2 * nk + len(F_)]])); nq = float(v[-1])
        e.update(q=int(nq), pred_items=int(f['pred']), cand_per_q=round(f['n_cand'] / nq, 2), gt_per_q=round(f['n_gt'] / nq, 2), assigned_per_q=round(f['assigned'] / nq, 2),
                 lost_cov=int(f['lost_cov']), lost_dup=int(f['lost_dup']), lost_kmax=int(f['lost_kmax']), nonexact=int(f['nonexact']), no_ptr_q=int(f['no_ptr']), steps_per_q=round(f['n_steps'] / nq, 2),
                 soft_per_step=round(f['soft_n'] / max(f['n_steps'], 1), 2), low_steps=int(f['low_steps']), capped_per_q=round(f['capped'] / nq, 2), S_masked=int(f['S_masked']), desc_tok_per_q=round(f['desc_tok'] / nq, 1),
                 e_norm=round(f['e_norm'] / nq, 3), gnorm_head=round(float(gn), 3), gnorm_backbone=round(float(gb), 3), sec=round(time.time() - tst, 2), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), w={k: w[k] for k in ('bnd', 'ptr')})
        logs['steps'].append(e)
        if RK == 0: print(json.dumps(e), flush=True)
        last = pos_ >= len(order_all) or step >= S_tot
        if RK == 0 and ((a.save_every and step % a.save_every == 0) or last or (pos_ < len(order_all) and order_all[pos_][0] != ep)):
            with open(os.path.join(a.out, 'g2b_step%05d.pt' % step), 'xb') as fh:
                torch.save(dict(head=m.H.state_dict(), ps=m.PS.state_dict(), cfg=cfg, pcfg=m.PS.cfg, thr_b=st['thr'], step=step, weights=w, cand_src=src, args=vars(a), grounder={n: p.detach().cpu() for n, p in m.G.named_parameters() if p.requires_grad}), fh)
        if RK == 0 and (step % 10 == 0 or last):
            with open(os.path.join(a.out, 'log.json.tmp'), 'w') as fh: json.dump(logs, fh, indent=1)
            os.replace(os.path.join(a.out, 'log.json.tmp'), os.path.join(a.out, 'log.json'))
    if RK == 0: print('done', a.out, 'steps', step, 'total %.0fs' % (time.time() - t0), flush=True)
    if WS > 1: dist.barrier(); dist.destroy_process_group()



# ================================================================================================ extended options (main_r2);
# the base functions above (avail, item_loss, main, KEYS) are unchanged. main_r2 is used when any option of R2O is set.
KEYS_R2 = KEYS + ('RI',)
REL_CW = [1., 3., 1.]   # set in main_r2 from --rel_cw


def avail_r2(it):
    return dict(desc=1, aux=1, bnd=1, ptr=1, qual=1, prior=1, R=int(len(it['rel']) > 0), S=int(any(e['actions'] for e in it['events'])), RI=int(REL_INTERV and any(y > 0 for y in it['rel'].values())))


REL_INTERV = 0
DETACH = 0   # --detach_heads (staged stage 1): f_S heads and aux read detached states -> LoRA learns from desc/bnd/ptr/qual + R only
from g2_model import tiou as tiou_   # --rel_interv 3


def sync():
    """barrier after a rank-0-only block (NCCL; the process-group timeout turns a hang into an error)"""
    if WS > 1: dist.barrier(device_ids=[LR_])


def rel_one(G, a, b, i, j, hi, hj):
    """f_R logits of one ordered block pair (stage_g.rel_logits for a single pair)"""
    tau = torch.tensor([j - i, b['start'] - a['end'], a['end'] - a['start'], b['end'] - b['start'], max(0., min(a['end'], b['end']) - max(a['start'], b['start']))], device=hi.device) / 10.
    return G.rel(torch.cat([hi, hj, hi * hj, tau.float()]))


class SetChooser:
    """teacher order for the set pointer target: the model's argmax event among the remaining targets, from a no-grad cached decode over
    the same pass-2 prefix (eval mode, so the cache is kept under gradient checkpointing); the event score is the soft-label
    log-probability sum_c q_k(c) log p_c (the same quantity the set loss sums over)"""
    def __init__(s, m, r, C, E, T): s.m, s.r, s.C, s.E, s.T = m, r, C, E.detach(), T; s.pre = None; s.n_fed = 0; s.reordered = 0; s.TM = GB.tiou_mat(C)

    def __call__(s, t, hist, labs):
        if len(labs) == 1: return 0
        m, G, PS = s.m, s.m.G, s.m.PS
        with torch.no_grad():
            if s.pre is None:
                G.eval(); s.pre = GB.pass2(G, PS, m.inj, s.r, s.C, s.E, [], None, ce=False, cache=True); s.h = s.pre['Hs'][-1]; s.cache = s.pre['cache']
            while s.n_fed < len(hist):
                s.h, s.cache = GB.step_embed(G, s.cache, PS.feed(s.E[hist[s.n_fed]])); s.n_fed += 1
            cl, el = PS.content(s.h[None], s.pre['Z']); a, e = cl[0], el[0]
            if PS.prior is not None:
                pa, pe = PS.prior_logits(s.C, s.T, hist, s.E.device); a, e = a + pa, e + pe
            mk, end_ok, _ = GB.allowed(s.C, hist, PS.cfg['k_max'], PS.cfg['nms'], s.TM)
            lg = torch.cat([a.float(), e.float().reshape(1)]); msk = torch.cat([torch.as_tensor(mk, device=lg.device), torch.tensor([bool(end_ok)], device=lg.device)])
            lp = F.log_softmax(lg.masked_fill(~msk, -float('inf')), -1)
            sc = [sum(w * float(lp[c]) for c, w in q.items()) for _, q in labs]; k = int(np.argmax(sc))
        s.reordered += int(k != 0); return k

    def close(s):
        if s.pre is not None: s.m.G.lm.model.rope_deltas = None; s.m.G.train(); s.pre = s.cache = None


def swap_candidates(B, i, j, rel, ids, pool='all'):
    """--rel_interv 2 (swap): blocks k usable as E_k for the GT dependent pair (block i -> block j) of one question: k != i, k != j, and no GT
    dependency between E_k and E_j in either direction (label 0 / absent for their id-ordered pair); pool 'cand' = assigned-candidate
    blocks only"""
    gj = B[j]['gt']; out = []
    for k, b in enumerate(B):
        if k in (i, j) or (pool == 'cand' and b.get('kind') != 'cand'): continue
        gk = b['gt']
        if gk == gj or gk == B[i]['gt']: continue
        lo, hi = min(gk, gj), max(gk, gj)
        if rel.get((ids[lo], ids[hi]), 0) != 0: continue
        out.append(k)
    return out


def item_loss_r2(m, it, cand, a, phase, use_pred, thr, rng, bstat=None):
    """one question -> (loss dict, availability overrides, info)"""
    G, PS, dev, c = m.G, m.PS, m.dev, m.PS.cfg; r = it['r']; gt = it['events']; ids = [e['id'] for e in gt]; ev = [(e['start'], e['end']) for e in gt]; info = dict(pred=int(use_pred))
    with torch.no_grad():
        p0 = M2.lm_pass(G, r, [], ce=False); V1 = p0['V'].detach(); ts, T = p0['ts'], p0['T']; bprob = PS.boundary(V1.float().mean((1, 2)), ts, det=True).sigmoid().float().cpu().numpy(); del p0
    bt = [x for x in cand['bt'] if 0 < x < T]
    if bstat is not None:   # thr_b calibration statistics (phase 2): boundary F1 at +-.5 s of the pass-1 peaks vs unit boundaries
        for k, th in enumerate(THR_GRID):
            tp, npred, ngt = DB.bnd_match([float(ts[i]) for i in M2.peaks(bprob, th)], bt, .5); bstat[k] += np.array([tp, npred, ngt])
    if use_pred: C, ci = M2.propose(bprob, ts, T, dict(c, thr_b=thr))
    else: C, ci = DB.teacher(bt, T, rng, bprob, ts, c)
    if not C: C = [(0., round(T, 1))]
    A, ai = DB.assign(C, ev, c['k_max'], c['nms']); E = PS.cand_emb(V1, ts, C, T, bprob); reord = 0
    if a.ptr_target == 'set' and A:
        ch = SetChooser(m, r, C, E, T)
        try: steps, seq = DB.pointer_targets_set(C, ev, A, ch, a.label, a.gamma, a.low_w, c['k_max'], c['nms'])
        finally: ch.close()
        reord = ch.reordered
    else: steps, seq = DB.pointer_targets(C, ev, A, a.label, a.gamma, a.low_w, c['k_max'], c['nms']) if A else ([], [])
    B = DB.blocks_for(C, gt, A, phase == 1, a.aux_w)
    info.update(n_cand=len(C), capped=ci['capped'], n_gt=len(gt), assigned=len(A), lost_cov=ai['lost_cov'], lost_dup=ai['lost_dup'], lost_kmax=ai['lost_kmax'], nonexact=int(not ai['exact']),
                no_ptr=int(not A), n_steps=len(steps), soft_n=sum(len(t) if isinstance(t, dict) else sum(len(x) for x in t) for _, t, _ in steps), low_steps=sum(w < 1 for _, _, w in steps), set_reord=reord)
    p = GB.pass2(G, PS, m.inj, r, C, E, seq, B, ce=True, w_blk=[b['w'] for b in B]); o = dict(desc=p['ce']); z = torch.zeros((), device=dev); info['desc_tok'] = p['n_desc_tok']
    V, hq = p['V'], p['hq']
    y = DB.boundary_soft(bt, p['ts']); o['bnd'] = F.binary_cross_entropy_with_logits(PS.boundary(V.float().mean((1, 2)), p['ts']), torch.tensor(y, device=dev))
    qt = torch.tensor(DB.quality_targets(C, ev), device=dev); o['qual'] = F.smooth_l1_loss(PS.quality(p['Z']).sigmoid(), qt, beta=.1)
    ov = {}
    if steps:
        TM = GB.tiou_mat(C); hs = [h for h, _, _ in steps]; cl, el = PS.content(p['Hs'][:len(steps)], p['Z']); lp, lpr = z, z
        for t_, (hist, tgt, w) in enumerate(steps):
            mk, end_ok, _ = GB.allowed(C, hist, c['k_max'], c['nms'], TM); aa, ee = cl[t_], el[t_]
            if PS.prior is not None:
                pa, pe = PS.prior_logits(C, T, hist, dev)
                if c['prior'] == 'joint': lpr = lpr + w * DB.set_step_ce(pa, pe, mk, end_ok, tgt); pa, pe = pa.detach(), pe.detach()
                aa, ee = aa + pa, ee + pe
            lp = lp + w * DB.set_step_ce(aa, ee, mk, end_ok, tgt)   # dict target -> step_ce (ordered target)
        o['ptr'] = lp / len(steps); o['prior'] = lpr / len(steps)
    else: o['ptr'] = z; o['prior'] = z; ov.update(ptr=0, prior=0)
    if c['prior'] != 'joint': ov['prior'] = 0
    reps = M2.event_reps_on(G, p, B); ls, nS, masked = z, 0, 0
    for k, b in enumerate(B):
        idx = reps[k][0]
        if not idx: continue
        e = D2.restrict_actions(gt[b['gt']], idx)
        if e is None: masked += 1; continue
        if DETACH: d, g = GM.event_loss(m.H, V.detach(), hq.detach(), reps[k][1].detach(), idx, p['ts'], dict(e, start=b['start'], end=b['end']), m.cfg, rng, p['h'], p['w'])   # staged stage 1
        else: d, g = GM.event_loss(m.H, V, hq, reps[k][1], idx, p['ts'], dict(e, start=b['start'], end=b['end']), m.cfg, rng, p['h'], p['w'])
        ls = ls + b['w'] * sum(m.cfg['loss_weights'][q] * d[q] for q in m.cfg['loss_weights']); nS += 1
    o['S'] = ls / max(nS, 1); info['S_masked'] = masked
    rr = reps if a.rel_repr == 'full' else [(reps[k][0], PS.rep_vis(V, p['ts'], hq, b['start'], b['end'])) for k, b in enumerate(B)]   # rel_repr 'vis': f_R reps
    rl = G.rel_logits(dict(p, events=B), rr); yl, wl, gl = [], [], []; dep = []
    for (i, j), lg in rl:
        gi, gj = B[i]['gt'], B[j]['gt']; yv = it['rel'].get((ids[gi], ids[gj]), -1) if gi < gj else -1
        if yv >= 0: yl.append(yv); wl.append(min(B[i]['w'], B[j]['w'])); gl.append(lg)
        if yv > 0: dep.append((i, j, lg))
    if yl:
        cw = torch.tensor(REL_CW, device=dev); Y = torch.tensor(yl, device=dev); l = F.cross_entropy(torch.stack(gl).float(), Y, reduction='none')
        o['R'] = (l * cw[Y] * torch.tensor(wl, device=dev)).sum() / cw[Y].sum()
    else: o['R'] = z
    o['RI'] = z; info.update(ri_n=0, ri_drop=0., ri_act=0, ri_skip=0, ri_pd0=0., ri_pd1=0., ri_nonassigned=0, ri_early=0, ri_late=0, ri_cand_early=0, ri_cand_late=0, ri_gt=0)
    if REL_INTERV == 1 and dep:   # do(E_i = null) on GT dependent pairs E_i -> E_j: hinge P_dep(do) <= P_dep(orig) - margin
        hnull = G.ev_fuse(torch.cat([PS.null_vis.float(), PS.null_desc.float(), hq.float()])); li = []
        for i, j, lg in dep:
            pd0 = 1 - lg.float().softmax(-1)[0]; pd1 = 1 - rel_one(G, B[i], B[j], i, j, hnull, reps[j][1]).float().softmax(-1)[0]
            li.append(F.relu(pd1 - pd0 + a.ri_margin)); info['ri_drop'] += float(pd0 - pd1); info['ri_act'] += int(float(li[-1]) > 0)
        o['RI'] = torch.stack(li).mean(); info['ri_n'] = len(dep)
    if REL_INTERV == 2 and dep:   # swap E_i with another real event E_k of the same question (no GT dependency E_k <-> E_j);
        # f_R on (h_k, h_j) with the ORIGINAL pair's time features (--ri_tau pair; 'own' = E_k's); hinge P_dep(swap) <= rho * P_dep(orig)
        li = []
        for i, j, lg in dep:
            ks = swap_candidates(B, i, j, it['rel'], ids, a.ri_pool)
            if not ks: info['ri_skip'] += 1; continue
            if a.ri_prefer == 'earlier':   # prefer E_k starting before E_j (temporally plausible alternative precondition); else any valid E_k
                ke = [k_ for k_ in ks if B[k_]['start'] < B[j]['start']]; ks = ke or ks
            k = ks[rng.randrange(len(ks))]; info['ri_nonassigned'] += int(B[k].get('kind') != 'cand'); e_ = B[k]['start'] < B[j]['start']; info['ri_early'] += int(e_); info['ri_late'] += int(not e_)
            lsw = rel_one(G, B[i], B[j], i, j, rr[k][1], rr[j][1]) if a.ri_tau == 'pair' else rel_one(G, B[k], B[j], k, j, rr[k][1], rr[j][1])
            pd0 = 1 - lg.float().softmax(-1)[0]; pd1 = 1 - lsw.float().softmax(-1)[0]
            li.append(F.relu(pd1 - a.ri_rho * pd0)); info['ri_pd0'] += float(pd0); info['ri_pd1'] += float(pd1); info['ri_drop'] += float(pd0 - pd1); info['ri_act'] += int(float(li[-1]) > 0)
        if li: o['RI'] = torch.stack(li).mean(); info['ri_n'] = len(li)
        else: ov['RI'] = 0   # every dependent pair skipped (no E_k): RI not available for this question
    if REL_INTERV == 3 and dep:   # swap h_i with a candidate segment C_k of the same question (tIoU < .3 with every GT event, no
        # overlap with E_i / E_j; prefer C_k ending before E_j starts); vis reps (rel_repr vis); tau of (E_i, E_j); relu(Pdep(swap) - rho Pdep(orig))
        li = []; ovl = lambda x, y: min(x[1], y[1]) - max(x[0], y[0]) > 1e-6
        for i, j, lg in dep:
            gi, gj = B[i]['gt'], B[j]['gt']; Ei, Ej = ev[gi], ev[gj]; bi_, bj_ = (B[i]['start'], B[i]['end']), (B[j]['start'], B[j]['end'])
            cs = [c_ for c_ in C if max(tiou_(c_, e_) for e_ in ev) < .3 and not any(ovl(c_, x) for x in (Ei, Ej, bi_, bj_))]
            opts = [('cand_early' if c_[1] <= Ej[0] + 1e-6 else 'cand_late', c_) for c_ in cs]
            if a.ri_pool == 'gt+cand': opts += [('gt', k_) for k_ in swap_candidates(B, i, j, it['rel'], ids, 'all')]
            if not opts: info['ri_skip'] += 1; continue
            pref = [o_ for o_ in opts if o_[0] == 'cand_early' or (o_[0] == 'gt' and B[o_[1]]['start'] < B[j]['start'])]; opts = pref or opts
            src, x = opts[rng.randrange(len(opts))]; info['ri_' + src] += 1
            hk = rr[x][1] if src == 'gt' else PS.rep_vis(V, p['ts'], hq, x[0], x[1])
            lsw = rel_one(G, B[i], B[j], i, j, hk, rr[j][1])
            pd0 = 1 - lg.float().softmax(-1)[0]; pd1 = 1 - lsw.float().softmax(-1)[0]
            li.append(F.relu(pd1 - a.ri_rho * pd0)); info['ri_pd0'] += float(pd0); info['ri_pd1'] += float(pd1); info['ri_drop'] += float(pd0 - pd1); info['ri_act'] += int(float(li[-1]) > 0)
        if li: o['RI'] = torch.stack(li).mean(); info['ri_n'] = len(li)
        else: ov['RI'] = 0
    ax = G.aux((V.detach() if DETACH else V).float(), (hq.detach() if DETACH else hq).float(), it['lab']); o['aux'] = .1 * ax.get('patch', z) + .05 * ax.get('temporal', z)
    info['e_norm'] = float(E.detach().float().norm(dim=-1).mean()); G.lm.model.rope_deltas = None
    return o, ov, info


def rng_state(rng):
    return dict(rng=rng.getstate(), py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())


def set_rng_state(rng, S):
    rng.setstate(S['rng']); random.setstate(S['py']); np.random.set_state(S['np']); torch.set_rng_state(S['torch']); torch.cuda.set_rng_state(S['cuda'])


class PrefetchT(Prefetch):
    """Prefetch + accumulated time spent waiting for decoded videos (diagnostics)"""
    def __init__(self, n=3):
        super().__init__(n); self.wait = 0.

    def get(self, r, fps):
        t = time.time(); v = super().get(r, fps); self.wait += time.time() - t; return v


def main_r2(a):
    global REL_CW, REL_INTERV, DETACH
    DETACH = a.detach_heads
    if a.deterministic: torch.use_deterministic_algorithms(True, warn_only=True); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False   # testing (resume exactness)
    if WS > 1: torch.cuda.set_device(LR_); dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=a.nccl_min), device_id=torch.device('cuda', LR_))
    # resume decision (identical on every rank: shared filesystem, read before any rank writes)
    latest = os.path.join(a.out, 'resume_latest.json'); RES = None
    if os.path.exists(os.path.join(a.out, 'DONE.json')):
        if RK == 0: print('already done', a.out, flush=True)
        if WS > 1: sync(); dist.destroy_process_group()
        return
    if a.resume and os.path.exists(latest): RES = json.load(open(latest))
    elif os.path.isdir(a.out):
        assert a.resume and not any(f.startswith(('g2b_step', 'resume_')) for f in os.listdir(a.out)), 'OUT exists (use --resume 1 to continue a run)'
    sync()
    if RK == 0:
        os.makedirs(a.out, exist_ok=bool(a.resume))
        if RES is None and os.path.exists(os.path.join(a.out, 'log.json')): os.replace(os.path.join(a.out, 'log.json'), os.path.join(a.out, 'log.json.restart%d' % int(time.time())))
    sync()
    random.seed(a.seed); torch.manual_seed(a.seed); rng = random.Random(a.seed * 1000 + 7 + RK)
    Q = json.load(open(a.train))
    if a.limit: Q = Q[:a.limit]
    T, rm = GD.load_items(Q, a.gt_dir); CAND = json.load(open(a.cand_file)); src = CAND['src']; CAND = CAND['cands']; T = [it for it in T if it['r']['question_id'] in CAND]
    MON = []
    if a.monitor:
        MQ = json.load(open(a.monitor)); assert not set(MQ) & set(Q), 'monitor questions inside the training list'
        MON, _ = GD.load_items(MQ, a.gt_dir); MON = [it for it in MON if it['r']['question_id'] in CAND]
    REL_CW, rel_n = DB.rel_class_weights(T, a.rel_cw); REL_INTERV = a.rel_interv
    cfg = dict(query_self_attn=a.query_self_attn, num_action_queries=4, max_hand_slots=2, max_tool_slots=1, max_target_slots=2, action_temporal_resolution='token', action_match_cost=dict(obj=1., time=1., box=1.), role_match_cost=dict(pres=1.), loss_weights=dict(action=2., time=2., box=1., patch=4., presence=2.), action_pos_weight=1.)
    pcfg = dict(json.loads(a.pcfg) if a.pcfg else {}, prior=a.prior, ctx=a.ctx)
    if a.bnd_arch != 'conv': pcfg['bnd_arch'] = a.bnd_arch
    if a.rel_interv: pcfg['rel_interv'] = a.rel_interv
    if a.rel_repr != 'full': pcfg['rel_repr'] = a.rel_repr
    assert a.rel_interv != 3 or a.rel_repr == 'vis', '--rel_interv 3 needs --rel_repr vis'; assert not (a.rel_interv == 1 and a.rel_repr != 'full'), 'null-vector mode uses the full reps'   # 1: null vectors (PointerSel); 2: swap (no extra parameters)
    if a.shared_slots: cfg['shared_slots'] = 1   # ablation: g1_model shared role slots (key only when set: default cfg unchanged)
    m = GB.G2b(cfg, pcfg); m.cfg = m.g1.cfg; m.g1.set_mode(True); m.G.train()
    if a.init_g2b:   # staged stage 2: stage-1 grounder (LoRA, aux, ev_, rel, ...) + PointerSel from a g2b checkpoint; f_S heads stay fresh exactly as built above
        S0 = torch.load(a.init_g2b, map_location='cpu', weights_only=False); named0 = dict(m.G.named_parameters()); m.PS.load_state_dict(S0['ps'])
        with torch.no_grad():
            for n, v in S0['grounder'].items(): named0[n].data.copy_(v.to(named0[n].device, named0[n].dtype))
        if RK == 0: print('init_g2b', a.init_g2b, 'step', S0.get('step'), len(S0['grounder']), 'grounder tensors + ps', flush=True)
        del S0
    if a.freeze_backbone:   # staged stage 2: only the f_S heads learn (S loss); grounder, LoRA and PointerSel frozen
        m.G.requires_grad_(False); m.PS.requires_grad_(False); assert any(p.requires_grad for p in m.H.parameters()), 'f_S heads frozen too'
    if m.PS.prior is not None and a.prior_ckpt: m.load_prior(a.prior_ckpt)
    if a.prior == 'frozen': assert a.prior_ckpt, 'prior=frozen needs --prior_ckpt'; m.PS.prior.requires_grad_(False)
    if a.grad_ckpt: m.G.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    hp = list(m.H.parameters()) + [p for p in m.PS.parameters() if p.requires_grad]; gp = [p for p in m.G.parameters() if p.requires_grad]
    names = {id(p): n for n, p in list(('H.' + n, p) for n, p in m.H.named_parameters()) + list(('PS.' + n, p) for n, p in m.PS.named_parameters()) + list(('G.' + n, p) for n, p in m.G.named_parameters())}
    lora = [p for n, p in m.G.named_parameters() if p.requires_grad and n.startswith('lm.')]
    if WS > 1:
        with torch.no_grad():
            for t in list(m.state_dict().values()):
                if torch.is_tensor(t) and t.is_cuda: dist.broadcast(t, 0)
    opt = torch.optim.AdamW([dict(params=hp, lr=a.lr_head)] + ([dict(params=gp, lr=a.lr_backbone)] if gp else []), weight_decay=0.)
    nper = len(T) // WS; spe = math.ceil(nper / a.accum); S_tot = a.max_steps or spe * a.epochs
    logs = dict(args=vars(a), cand_src=src, cfg=cfg, pcfg=m.PS.cfg, n_train=len(T), n_monitor=len(MON), removed=rm, steps_total=S_tot, emb_rms=GB.emb_rms(m.G), params=dict(heads=sum(p.numel() for p in hp), grounder_trainable=sum(p.numel() for p in gp)),
                rel_cw=dict(mode=a.rel_cw, weights=REL_CW, counts=rel_n), weights={}, thr=dict(train=a.thr_train), gn=[], steps=[], monitor=[])
    if RK == 0: print(json.dumps({k: logs[k] for k in ('n_train', 'n_monitor', 'removed', 'steps_total', 'params', 'cand_src', 'pcfg', 'emb_rms', 'rel_cw')}), flush=True)
    w = dict(bnd=1., ptr=1., qual=a.w_qual, S=a.w_S, R=a.w_R, desc=1., aux=1., prior=1., RI=a.w_RI); tgt_w = dict(bnd=a.wt_bnd, ptr=a.wt_ptr, R=a.wt_R, S=a.wt_S, RI=a.wt_RI)
    BALK = tuple(k for k in a.bal.split(',') if k) + (('RI',) if a.rel_interv and a.w_RI <= 0 else ())
    WF = None
    if a.w_from:   # loss weights copied from a reference run's log.json (warmup weights until --warm_steps, then its frozen weights); no probes
        L_ = json.load(open(a.w_from))['weights']; WF = dict(warmup=L_['warmup']['weights'], frozen=L_['frozen']['weights'], src=a.w_from); w.update(WF['warmup'])
    if a.freeze_backbone: w = {k: (w['S'] if k == 'S' else 0.) for k in w}   # only the S loss has trainable parameters
    assert all(k in tgt_w for k in BALK), BALK
    pf = PrefetchT(a.prefetch) if a.prefetch > 0 else None
    st = dict(thr=None); bstat = np.zeros((len(THR_GRID), 3))

    def phase(s):
        f = s / max(S_tot, 1)
        if f < a.phase1: return 1, 0.
        if f >= 1 - a.phase3: return 3, 1.
        return 2, (f - a.phase1) / max(1 - a.phase3 - a.phase1, 1e-9)

    def thr_of(ph): return st['thr'] if ph == 3 else a.thr_train

    def gnorms(items, s):
        """gradient norm of each loss on the LoRA (autograd.grad), averaged over items and ranks"""
        ph, fr = phase(s); acc = {k: [0., 0] for k in KEYS_R2}
        for it in items:
            av = avail_r2(it); o, ov, _ = item_loss_r2(m, it, CAND[it['r']['question_id']], a, ph, rng.random() < fr, thr_of(ph) if ph == 3 else a.thr_train, rng); av.update(ov)
            for k in acc:
                if not av.get(k, 1) or not o[k].requires_grad or float(o[k]) == 0: continue
                g = torch.autograd.grad(o[k], lora, retain_graph=True, allow_unused=True); acc[k][0] += math.sqrt(sum(float(x.float().pow(2).sum()) for x in g if x is not None)); acc[k][1] += 1
            del o
        v = torch.tensor([x for k in acc for x in acc[k]], device='cuda', dtype=torch.float64)
        if WS > 1: dist.all_reduce(v)
        mean = {k: float(v[2 * j]) / max(float(v[2 * j + 1]), 1) for j, k in enumerate(acc)}
        return mean, {k: int(v[2 * j + 1]) for j, k in enumerate(acc)}

    def balance(mean):
        out = {k: round(min(10., max(.05, tgt_w[k] * mean['desc'] / mean[k])), 4) if mean[k] > 0 else 1. for k in BALK}
        if a.rel_interv in (2, 3) and 'RI' in out and not mean['RI'] > 0 and 'warmup' in logs['weights']:   # no active swap pair at the probe -> keep the step-0 value
            out['RI'] = w['RI']; logs['weights']['ri_kept'] = dict(value=w['RI'], reason='no active swap pair at the probe')
            if RK == 0: print('RI weight kept at the step-0 value', w['RI'], flush=True)
        return out

    def monitor(s):
        """loss curves on the monitor questions (no gradient, eval mode, fixed per-item RNG; training RNG streams saved and restored)"""
        if not MON: return
        S0 = rng_state(rng); ph, _ = phase(s); pr_ = ph == 3 and st['thr'] is not None; m.G.eval(); m.H.eval(); m.PS.eval()   # predicted proposals once thr_b is calibrated
        acc = torch.zeros(2 * len(KEYS_R2), device='cuda', dtype=torch.float64)
        try:
            for k_, it in enumerate(MON):
                if k_ % WS != RK: continue
                av = avail_r2(it)
                with torch.no_grad(): o, ov, _ = item_loss_r2(m, it, CAND[it['r']['question_id']], a, ph, pr_, st['thr'] if pr_ else a.thr_train, random.Random(10 ** 6 + k_))
                av.update(ov)
                for j, k in enumerate(KEYS_R2):
                    if av[k]: acc[j] += float(o[k]); acc[len(KEYS_R2) + j] += 1
                del o
        finally:
            m.G.train(); m.H.train(); m.PS.train(); set_rng_state(rng, S0)
        if WS > 1: dist.all_reduce(acc)
        e = dict(step=s, phase=ph, **{k: round(float(acc[j]) / max(float(acc[len(KEYS_R2) + j]), 1), 4) for j, k in enumerate(KEYS_R2)}, n=int(acc[len(KEYS_R2)]))
        e['weighted'] = round(sum(w[k] * e[k] for k in KEYS_R2 if k not in ('prior',)), 4); logs['monitor'].append(e)
        if RK == 0: print('monitor', json.dumps(e), flush=True)

    def xopen(path):
        """never overwrite: a file already written before a resume point gets a suffix"""
        try: return open(path, 'xb')
        except FileExistsError: return open(path + '.r%d' % len(logs.get('resumed_at', [])), 'xb')

    order_all = []
    for ep in range(1, a.epochs + 1):
        o_ = list(range(len(T))); random.Random(a.seed + ep).shuffle(o_); order_all += [(ep, i) for i in o_[RK * nper:(RK + 1) * nper]]
    step = 0; t0 = time.time(); torch.cuda.reset_peak_memory_stats(); unused_reported = False; pos_ = 0; frozen = False
    if RES is not None:   # exact continuation
        S = torch.load(os.path.join(a.out, RES['main']), map_location='cpu', weights_only=False); m.H.load_state_dict(S['head']); m.PS.load_state_dict(S['ps']); named = dict(m.G.named_parameters())
        with torch.no_grad():
            for n, v in S['grounder'].items(): named[n].data.copy_(v.to(named[n].device, named[n].dtype))
        opt.load_state_dict(S['opt']); w = dict(S['w']); st['thr'] = S['thr']; step = S['step']; pos_ = S['pos']; frozen = S['frozen']; unused_reported = S['unused_reported']
        assert S['S_tot'] == S_tot and S['n_train'] == len(T) and S['WS'] == WS, 'resume: run geometry differs'
        logs = S['logs']; logs.setdefault('resumed_at', []).append(dict(step=step, time=time.time(), job=os.environ.get('SLURM_JOB_ID')))
        R_ = torch.load(os.path.join(a.out, RES['rank'] % RK), map_location='cpu', weights_only=False); bstat = R_['bstat']; set_rng_state(rng, R_['rng']); del S, R_
        if RK == 0: print('resumed', json.dumps(RES), 'step', step, 'pos', pos_, 'w', json.dumps(w), 'thr', st['thr'], flush=True)
    elif WF is not None or a.freeze_backbone:
        logs['weights']['warmup'] = dict(weights=dict(w), source='w_from' if WF else 'freeze_backbone', w_from=a.w_from)
        if RK == 0: print('weights (no probe)', json.dumps(logs['weights']['warmup']), flush=True)
    elif a.probe0_n:
        mean, n = gnorms([T[i] for _, i in order_all[:a.probe0_n]], 0); w.update(balance(mean)); logs['weights']['warmup'] = dict(norms=mean, weights=dict(w), n=n)
        if RK == 0: print('probe0', json.dumps(logs['weights']['warmup']), flush=True)
    if RES is None and a.mon_every: monitor(0)

    def save_resume():
        """per-rank RNG / phase-2 statistics, then (rank 0) model + optimiser + run state, then the pointer; barriers between"""
        tag = 'resume_step%05d' % step
        with xopen(os.path.join(a.out, tag + '_rank%d.pt' % RK)) as fh: torch.save(dict(rng=rng_state(rng), bstat=bstat), fh); rname = os.path.basename(fh.name).replace('_rank%d' % RK, '_rank%d')
        sync()
        if RK == 0:
            with xopen(os.path.join(a.out, tag + '.pt')) as fh:
                torch.save(dict(head=m.H.state_dict(), ps=m.PS.state_dict(), grounder={n: p.detach().cpu() for n, p in m.G.named_parameters() if p.requires_grad}, opt=opt.state_dict(), w=w, thr=st['thr'], step=step,
                                pos=pos_, frozen=frozen, unused_reported=unused_reported, logs=logs, S_tot=S_tot, n_train=len(T), WS=WS), fh); mname = os.path.basename(fh.name)
            with open(latest + '.tmp', 'w') as fh: json.dump(dict(main=mname, rank=rname, step=step), fh)
            os.replace(latest + '.tmp', latest); print('resume state saved', step, flush=True)
        sync()

    while step < S_tot and pos_ < len(order_all):
        if not frozen and step >= a.warm_steps and (WF is not None or a.freeze_backbone):
            if WF is not None: w.update(WF['frozen'])
            if a.freeze_backbone: w = {k: (w['S'] if k == 'S' else 0.) for k in w}
            frozen = True; logs['weights']['frozen'] = dict(step=step, weights=dict(w), source='w_from' if WF else 'freeze_backbone')
            if RK == 0: print('weights_frozen (no probe)', json.dumps(logs['weights']['frozen']), flush=True)
        if not frozen and step >= a.warm_steps:
            mean, n = gnorms([T[i] for _, i in order_all[pos_:pos_ + a.probe_n]], step); w.update(balance(mean)); frozen = True
            logs['weights']['frozen'] = dict(step=step, norms=mean, weights=dict(w), n=n)
            if RK == 0: print('probe_frozen', json.dumps(logs['weights']['frozen']), flush=True)
        if a.gn_every and not a.freeze_backbone and step > 0 and step % a.gn_every == 0 and not (RES is not None and step == RES['step'] and any(g['step'] == step for g in logs['gn'])):
            mean, n = gnorms([T[i] for _, i in order_all[pos_:pos_ + 2]], step); logs['gn'].append(dict(step=step, norms=mean, n=n))
            if RK == 0: print('gn', json.dumps(logs['gn'][-1]), flush=True)
        ph, fr = phase(step)
        if ph == 3 and st['thr'] is None:   # calibrate thr_b once, at the start of phase 3, from all ranks' phase-2 statistics
            v = torch.tensor(bstat, device='cuda', dtype=torch.float64)
            if WS > 1: dist.all_reduce(v)
            f1 = [2 * float(x[0]) / max(float(x[1] + x[2]), 1) for x in v]; k = int(np.argmax(f1)); st['thr'] = THR_GRID[k] if float(v[:, 2].sum()) > 0 else .5
            logs['thr'].update(final=st['thr'], step=step, f1={str(t): round(f, 4) for t, f in zip(THR_GRID, f1)}, n_gt_bounds=int(v[0, 2]))
            if RK == 0: print('thr_b calibrated', json.dumps(logs['thr']), flush=True)
        batch = order_all[pos_:pos_ + a.accum]; pos_ += a.accum; ep = batch[0][0]; tst = time.time()
        AV = [avail_r2(T[i]) for _, i in batch]; outs = []
        cnt = torch.tensor([sum(x[k] for x in AV) for k in KEYS_R2], device='cuda', dtype=torch.float32)   # label-level availability, before the forward
        tc = time.time()
        if WS > 1: dist.all_reduce(cnt)
        coef = {k: (WS / float(cnt[j])) if float(cnt[j]) > 0 else 0. for j, k in enumerate(KEYS_R2)}; tc = time.time() - tc; ti = time.time(); w0 = pf.wait if pf else 0.   # ptr / prior: over all questions of the global batch
        acc = {k: 0. for k in KEYS_R2}; nacc = {k: 0 for k in KEYS_R2}; inf = []
        for bi, (_, i) in enumerate(batch):
            if pf: pf.ahead([T[j]['r'] for _, j in order_all[pos_ - a.accum + bi:pos_ - a.accum + bi + a.prefetch + 1]])
            it = T[i]; up = rng.random() < fr
            o, ov, info = item_loss_r2(m, it, CAND[it['r']['question_id']], a, ph, up, thr_of(ph), rng, bstat if ph == 2 else None); AV[bi].update(ov)
            assert all(math.isfinite(float(o[k])) for k in KEYS_R2), {k: float(o[k]) for k in KEYS_R2}
            outs.append((o, AV[bi])); inf.append(info)
            tot = sum(w[k] * coef[k] * o[k] for k in KEYS_R2 if AV[bi][k])   # every term = mean over the global batch's questions that have it
            if torch.is_tensor(tot) and tot.requires_grad: tot.backward()   # freeze_backbone items without an S term have no graph
            del o
            for k in KEYS_R2:
                if AV[bi][k]: acc[k] += float(outs[-1][0][k]); nacc[k] += 1
            outs[-1] = None
        ti = time.time() - ti; ta = time.time(); allreduce_grads(hp + gp); torch.cuda.synchronize(); ta = time.time() - ta; tv = (pf.wait - w0) if pf else 0.
        if not unused_reported:
            un = [names[id(p)] for p in hp + gp if p.grad is None]; logs['unused_after_step1'] = un; unused_reported = True
            if RK == 0: print('params without gradient after step 1 (all ranks):', len(un), un[:12], flush=True)
        gn = torch.nn.utils.clip_grad_norm_(hp, 5.); gb = torch.nn.utils.clip_grad_norm_(gp, 1.)
        assert math.isfinite(float(gn)) and math.isfinite(float(gb)), 'non-finite gradient'
        opt.step(); opt.zero_grad(set_to_none=True); step += 1
        F_ = ('pred', 'n_cand', 'n_gt', 'assigned', 'lost_cov', 'lost_dup', 'lost_kmax', 'nonexact', 'no_ptr', 'n_steps', 'soft_n', 'low_steps', 'capped', 'S_masked', 'desc_tok', 'e_norm', 'set_reord', 'ri_n', 'ri_drop', 'ri_act', 'ri_skip', 'ri_pd0', 'ri_pd1', 'ri_nonassigned', 'ri_early', 'ri_late', 'ri_cand_early', 'ri_cand_late', 'ri_gt')
        v = torch.tensor([acc[k] for k in KEYS_R2] + [nacc[k] for k in KEYS_R2] + [sum(x[f] for x in inf) for f in F_] + [len(inf)], device='cuda', dtype=torch.float64)
        if WS > 1: dist.all_reduce(v)
        nk = len(KEYS_R2); e = dict(step=step, epoch=ep, phase=ph, pred_frac=round(fr, 3), thr=thr_of(ph), **{k: round(float(v[j]) / max(float(v[nk + j]), 1), 4) for j, k in enumerate(KEYS_R2)})
        f = dict(zip(F_, [float(x) for x in v[2 * nk:2 * nk + len(F_)]])); nq = float(v[-1])
        e.update(q=int(nq), pred_items=int(f['pred']), cand_per_q=round(f['n_cand'] / nq, 2), gt_per_q=round(f['n_gt'] / nq, 2), assigned_per_q=round(f['assigned'] / nq, 2),
                 lost_cov=int(f['lost_cov']), lost_dup=int(f['lost_dup']), lost_kmax=int(f['lost_kmax']), nonexact=int(f['nonexact']), no_ptr_q=int(f['no_ptr']), steps_per_q=round(f['n_steps'] / nq, 2),
                 soft_per_step=round(f['soft_n'] / max(f['n_steps'], 1), 2), low_steps=int(f['low_steps']), capped_per_q=round(f['capped'] / nq, 2), S_masked=int(f['S_masked']), desc_tok_per_q=round(f['desc_tok'] / nq, 1),
                 e_norm=round(f['e_norm'] / nq, 3), gnorm_head=round(float(gn), 3), gnorm_backbone=round(float(gb), 3), sec=round(time.time() - tst, 2), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), w={k: w[k] for k in ('bnd', 'ptr') + BALK})
        if a.ptr_target == 'set': e['set_reord'] = int(f['set_reord'])
        tt = torch.tensor([tc, ti, ta, tv], device='cuda', dtype=torch.float64)
        if WS > 1: dist.all_reduce(tt, op=dist.ReduceOp.MAX)
        e['t_max'] = dict(cnt_wait=round(float(tt[0]), 2), items=round(float(tt[1]), 2), allreduce=round(float(tt[2]), 2), video_wait=round(float(tt[3]), 2))   # max over ranks
        if a.rel_interv: e.update(ri_pairs=int(f['ri_n']), ri_drop=round(f['ri_drop'] / max(f['ri_n'], 1), 4), ri_active=int(f['ri_act']))
        if a.rel_interv == 3: e.update(ri_skipped=int(f['ri_skip']), ri_pd_orig=round(f['ri_pd0'] / max(f['ri_n'], 1), 4), ri_pd_swap=round(f['ri_pd1'] / max(f['ri_n'], 1), 4),
                                       ri_active_frac=round(f['ri_act'] / max(f['ri_n'], 1), 4), ri_cand_early=int(f['ri_cand_early']), ri_cand_late=int(f['ri_cand_late']), ri_gt=int(f['ri_gt']))
        if a.rel_interv == 2: e.update(ri_skipped=int(f['ri_skip']), ri_pd_orig=round(f['ri_pd0'] / max(f['ri_n'], 1), 4), ri_pd_swap=round(f['ri_pd1'] / max(f['ri_n'], 1), 4),
                                       ri_active_frac=round(f['ri_act'] / max(f['ri_n'], 1), 4), ri_nonassigned=int(f['ri_nonassigned']), ri_earlier_k=int(f['ri_early']), ri_later_k=int(f['ri_late']))
        logs['steps'].append(e)
        if RK == 0: print(json.dumps(e), flush=True)
        last = pos_ >= len(order_all) or step >= S_tot
        if RK == 0 and ((a.save_every and step % a.save_every == 0) or last or (pos_ < len(order_all) and order_all[pos_][0] != ep)):
            with xopen(os.path.join(a.out, 'g2b_step%05d.pt' % step)) as fh:
                torch.save(dict(head=m.H.state_dict(), ps=m.PS.state_dict(), cfg=cfg, pcfg=m.PS.cfg, thr_b=st['thr'], step=step, weights=w, cand_src=src, args=vars(a), grounder={n: p.detach().cpu() for n, p in m.G.named_parameters() if p.requires_grad}), fh)
        if a.mon_every and (step % a.mon_every == 0 or last): sync(); monitor(step)
        if RK == 0 and (step % 10 == 0 or last):
            with open(os.path.join(a.out, 'log.json.tmp'), 'w') as fh: json.dump(logs, fh, indent=1)
            os.replace(os.path.join(a.out, 'log.json.tmp'), os.path.join(a.out, 'log.json'))
        if step % 10 == 0 or last: sync()
        if a.resume_every and (step % a.resume_every == 0 or last or (a.resume_epoch_end and pos_ < len(order_all) and order_all[pos_][0] != ep)): save_resume()   # + every epoch end with --resume_epoch_end 1 (exact thr_b stats per epoch ckpt)
        if a.stop_after and RES is None and step >= a.stop_after: break   # testing: simulate a wall-time stop (first job of a run only)
    if RK == 0: print('done' if step >= S_tot or pos_ >= len(order_all) else 'stopped', a.out, 'steps', step, 'total %.0fs' % (time.time() - t0), flush=True)
    if RK == 0 and (step >= S_tot or pos_ >= len(order_all)):
        with open(os.path.join(a.out, 'DONE.json'), 'x') as fh: json.dump(dict(step=step, time=time.time()), fh)
    if WS > 1: sync(); dist.destroy_process_group()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--train', required=True); p.add_argument('--gt_dir', required=True); p.add_argument('--cand_file', required=True)
    p.add_argument('--limit', type=int, default=0); p.add_argument('--epochs', type=int, default=4); p.add_argument('--max_steps', type=int, default=0); p.add_argument('--accum', type=int, default=2)
    p.add_argument('--lr_head', type=float, default=3e-4); p.add_argument('--lr_backbone', type=float, default=1e-4); p.add_argument('--seed', type=int, default=0); p.add_argument('--grad_ckpt', type=int, default=1); p.add_argument('--prefetch', type=int, default=3)
    p.add_argument('--phase1', type=float, default=.15); p.add_argument('--phase3', type=float, default=.25); p.add_argument('--aux_w', type=float, default=.3); p.add_argument('--thr_train', type=float, default=.3)
    p.add_argument('--prior', default='frozen', choices=['none', 'frozen', 'joint']); p.add_argument('--prior_ckpt', default=''); p.add_argument('--ctx', type=int, default=1)
    p.add_argument('--label', default='soft', choices=['soft', 'best']); p.add_argument('--gamma', type=float, default=2.); p.add_argument('--low_w', type=float, default=.5)
    p.add_argument('--w_qual', type=float, default=.5); p.add_argument('--w_S', type=float, default=.0239); p.add_argument('--w_R', type=float, default=.0798)
    p.add_argument('--wt_bnd', type=float, default=.1); p.add_argument('--wt_ptr', type=float, default=1.)
    p.add_argument('--warm_steps', type=int, default=150); p.add_argument('--probe_n', type=int, default=5); p.add_argument('--probe0_n', type=int, default=2); p.add_argument('--gn_every', type=int, default=250)
    p.add_argument('--save_every', type=int, default=0); p.add_argument('--pcfg', default='', help='JSON PointerSel config overrides')
    # extended options (defaults = base recipe of main())
    p.add_argument('--bal', default='bnd,ptr', help="auto-balanced keys, e.g. 'bnd,ptr,R,S'"); p.add_argument('--wt_R', type=float, default=.1); p.add_argument('--wt_S', type=float, default=.1)
    p.add_argument('--bnd_arch', default='conv', choices=['conv', 'tf']); p.add_argument('--rel_cw', default='pilot', choices=['pilot', 'freq']); p.add_argument('--ptr_target', default='ordered', choices=['ordered', 'set'])
    p.add_argument('--rel_interv', type=int, default=0); p.add_argument('--ri_margin', type=float, default=.2); p.add_argument('--ri_rho', type=float, default=.5); p.add_argument('--ri_tau', default='pair', choices=['pair', 'own']); p.add_argument('--ri_pool', default='all', choices=['all', 'cand', 'gt+cand'], help="mode 2: GT blocks all|cand(assigned); mode 3: candidate segments only unless 'gt+cand'"); p.add_argument('--rel_repr', default='full', choices=['full', 'vis']); p.add_argument('--ri_prefer', default='earlier', choices=['earlier', 'any']); p.add_argument('--w_RI', type=float, default=0., help='fixed RI weight; <= 0 -> auto (target --wt_RI)'); p.add_argument('--wt_RI', type=float, default=.05)
    p.add_argument('--resume', type=int, default=0); p.add_argument('--resume_every', type=int, default=0); p.add_argument('--stop_after', type=int, default=0)
    p.add_argument('--monitor', default=''); p.add_argument('--mon_every', type=int, default=0); p.add_argument('--nccl_min', type=float, default=180.); p.add_argument('--r2', type=int, default=0, help='force main_r2'); p.add_argument('--deterministic', type=int, default=0)
    # model options (defaults = the paper recipe; ablations: --query_self_attn 0, --shared_slots 1, staged training: stage 1 --detach_heads 1 / stage 2 --init_g2b <stage-1 ckpt> --freeze_backbone 1)
    p.add_argument('--query_self_attn', type=int, default=1); p.add_argument('--shared_slots', type=int, default=0); p.add_argument('--detach_heads', type=int, default=0)
    p.add_argument('--init_g2b', default=''); p.add_argument('--freeze_backbone', type=int, default=0); p.add_argument('--resume_epoch_end', type=int, default=0); p.add_argument('--w_from', default='', help="reference run log.json: use its warmup/frozen loss weights, no probes")
    a = p.parse_args(); d = p.parse_args([a.out, '--train', a.train, '--gt_dir', a.gt_dir, '--cand_file', a.cand_file])
    if os.path.exists(a.out.rstrip('/') + '.args'):   # extra arguments from <OUT>.args (appended after the command line; later values win)
        xa = open(a.out.rstrip('/') + '.args').read().split(); a = p.parse_args(sys.argv[1:] + xa)
        if RK == 0: print('extra args from', a.out.rstrip('/') + '.args:', ' '.join(xa), flush=True)
    R2O = ('bal', 'wt_R', 'wt_S', 'bnd_arch', 'rel_cw', 'ptr_target', 'rel_interv', 'ri_margin', 'ri_rho', 'ri_tau', 'ri_pool', 'ri_prefer', 'rel_repr', 'w_RI', 'wt_RI', 'resume', 'resume_every', 'stop_after', 'monitor', 'mon_every', 'nccl_min', 'r2', 'deterministic', 'query_self_attn', 'shared_slots', 'detach_heads', 'init_g2b', 'freeze_backbone', 'w_from', 'resume_epoch_end')
    if any(getattr(a, k) != getattr(d, k) for k in R2O): main_r2(a)
    else: main(a)   # base options
