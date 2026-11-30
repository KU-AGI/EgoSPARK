"""SPARK-G v2 inference: video + question ONLY -> prompt-only LM pass -> proposal head -> candidates (N_max) -> candidate encoder (unary p, pair r)
-> exact selection F(I) -> per selected interval (chronological) the timestamps are a forced prefix and the description is generated (HF greedy,
stop '</description>') -> one LM pass over the full evidence block -> f_S readout (objectness / presence .5) and
f_R (argmax before / causes / enables). Output = {qid: {evidence, actions, relations}} (+ 'g2' diagnostics), the prediction format
scored by eval/scoring. Rows are reduced to the input whitelist at load; after setup an open() guard refuses GT / candidate-GT paths.
Independent processes: RANK / WORLD_SIZE shard the list -> <out>.part<r>.json; merge: python g2_infer.py --merge <out> <n parts>.
python g2_infer.py <ckpt> <rows jsonl> <qids json> <out json> [--tau_E .5 --tau_R .5 --lam 1 --k_max 4 --thr_b .5 --diag 1]
Speed note: HF generation re-encodes the prompt for every event (no KV reuse).
In the released SPARK-G pipeline only readout() is used (by g2b_infer.py)."""
import argparse, builtins, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KEEP = ('question_id', 'question', 'user_text', 'video', 'video_path', 'fps', 'frame_ids', 'num_frames', 'mask_spec', 'dataset', 'type')
FORBID = ('gt_v3j', '/gebd/', 'caption_merge', 'clip_seg', 'candgt', 'stage2_merged', 'stage2_local', 'ftaux', '/labels', 'cand_gt', 'g2_data')


def guard():
    """after setup: any open() of a GT / candidate-GT path raises"""
    o = builtins.open
    def g(f, *x, **k):
        if isinstance(f, (str, bytes, os.PathLike)) and any(s in os.fspath(f) if isinstance(f, (str, os.PathLike)) else False for s in FORBID): raise PermissionError('g2_infer: forbidden input ' + os.fspath(f))
        return o(f, *x, **k)
    builtins.open = g


def merge(out, n):
    M = {}
    for k in range(n): M.update(json.load(open(out + '.part%d.json' % k)))
    with open(out, 'x') as f: json.dump(M, f)
    print('merged', len(M), 'errors', sum('error' in v for v in M.values()))


def main(a):
    import g2_model as M2, stage_g as SG
    assert 'g2_data' not in sys.modules
    WS, RK = int(os.environ.get('WORLD_SIZE', 1)), int(os.environ.get('RANK', 0))
    want = set(json.load(open(a.qids))); R = {}
    for l in open(a.rows):
        r = json.loads(l)
        if r['question_id'] in want and r['question_id'] not in R: R[r['question_id']] = {k: r[k] for k in KEEP if k in r}
    S = torch.load(a.ckpt, map_location='cpu'); pc = dict(S['pcfg']); pc.update({k: v for k, v in dict(tau_E=a.tau_E, tau_R=a.tau_R, lam=a.lam, k_max=a.k_max, thr_b=a.thr_b, n_max=a.n_max).items() if v is not None})
    m = M2.G2(S['cfg'], pc); m.load_ckpt(a.ckpt); m.PS.cfg.update(pc); G, H, PS = m.G, m.H, m.PS; G.eval(); H.eval(); PS.eval(); c = PS.cfg; tok = G.P.tokenizer
    _lv = SG.load_video; cache = {}
    def lv(r, fps, *x, **k):
        key = (r.get('video_path'), fps)
        if key not in cache: cache.clear(); cache[key] = _lv(r, fps, *x, **k)
        return cache[key]
    SG.load_video = lv
    guard()
    DESC = {json.loads(l)['question_id']: json.loads(l) for l in open(a.desc)} if a.stage == 'heads' else {}
    SELD = json.load(open(a.sel)) if a.stage == 'heads' else {}
    Q = sorted(R)[RK::WS]; part = a.out + '.part%d.json' % RK; P = {}; t0 = time.time(); TM = dict(prop=0., desc=0., heads=0.)
    with torch.no_grad():
        for n_, q in enumerate(Q):
            r = R[q]
            try:
                if a.stage == 'heads':   # blocks from an external description file (--desc), selection diagnostics from the select stage
                    blocks, trunc = DESC[q]['blocks'], DESC[q]['truncated']; g2i = dict(SELD[q]['g2'])
                else:
                  t1 = time.time(); p0 = M2.lm_pass(G, r, [], ce=False); Vp = p0['V'].float().mean((1, 2)); prob = PS.boundary(Vp).sigmoid().float().cpu().numpy()
                  C, ci = M2.propose(prob, p0['ts'], p0['T'], c); out = PS(Vp, p0['Q'], p0['ts'], C, p0['T']); pu = out['p'].sigmoid().float().cpu().tolist(); N = len(C)
                  rho = [[0.] * N for _ in range(N)]
                  for (i, j), v in zip(out['pairs'], out['r'].sigmoid().float().cpu().tolist()): rho[i][j] = v
                  I, Fv, si = M2.select(C, pu, rho, c['k_max'], c['tau_E'], c['tau_R'], c['lam'], c['nms']); del p0; TM['prop'] += time.time() - t1
                  t1 = time.time(); blocks = []; trunc = 0
                  for k, i in enumerate(I if a.stage == 'all' else []):
                      pre = M2.ev_text(blocks)[:-len('</evidence>')] + '  <event id="E%d">\n    <start>%s</start>\n    <end>%s</end>\n    <description>' % (k + 1, C[i][0], C[i][1])
                      b, _, _ = G.encode(r, pre, with_target=False)
                      g = G.lm.generate(**b, max_new_tokens=a.max_desc, do_sample=False, stop_strings=['</description>'], tokenizer=tok); G.lm.model.rope_deltas = None
                      txt = tok.decode(g[0, b['input_ids'].shape[1]:], skip_special_tokens=True)
                      if '</description>' in txt: txt = txt[:txt.index('</description>')]
                      else: trunc += 1
                      txt = ' '.join(txt.replace('<', ' ').split()) or 'unspecified interaction'
                      blocks.append(dict(id='E%d' % (k + 1), start=C[i][0], end=C[i][1], description=txt))
                  g2i = dict(n_cand=N, **ci, selected=I, F=round(Fv, 4), **si, n_patch=int(prob.shape[0]), cands=C)
                  if a.diag: g2i.update(p=[round(x, 4) for x in pu], pos=[round(x, 4) for x in out['pos'].sigmoid().float().cpu().tolist()], bprob=[round(float(x), 3) for x in prob], rho=[[i, j, round(rho[i][j], 4)] for i in range(N) for j in range(i + 1, N)])
                  TM['desc'] += time.time() - t1
                  if a.stage == 'select': P[q] = dict(evidence=[], actions=[], relations=[], g2=g2i); continue
                t1 = time.time()
                d = dict(evidence=[dict(b) for b in blocks], actions=[], relations=[])
                if blocks:
                    p = M2.lm_pass(G, r, blocks, ce=False); reps = M2.event_reps_on(G, p, blocks)
                    for k, e in enumerate(blocks): d['actions'].append(readout(H, p, reps, k, e))
                    for (i_, j_), lg in G.rel_logits(dict(p, events=blocks), reps):
                        pr = lg.float().softmax(-1).tolist(); y = int(lg.argmax()); d.setdefault('rel_probs', []).append([blocks[i_]['id'], blocks[j_]['id']] + [round(x, 4) for x in pr])
                        if y in (1, 2): d['relations'].append(dict(source=blocks[i_]['id'], target=blocks[j_]['id'], type='causes' if y == 1 else 'enables'))
                TM['heads'] += time.time() - t1
                d['g2'] = dict(g2i, desc_truncated=trunc)
            except Exception as ex:
                import traceback; traceback.print_exc(); d = dict(evidence=[], actions=[], relations=[], error=str(ex)[:300])
            P[q] = d
            print(RK, n_, len(Q), q, 'sel', len(d['evidence']), 'cands', d.get('g2', {}).get('n_cand'), '%.0fs' % (time.time() - t0), {k: round(v, 1) for k, v in TM.items()}, flush=True)
    with open(part, 'x') as f: json.dump(P, f)
    print('rank', RK, 'done', len(P), 'time %.0fs' % (time.time() - t0), 'per q', {k: round(v / max(len(Q), 1), 2) for k, v in TM.items()}, flush=True)


@torch.no_grad()
def readout(H, p, reps, i, e, thr=.5):
    """f_S readout of one event + objectness threshold: [{tau, tokens, entities [{role, box}]}]"""
    ROLES = ('hand', 'tool', 'target'); idx = reps[i][0]
    if not idx: return []
    a, ob, ml = H.action_queries(p['V'], p['hq'], reps[i][1], idx, p['ts'], e); pr = ob.sigmoid(); ms = ml.sigmoid(); res = []
    for k in range(len(a)):
        if float(pr[k]) < thr: continue
        tau = idx[int(ms[k].argmax())]; Sl = H.slots(p['V'][tau], p['hq'], a[k:k + 1]); ents = []
        if 'shared' in Sl:
            z, b, q, rl = Sl['shared']
            for n in range(b.shape[1]):
                if float(q[0, n].sigmoid()) >= thr: ents.append(dict(role=ROLES[int(rl[0, n].argmax())], box=[float(v) * 1000 for v in b[0, n].tolist()]))
        for r in (ROLES if 'shared' not in Sl else ()):
            z, b, q = Sl[r]
            for n in range(b.shape[1]):
                if float(q[0, n].sigmoid()) >= thr: ents.append(dict(role=r, box=[float(v) * 1000 for v in b[0, n].tolist()]))
        res.append(dict(tau=int(tau), tokens=[int(idx[j]) for j in range(len(idx)) if float(ms[k, j]) >= thr] or [int(tau)], entities=ents))
    return res


if __name__ == '__main__':
    if sys.argv[1] == '--merge': merge(sys.argv[2], int(sys.argv[3])); sys.exit(0)
    p = argparse.ArgumentParser(); p.add_argument('ckpt'); p.add_argument('rows'); p.add_argument('qids'); p.add_argument('out')
    for k in ('tau_E', 'tau_R', 'lam', 'thr_b'): p.add_argument('--' + k, type=float)
    p.add_argument('--k_max', type=int); p.add_argument('--n_max', type=int); p.add_argument('--max_desc', type=int, default=96); p.add_argument('--diag', type=int, default=1)
    p.add_argument('--stage', default='all', choices=['all', 'select', 'heads'], help='select: proposals + selection only; heads: blocks from --desc (externally generated descriptions) + --sel')
    p.add_argument('--desc', default=''); p.add_argument('--sel', default='')
    main(p.parse_args())
