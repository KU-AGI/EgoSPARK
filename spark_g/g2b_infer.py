"""SPARK-G grounder (g2b) inference: video + question ONLY (rows reduced to the input whitelist; after setup an open() guard refuses GT / candidate-GT
paths). RANK / WORLD_SIZE shard the question list -> <out>.part<r>.json; merge: python g2b_infer.py --merge <out> <n parts>.
stage select (selection-level evaluation): pass 1 -> proposals at the checkpoint's calibrated thr_b -> candidate tokens -> pass-2 prefix (KV
  cache) -> forced greedy pointer paths (END recorded, applied later with the END bias): combined (content + prior), content-only, prior-only
  (time-only prior pointer on the SAME pool); with --shuf <map json> also the same pool with the question of another recording (combined,
  content-only); with --order_diag 1 also the reversed candidate order (combined). Output per question: candidates, thr_b, boundary probs,
  paths, step-0 scores, quality q_j.
stage full: one mode (--mode combined|content) and one END bias (--end_bias) -> selection -> cached greedy descriptions with the selected
  timestamps forced (chronological blocks, stop '</description>', max 96 tokens; each event re-feeds the evidence prefix on a copy of the
  post-selection cache) -> one pass-2 forward over the full sequence -> f_S readout (g2_infer.readout) and f_R (argmax) ->
  {qid: {evidence, actions, relations, rel_probs, g2b}} (the prediction format scored by eval/scoring and read by the answering module).
  The paper setting: --stage full --mode combined --end_bias -2.25.
python g2b_infer.py <ckpt> <rows (jsonl or json list, stage_g.read_rows)> <qids (stage_g.read_qids)> <out json> --stage select|full [...]"""
import argparse, builtins, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KEEP = ('question_id', 'question', 'user_text', 'video', 'video_path', 'fps', 'frame_ids', 'num_frames', 'mask_spec', 'dataset', 'type')
FORBID = ('gt_v3j', '/gebd/', 'caption_merge', 'clip_seg', 'candgt', 'stage2_merged', 'stage2_local', 'ftaux', '/labels', 'cand_gt', 'cand_units', 'g2_data', 'g2b_data', 'split_')


def guard():
    o = builtins.open
    def g(f, *x, **k):
        if isinstance(f, (str, os.PathLike)) and any(s in os.fspath(f) for s in FORBID): raise PermissionError('g2b_infer: forbidden input ' + os.fspath(f))
        return o(f, *x, **k)
    builtins.open = g


def merge(out, n):
    M = {}
    for k in range(n): M.update(json.load(open(out + '.part%d.json' % k)))
    with open(out, 'x') as f: json.dump(M, f)
    print('merged', len(M), 'errors', sum('error' in v for v in M.values()))


def main(a):
    import g2_model as M2, g2b_model as GB, g2_infer as GI, stage_g as SG
    assert 'g2b_data' not in sys.modules and 'g2_data' not in sys.modules
    WS, RK = int(os.environ.get('WORLD_SIZE', 1)), int(os.environ.get('RANK', 0))
    FC = json.load(open(a.force_cands)) if a.force_cands else {}
    want = set(SG.read_qids(a.qids)); SH = json.load(open(a.shuf)) if a.shuf else {}; need = want | set(SH.values()); R = {}
    for r in SG.read_rows(a.rows, need):   # jsonl or json list (stage_g.read_rows)
        if r['question_id'] not in R: R[r['question_id']] = {k: r[k] for k in KEEP if k in r}
    S = torch.load(a.ckpt, map_location='cpu', weights_only=False); pc = dict(S['pcfg']); thr = S.get('thr_b') if a.thr_b is None else a.thr_b
    assert thr is not None, 'checkpoint has no calibrated thr_b'; pc['thr_b'] = thr
    m = GB.G2b(S['cfg'], pc); m.load_ckpt(a.ckpt); G, H, PS = m.G, m.H, m.PS; G.eval(); H.eval(); PS.eval(); c = PS.cfg
    _lv = SG.load_video; cache = {}
    def lv(r, fps, *x, **k):
        key = (r.get('video_path'), fps)
        if key not in cache: cache.clear(); cache[key] = _lv(r, fps, *x, **k)
        return cache[key]
    SG.load_video = lv
    guard()
    Q = sorted(want & set(R))[RK::WS]; part = a.out + '.part%d.json' % RK; P = {}; t0 = time.time()
    with torch.no_grad():
        for n_, q in enumerate(Q):
            r = R[q]
            try:
                p0 = M2.lm_pass(G, r, [], ce=False); V1, ts, T = p0['V'], p0['ts'], p0['T']; bprob = PS.boundary(V1.float().mean((1, 2)), ts).sigmoid().float().cpu().numpy(); del p0
                C, ci = M2.propose(bprob, ts, T, c)
                if not C: C = [(0., round(T, 1))]
                if FC: C = [tuple(x) for x in FC[q]]; ci = {}   # --force_cands (eval-side oracle: given intervals, all selected)
                E = PS.cand_emb(V1, ts, C, T, bprob)
                def run(rr, CC, EE, modes):
                    pre = GB.pass2(G, PS, m.inj, rr, CC, EE, [], None, ce=False, cache=True); out = {}
                    for md in modes:
                        if md == 'prior' and PS.prior is None: continue
                        if md == 'content' and PS.prior is None: continue   # = combined
                        out[md] = GB.decode_forced(G, PS, pre, CC, T, EE, md, c['k_max'], c['nms'], a.rerank)
                    qv = PS.quality(pre['Z']).sigmoid().float().cpu().tolist(); G.lm.model.rope_deltas = None; return out, qv, pre
                if a.stage == 'select':
                    rec, qv, _ = run(r, C, E, ('combined', 'content', 'prior')); d = dict(C=C, thr_b=thr, n_patch=len(ts), T=T, ts=[round(float(x), 3) for x in ts], bprob=[round(float(x), 3) for x in bprob], paths=rec, q=[round(x, 4) for x in qv], **{k: v for k, v in ci.items()})
                    if SH:
                        r2 = dict(r, question=R[SH[q]]['question'], user_text=R[SH[q]].get('user_text')); rec2, _, _ = run(r2, C, E, ('combined', 'content')); d['paths_shuf'] = rec2; d['shuf_q'] = SH[q]
                    if a.order_diag and len(C) > 1:
                        perm = list(range(len(C)))[::-1]; rec3, _, _ = run(r, [C[i] for i in perm], E[torch.as_tensor(perm, device=E.device)], ('combined',))
                        for v in rec3.values(): v['path'] = [perm[j] for j in v['path']]; v.pop('step0', None)
                        d['paths_rev'] = rec3
                    P[q] = d
                else:
                    if FC: _, qv, pre = run(r, C, E, ()); sel = list(range(len(C)))
                    else:
                        out, qv, pre = run(r, C, E, (a.mode,)); rec = out[a.mode]; sel = GB.apply_end_bias(rec, a.end_bias)
                    cs = pre['cache']
                    for j in sel: _, cs = GB.step_embed(G, cs, PS.feed(E[j]))
                    blocks = []; trunc = 0; order = sorted(sel, key=lambda j: (C[j][0], C[j][1]))
                    for k, j in enumerate(order):
                        pre_txt = '</select>\n' + M2.ev_text(blocks)[:-len('</evidence>')] + '  <event id="E%d">\n    <start>%s</start>\n    <end>%s</end>\n    <description>' % (k + 1, C[j][0], C[j][1])
                        lg, cc = GB.feed_ids(G, GB.copy.deepcopy(cs), G.P.tokenizer(pre_txt, add_special_tokens=False).input_ids)
                        txt, tr, _, _, _ = GB.greedy_until(G, cc, lg, '</description>', a.max_desc); trunc += int(tr); del cc
                        blocks.append(dict(id='E%d' % (k + 1), start=C[j][0], end=C[j][1], description=' '.join(txt.replace('<', ' ').split()) or 'unspecified interaction'))
                    del cs, pre; G.lm.model.rope_deltas = None
                    d = dict(evidence=[dict(b) for b in blocks], actions=[], relations=[])
                    if blocks:
                        p = GB.pass2(G, PS, m.inj, r, C, E, sel, blocks, ce=False); reps = M2.event_reps_on(G, p, blocks)
                        rr = [(reps[k_][0], PS.rep_vis(p['V'], p['ts'], p['hq'], b_['start'], b_['end'])) for k_, b_ in enumerate(blocks)] if PS.cfg.get('rel_repr', 'full') == 'vis' else reps   # rel_repr 'vis': f_R reps
                        for k, e in enumerate(blocks): d['actions'].append(GI.readout(H, p, reps, k, e))
                        for (i_, j_), lg in G.rel_logits(dict(p, events=blocks), rr):
                            pr = lg.float().softmax(-1).tolist(); y = int(lg.argmax()); d.setdefault('rel_probs', []).append([blocks[i_]['id'], blocks[j_]['id']] + [round(x, 4) for x in pr])
                            if y in (1, 2): d['relations'].append(dict(source=blocks[i_]['id'], target=blocks[j_]['id'], type='causes' if y == 1 else 'enables'))
                    d['g2b'] = dict(C=C, sel=sel, mode=a.mode, end_bias=a.end_bias, thr_b=thr, desc_truncated=trunc)
                    P[q] = d
            except Exception as ex:
                import traceback; traceback.print_exc(); P[q] = dict(evidence=[], actions=[], relations=[], error=str(ex)[:300]); G.lm.model.rope_deltas = None
            print(RK, n_, len(Q), q, 'cands', len(P[q].get('C', P[q].get('g2b', {}).get('C', []))), '%.0fs' % (time.time() - t0), flush=True)
    with open(part, 'x') as f: json.dump(P, f)
    print('rank', RK, 'done', len(P), 'time %.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '--merge': merge(sys.argv[2], int(sys.argv[3])); sys.exit(0)
    p = argparse.ArgumentParser(); p.add_argument('ckpt'); p.add_argument('rows'); p.add_argument('qids'); p.add_argument('out')
    p.add_argument('--stage', default='select', choices=['select', 'full']); p.add_argument('--thr_b', type=float); p.add_argument('--rerank', type=float, default=0.)
    p.add_argument('--shuf', default=''); p.add_argument('--order_diag', type=int, default=0)
    p.add_argument('--mode', default='combined', choices=['combined', 'content', 'prior']); p.add_argument('--end_bias', type=float, default=0.); p.add_argument('--max_desc', type=int, default=96); p.add_argument('--force_cands', default='', help='eval-side oracle: {qid: [[s, e], ...]} used as candidates, all selected (full stage)')
    main(p.parse_args())
