"""Evidence-bottleneck answer training: the answering module of SPARK-G (bn_model.BN), LoRA_A initialised from the grounder checkpoint.
Multi-GPU torchrun. Trains LoRA_A on an evidence package only (no full video), arm 'full' (frames + crops + descriptions + relations)
or 'vis' (frames + crops + times); 'nodep' / 'nocrop' / 'evonly' = evidence-component ablations.
Training inputs: GT evidence of the questions in --train (GT dir --gt_dir), or with --train_rows the questions of that rows jsonl with the
grounder's PREDICTED evidence from --train_pred (the SPARK-G setting: g2b_infer.py --stage full output of the training questions; questions
without a prediction or with an error are skipped). Eval conditions on --eval lists: oracle, donor<k> (matched donor question's package),
shift<k> (own video, events at random times of the same length), pred / preddonor<k> / predshift<k> (predicted evidence from --eval_pred).
Checkpoints <out>/ckpt_ep<k>.pt ({'lora': LoRA_A tensors}); the final epoch is used.
  torchrun --standalone --nproc_per_node 4 bn_train.py <out> --g1_ckpt <grounder ckpt> --g1_kind g2b --train <list> --gt_dir <dir>
      --train_rows <rows jsonl> --train_pred <pred json> --arm full --eval_conds pred --epochs 3 --accum 1 --sys bn
"""
import argparse, datetime, json, math, os, random, sys, time
import torch, torch.distributed as dist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ec_model as EM, bn_model as BM, g1_data as GD
WS = int(os.environ.get('WORLD_SIZE', 1)); RK = int(os.environ.get('RANK', 0)); LR_ = int(os.environ.get('LOCAL_RANK', 0))
def allreduce_grads(params):
    if WS == 1: return
    has = torch.tensor([p.grad is not None for p in params], device='cuda', dtype=torch.float32); dist.all_reduce(has)
    gs = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]; flat = torch.cat([g.reshape(-1).float() for g in gs]); dist.all_reduce(flat); flat /= WS; o = 0
    for j, (p, g) in enumerate(zip(params, gs)):
        n = g.numel(); v = flat[o:o + n].view_as(g).to(g.dtype); o += n
        if has[j] == 0: p.grad = None
        elif p.grad is None: p.grad = v
        else: p.grad.copy_(v)
def items(lf, gd):
    It, rm = GD.load_items(json.load(open(lf)), gd); out = []
    for it in It:
        ts = [(t[2] + (t[3] if t[3] is not None else t[2])) / 2 for t in it['lab']['tokens']]
        out.append(dict(r=it['r'], S=EM.structure_from_gt(it['events'], it['rel'], ts), desc=[str(e.get('description', '')) for e in it['events']], q=it['r']['question_id'],
                        dur=float(it['events'][-1]['end']) - float(it['events'][0]['start']) if it['events'] else 0., vid=it['r'].get('video', it['r']['question_id'])))
    return out, rm
def pred_S(o):
    """grounder prediction of one question ({evidence, actions, relations}: g2b_infer.py --stage full output) -> (S, desc) in the
    structure_from_gt format used by bn_model"""
    ev, desc = [], []
    for i, e in enumerate(o.get('evidence') or []):
        acts = []
        for x in (o.get('actions') or [[]] * (i + 1))[i] if i < len(o.get('actions') or []) else []:
            mem = [(en['role'], [float(v) for v in en['box']]) for en in x['entities']]; tk = sorted(x['tokens']) or [x['tau']]
            acts.append(dict(tau=int(x['tau']), members=mem, counts=[sum(r == R for r, _ in mem) for R in ('hand', 'tool', 'target')], support=(tk[0], tk[-1], len(tk))))
        ev.append(dict(eidx=i, tokens=[], span=(float(e['start']), float(e['end'])), actions=acts)); desc.append(str(e.get('description', '')))
    ids = {e['id']: i for i, e in enumerate(o.get('evidence') or [])}
    rels = sorted((ids[r['source']], ids[r['target']], 0 if r['type'] == 'causes' else 1) for r in (o.get('relations') or []) if r.get('source') in ids and r.get('target') in ids and r['source'] != r['target'])
    return dict(events=ev, rels=rels), desc
def donors(E_):
    """per question: candidates of the same list from other videos, by |#events diff| then |duration diff| then qid (deterministic)"""
    return [sorted((j for j in range(len(E_)) if E_[j]['vid'] != x['vid']), key=lambda j: (abs(len(E_[j]['S']['events']) - len(x['S']['events'])), abs(E_[j]['dur'] - x['dur']), E_[j]['q']))[:3] for x in E_]
def main(a):
    if WS > 1: torch.cuda.set_device(LR_); dist.init_process_group('nccl', timeout=datetime.timedelta(hours=3))
    if RK == 0: os.makedirs(a.out, exist_ok=False)
    if WS > 1: dist.barrier()
    random.seed(a.seed); torch.manual_seed(a.seed)
    if a.train_rows:   # option: answer-module training questions from a rows jsonl, predicted evidence only (no grounding labels needed)
        T, trm = [], 0; PR = {}
        for f in a.train_pred: PR.update(json.load(open(f)))
        for l in open(a.train_rows):
            r = json.loads(l)
            if r['question_id'] not in PR or 'error' in PR[r['question_id']]: trm += 1; continue
            pS, pd = pred_S(PR[r['question_id']])
            T.append(dict(r=r, S=pS, desc=pd, q=r['question_id'], dur=0., vid=r.get('video', r['question_id']), pred_only=True))
    else:
        T, trm = items(a.train, a.gt_dir)
    m = BM.BN(a.g1_ckpt, arm=a.arm, sys_prompt=a.sys, grounder_kind=a.g1_kind)
    PT = {}
    for f in a.train_pred: PT.update(json.load(open(f)))   # predicted evidence of the training questions
    PE = {}
    for f in a.eval_pred: PE.update(json.load(open(f)))    # grounder predictions for the eval lists
    gtp = [float(x) for x in a.gt_prob.split(',')] if a.gt_prob else None
    lora = m.lora_a_params(); enc = []
    if a.load_ckpt:   # option: evaluate a trained answer LoRA (with --epochs 0) under new conditions, e.g. predicted evidence
        C = torch.load(a.load_ckpt, map_location='cpu'); named = dict(m.G.lm.named_parameters())
        with torch.no_grad():
            for n, v in C['lora'].items(): named[n].data.copy_(v.to(named[n].device, named[n].dtype))
    for p in lora + enc: p.requires_grad_(True)
    if WS > 1:
        with torch.no_grad():
            for p in lora + enc: dist.broadcast(p.data, 0)
    opt = torch.optim.AdamW([dict(params=lora, lr=a.lr_lora)] + ([dict(params=enc, lr=a.lr_enc)] if enc else []), weight_decay=0.)
    m.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); m.lm.train()
    log = dict(args=vars(a), n_train=len(T), train_removed=trm, world=WS, epochs=[]); step = 0; t0 = time.time()
    for ep in range(1, a.epochs + 1):
        order = list(range(len(T))); random.Random(a.seed + ep).shuffle(order); nper = len(order) // WS; order = order[RK * nper:(RK + 1) * nper]; tot = 0.; st = time.time()
        for bi, i in enumerate(order):
            x = T[i]; use_gt = x.get('pred_only') or gtp is None or x['q'] not in PT or random.Random(a.seed * 1000003 + ep * 7919 + sum(map(ord, x['q']))).random() < gtp[min(ep, len(gtp)) - 1]
            if use_gt: m.set_input(x['r'], x['S'], x['desc'], 'oracle')
            else: pS, pd = pred_S(PT[x['q']]); m.set_input(x['r'], pS, pd, 'oracle')
            loss = m.answer_loss(x['r'], None, 'intact'); (loss / a.accum).backward(); tot += float(loss)
            if (bi + 1) % a.accum == 0 or bi == len(order) - 1:
                allreduce_grads(lora + enc); torch.nn.utils.clip_grad_norm_(lora, 1.0)
                if enc: torch.nn.utils.clip_grad_norm_(enc, 1.0)
                opt.step(); opt.zero_grad(set_to_none=True); step += 1
        lt = torch.tensor([tot / max(len(order), 1)], device='cuda'); dist.all_reduce(lt) if WS > 1 else None
        e = dict(epoch=ep, steps=step, answer_ce=round(float(lt) / WS, 4), sec_epoch=round(time.time() - st), gain=None)
        if RK == 0:
            log['epochs'].append(e); print(json.dumps(e), flush=True); json.dump(log, open(os.path.join(a.out, 'log.json'), 'w'), indent=1)
            torch.save(dict(lora={n: p.detach().cpu() for n, p in m.G.lm.named_parameters() if n.endswith(('.A_a', '.B_a'))}, enc=None, args=vars(a), step=step), os.path.join(a.out, 'ckpt_ep%d.pt' % ep))
        if WS > 1: dist.barrier()
    m.lm.eval(); conds = tuple(a.eval_conds)
    for lf in a.eval:
        E_, _ = items(lf, a.gt_dir); name = os.path.basename(lf)[:-5]; DN = donors(E_)
        for c in conds:
            res = []
            for i in range(RK, len(E_), WS):
                x = E_[i]
                if c.startswith('donor'): d = E_[DN[i][int(c[5:])]]; m.set_input(d['r'], d['S'], d['desc'], 'donor')
                elif c.startswith('shift'): m.set_input(x['r'], x['S'], x['desc'], 'shift', seed=int(c[5:]) * 7919 + sum(map(ord, x['q'])))
                elif c.startswith('preddonor'):   # the matched donor question's PREDICTED package (reliance on predicted evidence)
                    d = E_[DN[i][int(c[9:])]]
                    if d['q'] not in PE: res.append(dict(q=x['q'], pred='', gt=x['r']['gt_answer'], missing_pred=True)); continue
                    pS, pd = pred_S(PE[d['q']]); m.set_input(d['r'], pS, pd, 'donor')
                elif c.startswith('pred'):   # predicted evidence of the grounder ('predshift<k>': same video, moved)
                    if x['q'] not in PE: res.append(dict(q=x['q'], pred='', gt=x['r']['gt_answer'], missing_pred=True)); continue
                    pS, pd = pred_S(PE[x['q']])
                    if c.startswith('predshift'): m.set_input(x['r'], pS, pd, 'shift', seed=int(c[9:]) * 7919 + sum(map(ord, x['q'])))
                    else: m.set_input(x['r'], pS, pd, 'oracle')
                else: m.set_input(x['r'], x['S'], x['desc'], 'oracle')
                pred, st = m.answer(x['r'], None, 'intact')
                res.append(dict(q=x['q'], pred=pred, gt=x['r']['gt_answer'], focus=m.last, **st))
            json.dump(res, open(os.path.join(a.out, f'part_{name}_{c}_{RK}.json'), 'w'))
            if WS > 1: dist.barrier()
            if RK == 0:
                allr = [y for k in range(WS) for y in json.load(open(os.path.join(a.out, f'part_{name}_{c}_{k}.json')))]
                json.dump(allr, open(os.path.join(a.out, f'answers_{name}_{c}.json'), 'w'), indent=0); print('eval', name, c, len(allr), flush=True)
    if RK == 0: print('done', a.out, 'total %.0fs' % (time.time() - t0), flush=True)
    if WS > 1: dist.destroy_process_group()
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--g1_ckpt', required=True); p.add_argument('--g1_kind', default='g1', choices=['g1', 'g2b'], help='g2b = init from a SPARK-G (g2b_train_ddp.py) grounder checkpoint'); p.add_argument('--train', required=True); p.add_argument('--gt_dir', required=True)
    p.add_argument('--eval', nargs='*', default=[]); p.add_argument('--arm', required=True, choices=('full', 'vis', 'nodep', 'nocrop', 'evonly')); p.add_argument('--train_pred', nargs='*', default=[]); p.add_argument('--eval_pred', nargs='*', default=[]); p.add_argument('--gt_prob', default=''); p.add_argument('--load_ckpt', default=''); p.add_argument('--train_rows', default=''); p.add_argument('--sys', default='a', choices=('a', 'bn'))
    p.add_argument('--eval_conds', nargs='*', required=True)
    p.add_argument('--epochs', type=int, default=3); p.add_argument('--accum', type=int, default=1); p.add_argument('--lr_lora', type=float, default=2e-4); p.add_argument('--lr_enc', type=float, default=3e-4); p.add_argument('--seed', type=int, default=0)
    main(p.parse_args())
