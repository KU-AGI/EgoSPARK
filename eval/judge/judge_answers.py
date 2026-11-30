"""Answer judge runner: judges the answers of one model against the reference answers with judge.py and writes the verdict
files the scorers read.

Predictions (--preds; --format, default: a directory or .jsonl file -> reply, a .json file -> answers):
  reply    the common JSON reply format of the MLLM baselines: a predictions directory (preds_*.jsonl) or one .jsonl file, one
           {question_id, reply} per line (the first line of a question wins); the answer is json_repair.answer_of(reply), so a
           reply without a recoverable answer is empty
  answers  SPARK-G's answering-module output, spark_g/test_answer_eval.py answers_<cond>.json [{q, pred, ...}]; the answer is pred
References (--refs): a questions json [{question_id, question, answer, ...}] or the Hugging Face eval.jsonl (question_id, question,
  answer); default <test_gt_root>/test_questions.json. Predictions of questions outside the references (or outside --questions) are
  skipped.
Rules (judge.classify): an empty answer is incorrect; a bare yes / no answer to a bare yes / no reference is decided by string match;
  every other answer goes to the LLM judge (judge.Judge: prompt, request settings and cache unchanged). Cached verdicts are never sent
  again; a failed LLM call leaves the verdict empty (scored as incorrect; rerun to retry).
Outputs (at least one of --judge_dir / --verdicts):
  --judge_dir D  D/judge/judge_gpt-oss-120b/verdicts.json {"meta", "verdicts": [{cond, qid, question, gt, pred, method, correct,
                 reason}]}, the file g1_rescore_gemini.py reads (run spec [preds dir, D, cond]); rows of other conditions already in
                 the file are kept, so several models can share one judge dir. Default cache: D/judge/judge_gpt-oss-120b/judge_cache.jsonl
  --verdicts F   {question_id: true / false} of the judged answers, the file g1_rescore_native.py reads as
                 <pred json without .json>.verdicts.json. Default cache (without --judge_dir): judge_cache.jsonl next to F
  summary        printed (and written to --summary): predictions, judged, correct, accuracy = correct / predictions, failed, methods,
                 LLM items taken from the cache / sent. The scorers' Acc divides by the scored question list instead.
Judge defaults = the paper's (Table 3): GPT-OSS-120B (served model name gpt-oss-120b) at --base_url, temperature 0, max_tokens 4096,
reasoning_effort low, 32 workers, 3 retries, 300 s timeout. --cache_only judges from the cache alone (no requests are sent).
  python judge_answers.py --preds runs/Base2B --cond Base2B --judge_dir judge_root --refs eval.jsonl
  python judge_answers.py --preds answers/answers_pred.json --cond SPARK-G --verdicts pred_test.verdicts.json --refs eval.jsonl
"""
import argparse
import collections
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scoring'))   # json_repair
sys.path.insert(0, HERE)                                    # judge
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))  # repo root
from egospark_paths import path  # noqa: E402
from json_repair import answer_of  # noqa: E402
from judge import Judge, classify  # noqa: E402

SUB = os.path.join('judge', 'judge_gpt-oss-120b')   # sub-directory of a judge dir read by g1_rescore_gemini.py


def load_refs(p):
    """{question_id: record} from a json list or a jsonl file"""
    with open(p) as f:
        txt = f.read()
    try:
        data = json.loads(txt)
        rows = data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        rows = [json.loads(l) for l in txt.splitlines() if l.strip()]
    return {r['question_id']: r for r in rows}


def load_answers(p, fmt):
    """{question_id: answer text}"""
    out = {}
    if fmt == 'reply':
        files = sorted(glob.glob(os.path.join(p, 'preds_*.jsonl'))) if os.path.isdir(p) else [p]
        for fn in files:
            with open(fn) as f:
                for l in f:
                    try:
                        r = json.loads(l)
                    except json.JSONDecodeError:
                        continue
                    q = r.get('question_id') if isinstance(r, dict) else None
                    if q is not None and q not in out:      # first line of a question wins
                        out[q] = answer_of(r.get('reply') or '')
    else:
        with open(p) as f:
            for r in json.load(f):
                out[r['q']] = r.get('pred') or ''            # a later record of a question wins
    return out


def main(a):
    if not a.judge_dir and not a.verdicts:
        sys.exit('give --judge_dir and / or --verdicts')
    fmt = a.format or ('reply' if os.path.isdir(a.preds) or a.preds.endswith('.jsonl') else 'answers')
    refs = load_refs(a.refs or path('test_gt_root', 'test_questions.json'))
    keep = set(json.load(open(a.questions))) if a.questions else None
    ans = load_answers(a.preds, fmt)
    items = [dict(cond=a.cond, qid=q, question=refs[q]['question'], gt=refs[q]['answer'], pred=p)
             for q, p in sorted(ans.items()) if q in refs and (keep is None or q in keep)]
    cfg = dict(judge_model=a.model, base_url=a.base_url, temperature=a.temperature, max_completion_tokens=a.max_tokens,
               workers=a.workers, retries=a.retries, timeout=a.timeout, reasoning_effort=a.reasoning_effort or None,
               chat_template_kwargs=({'enable_thinking': False} if a.no_thinking else None))
    jd = os.path.join(a.judge_dir, SUB) if a.judge_dir else None
    cache = a.cache or os.path.join(jd or os.path.dirname(os.path.abspath(a.verdicts)), 'judge_cache.jsonl')
    os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
    J = Judge(cfg, cache)
    todo = []
    for it in items:
        it['method'], v = classify(it['gt'], it['pred'])
        it['correct'] = None if v is None else v == 'correct'
        it['reason'] = None
        if v is None:
            todo.append(it)
    qa = [(it['question'], it['gt'], it['pred']) for it in todo]
    cached = sum(J.key(*x) in J.cache for x in qa)
    res = [J.cache.get(J.key(*x)) for x in qa] if a.cache_only else J.judge_all(qa)
    for it, x in zip(todo, res):
        it['correct'] = None if not x or not x.get('verdict') else x['verdict'] == 'correct'
        it['reason'] = (x or {}).get('reason') or (x or {}).get('error')
    n_ok = sum(it['correct'] is True for it in items)
    summary = dict(cond=a.cond, preds=a.preds, format=fmt, predictions=len(items), judged=sum(it['correct'] is not None for it in items),
                   correct=n_ok, accuracy=round(n_ok / len(items), 6) if items else None, failed=sum(it['correct'] is None for it in items),
                   methods=dict(collections.Counter(it['method'] for it in items)), llm_items=len(todo), llm_from_cache=cached,
                   llm_sent=0 if a.cache_only else len(todo) - cached, judge=dict(model=a.model, base_url=a.base_url,
                   reasoning_effort=a.reasoning_effort, no_thinking=a.no_thinking, cache_only=a.cache_only))
    if jd:
        vf = os.path.join(jd, 'verdicts.json')
        old = json.load(open(vf)) if os.path.exists(vf) else {}
        rows = [v for v in old.get('verdicts', []) if v.get('cond') != a.cond] + items
        meta = old.get('meta') if isinstance(old.get('meta'), dict) and 'conds' in old.get('meta') else {'conds': {}}
        meta['conds'][a.cond] = summary
        os.makedirs(jd, exist_ok=True)
        with open(vf, 'w') as f:
            json.dump(dict(meta=meta, verdicts=rows), f, ensure_ascii=False)
    if a.verdicts:
        os.makedirs(os.path.dirname(os.path.abspath(a.verdicts)), exist_ok=True)
        with open(a.verdicts, 'w') as f:
            json.dump({it['qid']: it['correct'] for it in items if it['correct'] is not None}, f)
    if a.summary:
        with open(a.summary, 'w') as f:
            json.dump(summary, f, indent=1)
    print(json.dumps(summary))
    if summary['failed']:
        print('warning: {} answers without a verdict (scored as incorrect); rerun to retry'.format(summary['failed']), file=sys.stderr)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Judge the answers of one model and write the verdict files of the scorers (see the module docstring).')
    p.add_argument('--preds', required=True, help='predictions: preds dir / .jsonl (reply format) or answers_<cond>.json (SPARK-G)')
    p.add_argument('--format', choices=['reply', 'answers'], default=None, help='prediction format (default: from --preds)')
    p.add_argument('--cond', required=True, help='judge condition name (the third element of the g1_rescore_gemini.py run spec)')
    p.add_argument('--refs', default=None, help='questions json or eval.jsonl with question_id, question, answer (default: <test_gt_root>/test_questions.json)')
    p.add_argument('--questions', default=None, help='optional JSON list of question ids: judge only these')
    p.add_argument('--judge_dir', default=None, help='write <judge_dir>/judge/judge_gpt-oss-120b/verdicts.json (g1_rescore_gemini.py)')
    p.add_argument('--verdicts', default=None, help='write {question_id: true/false} here (g1_rescore_native.py: <pred json without .json>.verdicts.json)')
    p.add_argument('--summary', default=None, help='also write the summary json here')
    p.add_argument('--cache', default=None, help='judge cache jsonl (default: in the judge dir, else next to --verdicts)')
    p.add_argument('--cache_only', action='store_true', help='use cached verdicts only, send no request')
    p.add_argument('--base_url', default='http://localhost:8000/v1', help='OpenAI-compatible endpoint of the judge')
    p.add_argument('--model', default='gpt-oss-120b', help='served model name of the judge')
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--max_tokens', type=int, default=4096, help='max_completion_tokens of a judge request')
    p.add_argument('--reasoning_effort', default='low', help="reasoning effort of the judge ('' = not sent)")
    p.add_argument('--no_thinking', action='store_true', help='chat_template_kwargs enable_thinking false (a judge with a thinking switch)')
    p.add_argument('--workers', type=int, default=32)
    p.add_argument('--retries', type=int, default=3)
    p.add_argument('--timeout', type=int, default=300)
    main(p.parse_args())
