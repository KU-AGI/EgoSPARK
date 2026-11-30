"""Inference on the evaluation questions with vLLM: one reply per question, input as in SFT training. Used for the Qwen-family
baselines (Qwen3.5-2B / 9B, Qwen3.6-27B, Qwen3.8-27B, Qwen3.5-397B-A17B GPTQ-Int4) and the Joint SFT model of Table 3.

Input (src/ at the repo root): the video as 4 fps frame pairs (load_video, one timestamped temporal patch per 0.5 s),
the pixel budget --total_pixels (as the SFT config; lowered for a question whose prompt would not fit), the system
prompt (--system_prompt, a key of src/data/prompts.py) and the question, chat template with enable_thinking False.
Decoding: greedy by default (--temperature 0), so a run is reproducible.

Questions json (--questions): [{question_id, question, video_path, user_text (optional)}]; user_text is the verbatim user
message (default: USER_TEMPLATE of src/data/prompts.py). Table 3 used user_text 'Question: <question>' and
    --system_prompt e2e_v3j_json --max_tokens 8192 --max_model_len 40960 --max_num_seqs 32
    --json_schema eval/prompts/e2e_schema.json --gpu_memory_utilization 0.70

    bash run_inference.sh <model> <out_dir> [extra args]          # 8 GPUs, one shard each
    python inference.py --model M --out_dir D --shard i --num_shards n [--limit N]

Writes <out_dir>/preds_<shard>.jsonl, one line per question: question_id, reply, finish_reason, tokens,
total_pixels, prompt_tokens. A question already in the shard file is skipped (resume); the run's settings are
in <out_dir>/settings.json and a rerun with other settings stops.

Options for sampled rollouts on masked inputs (all off by default):
  a question record with mask_spec (and frame_ids, fps, num_frames: a role sample's input) is decoded with that mask
  as in SFT training; a record's request_id (default: question_id) keys resume and output, and type is copied to the output.
  --n N > 1 writes replies: [{reply, finish_reason, tokens}] per line instead of reply / finish_reason / tokens.
  --presence_penalty for the sampling of the Qwen3.5 model card (temperature 1.0, top_p 0.95, top_k 20, presence_penalty 1.5).
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))  # repo root (src/, egospark_paths)
from egospark_paths import path  # noqa: E402

KEYS = ('model', 'questions', 'system_prompt', 'temperature', 'top_p', 'top_k', 'max_tokens', 'seed', 'context_fps',
        'total_pixels', 'min_pixels', 'max_model_len')
OPTIONAL_DEFAULTS = {'n': 1, 'presence_penalty': 0.0}    # in settings.json only when set (older runs still resume)


def log(*a):
    print('[{}]'.format(time.strftime('%H:%M:%S')), *a, flush=True)


def rid(rec):
    return rec.get('request_id', rec['question_id'])


def main(args):
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from src.data.collator import PATCH_TEXT_TOKENS, prompt_text
    from src.data.prompts import SYSTEM_PROMPTS
    from src.data.video import load_video, video_tokens

    os.makedirs(args.out_dir, exist_ok=True)
    settings = {k: getattr(args, k) for k in KEYS}
    settings.update({k: getattr(args, k) for k, v in OPTIONAL_DEFAULTS.items() if getattr(args, k) != v})
    spath = os.path.join(args.out_dir, 'settings.json')
    if os.path.exists(spath):
        with open(spath) as f:
            old = json.load(f)
        if old != settings:
            sys.exit('{} holds a run with other settings: use a new --out_dir'.format(args.out_dir))
    elif args.shard == 0:
        with open(spath, 'w') as f:
            json.dump(settings, f, indent=1)
    with open(args.questions) as f:
        qs = sorted(json.load(f), key=rid)
    if args.limit:
        qs = qs[:args.limit]
    qs = [q for i, q in enumerate(qs) if i % args.num_shards == args.shard]
    path = os.path.join(args.out_dir, 'preds_{}.jsonl'.format(args.shard))
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {rid(json.loads(l)) for l in f if l.strip()}
    todo = [q for q in qs if rid(q) not in done]
    log('shard {}/{}: {} questions, {} done, {} to run'.format(args.shard, args.num_shards, len(qs), len(done), len(todo)))
    if not todo:
        return
    processor = AutoProcessor.from_pretrained(args.model)
    tok = processor.tokenizer
    im_end = tok.convert_tokens_to_ids('<|im_end|>')
    system = SYSTEM_PROMPTS[args.system_prompt]
    saved_prompt = os.path.join(args.model, 'sft_system_prompt.txt')
    role = args.system_prompt in ('sft_role_reasoning', 'sft_role_observation', 'sft_role_contact',
                                   'base_role_contact', 'base_role_contact_json', 'sft_freeform_contact',
                                   'sft_role_v3', 'sft_role_gta', 'sft_role_rtg', 'sft_temporal', 'sft_stage2')   # role/event trace formats
    if role and os.path.isfile(saved_prompt):
        with open(saved_prompt) as f:
            system = f.read()
    engine = {'tensor_parallel_size': args.tensor_parallel_size} if args.tensor_parallel_size > 1 else {}
    if args.max_num_seqs:
        engine['max_num_seqs'] = args.max_num_seqs
    if role:
        # Profile the encoder cache at the requested training video budget;
        # the base 2B processor's default can be smaller than this run's input.
        engine['mm_processor_kwargs'] = {'do_sample_frames': False,
                                        'size': {'longest_edge': args.total_pixels, 'shortest_edge': args.min_pixels}}
    if args.moe_backend:
        engine['moe_backend'] = args.moe_backend
    if args.engine_json:
        engine.update(json.loads(args.engine_json))
    llm = LLM(model=args.model, enforce_eager=args.enforce_eager, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
              limit_mm_per_prompt={'video': 1, 'image': 0}, seed=args.seed, enable_prefix_caching=False, **engine)
    so = {}
    if args.json_schema:   # option: JSON-schema constrained decoding (vLLM structured outputs); default off
        from vllm.sampling_params import StructuredOutputsParams
        with open(args.json_schema) as fh:
            so = {'structured_outputs': StructuredOutputsParams(json=json.load(fh))}
    sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                        presence_penalty=args.presence_penalty, max_tokens=args.max_tokens, seed=args.seed,
                        stop_token_ids=[im_end], **({'stop': args.stop, 'include_stop_str_in_output': True} if args.stop else {}), **so)
    with open(path, 'a') as out:
        for i in range(0, len(todo), args.batch):
            chunk, reqs, totals = todo[i:i + args.batch], [], []
            for q in chunk:
                if q.get('no_video'):   # option (text-only input): the text alone, no video input
                    prompt = prompt_text(processor, system, q['question'], q.get('user_text'), video=False)
                    reqs.append({'prompt': prompt})
                    totals.append(0)
                    continue
                if 'mask_spec' in q:     # a role sample's input: its frame_ids and mask, as in SFT training
                    frames, meta = load_video(q, args.context_fps)
                else:
                    frames, meta = load_video({'video_path': q['video_path'], 'mask_mode': None}, args.context_fps)
                    if args.frames_cache:   # option (reproducibility): pixels from <cache>/<video basename>.npy (same frame ids)
                        import numpy as np
                        cached = np.load(os.path.join(args.frames_cache, os.path.basename(q['video_path']) + '.npy'))
                        assert cached.shape == frames.shape, (q['question_id'], cached.shape, frames.shape)
                        frames = cached
                prompt = prompt_text(processor, system, q['question'], q.get('user_text'))   # user_text: verbatim user message (option)
                prompt += q.get('assistant_prefix', '')   # option (infill diagnostic): forced start of the reply
                n_text = len(tok(prompt, add_special_tokens=False).input_ids)
                budget = args.max_model_len - args.max_tokens - n_text - (len(frames) + 1) // 2 * PATCH_TEXT_TOKENS
                total = args.total_pixels
                n_vid = video_tokens(len(frames), meta['height'], meta['width'], total, args.min_pixels)
                if n_vid > budget:
                    total = max(args.min_pixels, int(total * max(budget, 1) / n_vid * 0.95))
                reqs.append({'prompt': prompt, 'multi_modal_data': {'video': (frames, dict(meta, do_sample_frames=False))},
                             'mm_processor_kwargs': {'do_sample_frames': False,
                                                     'size': {'longest_edge': int(total), 'shortest_edge': args.min_pixels}}})
                totals.append(total)
            outs = llm.generate(reqs, sp, use_tqdm=False)
            for q, total, o in zip(chunk, totals, outs):
                c = o.outputs[0]
                rec = {'question_id': q['question_id'], 'reply': q.get('assistant_prefix', '') + c.text, 'finish_reason': c.finish_reason,
                       'tokens': len(c.token_ids), 'total_pixels': total, 'prompt_tokens': len(o.prompt_token_ids)}
                if args.n > 1:
                    for k in ('reply', 'finish_reason', 'tokens'):
                        del rec[k]
                    rec['replies'] = [{'reply': c.text, 'finish_reason': c.finish_reason, 'tokens': len(c.token_ids)}
                                      for c in o.outputs]
                for k in ('request_id', 'type'):
                    if k in q:
                        rec[k] = q[k]
                out.write(json.dumps(rec, ensure_ascii=False) + '\n')
            out.flush()
            log('shard {}: {}/{}'.format(args.shard, min(i + args.batch, len(todo)), len(todo)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, help='model folder in HF format: a base model or the hf/ export of a fine-tuned model')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--questions', default=None, help='questions json (default: <test_gt_root>/test_questions.json)')
    p.add_argument('--system_prompt', default='sft_reasoning', help='src/data/prompts.py key')
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--top_p', type=float, default=1.0)
    p.add_argument('--top_k', type=int, default=-1)
    p.add_argument('--presence_penalty', type=float, default=OPTIONAL_DEFAULTS['presence_penalty'])
    p.add_argument('--n', type=int, default=OPTIONAL_DEFAULTS['n'], help='samples per question (> 1: replies list)')
    p.add_argument('--max_tokens', type=int, default=4096)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--context_fps', type=float, default=4.0)
    p.add_argument('--total_pixels', type=int, default=33554432, help='as the SFT config (data.video.total_pixels)')
    p.add_argument('--min_pixels', type=int, default=4096)
    p.add_argument('--max_model_len', type=int, default=24576)
    p.add_argument('--gpu_memory_utilization', type=float, default=0.9)
    p.add_argument('--max_num_seqs', type=int, default=0, help='vLLM max_num_seqs (0: vLLM default); hybrid-attention models may need fewer')
    p.add_argument('--tensor_parallel_size', type=int, default=1, help='GPUs per vLLM engine (a model too large for one GPU)')
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--stop', nargs='*', default=None, help='stop strings (kept in the reply), e.g. </event> for an infill diagnostic')
    p.add_argument('--frames_cache', default='', help='option: decoded frames <dir>/<video basename>.npy used instead of the decoded pixels')
    p.add_argument('--json_schema', default='', help='option: JSON schema file; constrains the reply to valid JSON of that schema')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--num_shards', type=int, default=1)
    p.add_argument('--engine_json', default='', help='option: extra vLLM engine kwargs as JSON (kernel workarounds of a particular cluster); default none')
    p.add_argument('--moe_backend', default='', help='option: vLLM MoE kernel backend (where the default kernel is unsupported by the CUDA driver)')
    p.add_argument('--enforce_eager', action='store_true', help='option: no CUDA graphs (where an all-reduce fusion fails under CUDA graphs)')
    args = p.parse_args()
    args.questions = args.questions or path('test_gt_root', 'test_questions.json')
    main(args)
