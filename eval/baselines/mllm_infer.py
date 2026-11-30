"""Non-Qwen open-source MLLM baselines under the JSON evidence task (Table 3).
Principle (paper): every general-purpose MLLM gets the same task definitions and output requirements (system prompt e2e_v3j_json,
user text 'Question: ...'); only the chat template, the visual input path and documented output syntax follow each model.
Outputs are converted deterministically to the common schema (no adapter adds semantic predictions).
  - frames: the same 4 fps context frames as the Qwen rows (src.data.video.load_video / context_frames), each with its time
    in the clip; models that take frames as images get 'Frame i (t s):' labels; a model whose context cannot hold them all gets a
    uniform subset (MAX_FRAMES, recorded per question).
  - prompt: e2e_v3j_json with the Qwen-specific phrase 'timestamp of the temporal patch' -> 'timestamp of the frame' (frame inputs).
  - decoding: greedy, max_tokens 8192, seed 0, thinking off where the template has it.
  - output: preds_0.jsonl {question_id, reply (normalized), raw, finish_reason, frames, ...}; normalization = strip thinking /
    model box tokens; box order per --box_order (xyxy for every model in the paper: from the model documentation or checked on
    training-split examples, never on evaluation questions).
Adapters: glm4v (GLM-4.6V-Flash: native video input with frame times), gemma4 (Gemma-4-31B-it: timestamped images),
internvl (InternVL3.5-38B and InternVL3.5-241B-A28B: timestamped 448x448 single-tile images, as in the C2/C4 integrity check).
Questions json: [{question_id, question, video_path}].
Optional environment variables (throughput only, greedy outputs unchanged): MLLM_MAX_SEQS (vLLM max_num_seqs), MLLM_BATCH (questions
per generate call), MLLM_ENGINE_JSON (extra vLLM engine kwargs as JSON).
  python mllm_infer.py <adapter> <model dir> <questions json> <out dir> [--tp N] [--box_order xyxy|yxyx] [--limit N]"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))  # repo root (src/)
from src.data.prompts import SYSTEM_PROMPTS  # noqa: E402
from src.data.video import load_video  # noqa: E402

MAX_FRAMES = {'glm4v': 400, 'gemma4': 400, 'internvl': 112}
MAX_LEN = {'glm4v': 131072, 'gemma4': 131072, 'internvl': 40960}
# Gemma 4 frames at its documented video-frame budget (70 soft tokens/frame = the model's own video_processor default; model card:
# lower budgets for video understanding). The image default (280/frame, ~65k-token prompts) ran ~270 s/question on 2 H100 (TRITON_ATTN),
# too slow for the evaluation set; frames / times / prompt unchanged.
GEMMA_SOFT_TOKENS = 70
SYSTEM = SYSTEM_PROMPTS['e2e_v3j_json'].replace('timestamp of the temporal patch', 'timestamp of the frame')
assert SYSTEM != SYSTEM_PROMPTS['e2e_v3j_json']


def frames_of(q, cap):
    fr, meta = load_video({'video_path': q['video_path'], 'mask_mode': None}, 4.0)
    ids = list(meta['frames_indices'])
    if len(ids) > cap:
        sel = np.linspace(0, len(ids) - 1, cap).round().astype(int)
        fr = fr[sel]; ids = [ids[i] for i in sel]
    times = [i / meta['fps'] for i in ids]
    meta = dict(meta, frames_indices=ids)
    return fr, meta, times


def normalize(text, box_order):
    t = re.sub(r'<think>.*?</think>', '', text, flags=re.S)
    t = t.replace('<|begin_of_box|>', '').replace('<|end_of_box|>', '')
    if box_order == 'yxyx':   # documented native order of the model; deterministic swap into the common [x1,y1,x2,y2]
        def sw(m):
            v = [s.strip() for s in m.group(1).split(',')]
            return '"box": [{}, {}, {}, {}]'.format(v[1], v[0], v[3], v[2]) if len(v) == 4 else m.group(0)
        t = re.sub(r'"box"\s*:\s*\[([^\]]*)\]', sw, t)
    return t.strip()


def main(a):
    os.makedirs(a.out, exist_ok=True)
    of = os.path.join(a.out, 'preds_0.jsonl')
    done = {json.loads(l)['question_id'] for l in open(of)} if os.path.exists(of) else set()
    qs = [q for q in json.load(open(a.questions)) if q['question_id'] not in done][:a.limit or None]
    print('todo', len(qs), flush=True)
    if not qs:
        return
    from transformers import AutoProcessor, AutoTokenizer
    from vllm import LLM, SamplingParams
    ad = a.adapter; eng = dict(tensor_parallel_size=a.tp, max_model_len=MAX_LEN[ad], gpu_memory_utilization=a.gpu_util, seed=0,
                               enable_prefix_caching=False, max_num_seqs=int(os.environ.get('MLLM_MAX_SEQS', 0)) or (16 if a.adapter == 'gemma4' else 8))   # env override (throughput), default unchanged
    if a.moe_backend:
        eng['moe_backend'] = a.moe_backend
    if os.environ.get('MLLM_ENGINE_JSON'):
        eng.update(json.loads(os.environ['MLLM_ENGINE_JSON']))   # kernel workarounds of a particular cluster (e.g. graphs without custom/fused all-reduce)
    if a.enforce_eager:
        eng['enforce_eager'] = True
    if a.quantization:
        eng['quantization'] = a.quantization   # 'fp8': online FP8 for InternVL3.5-241B-A28B on 4 x 96 GB GPUs (BF16 449 GB does not fit)
    if ad == 'glm4v':
        proc = AutoProcessor.from_pretrained(a.model)
        llm = LLM(a.model, limit_mm_per_prompt={'video': 1, 'image': 0}, **eng)
    elif ad == 'gemma4':
        proc = AutoProcessor.from_pretrained(a.model)
        eng['attention_backend'] = 'TRITON_ATTN'   # vllm_flash_attn's CuTe path needs the 'cutlass' package; the Gemma 4 setting used for the paper
        llm = LLM(a.model, limit_mm_per_prompt={'image': MAX_FRAMES[ad], 'video': 0}, **eng)
    else:
        tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
        llm = LLM(a.model, trust_remote_code=True, limit_mm_per_prompt={'image': MAX_FRAMES[ad]}, **eng)
    sp = SamplingParams(temperature=0.0, max_tokens=8192, seed=0)
    settings = dict(adapter=ad, model=a.model, system='e2e_v3j_json (temporal patch -> frame)', context_fps=4.0, max_frames=MAX_FRAMES[ad],
                    max_model_len=MAX_LEN[ad], decoding='greedy, max_tokens 8192, seed 0', box_order=a.box_order, tp=a.tp, quantization=a.quantization)
    if ad == 'gemma4':
        settings['soft_tokens_per_frame'] = GEMMA_SOFT_TOKENS
    json.dump(settings, open(os.path.join(a.out, 'settings.json'), 'w'), indent=1)
    B = int(os.environ.get('MLLM_BATCH', 0)) or (40 if ad == 'gemma4' else 4)   # env override (throughput); greedy decoding, default unchanged
    for i in range(0, len(qs), B):
        batch = qs[i:i + B]; reqs = []; info = []
        for q in batch:
            fr, meta, times = frames_of(q, MAX_FRAMES[ad]); user = 'Question: ' + q['question']
            if ad == 'glm4v':
                msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': user}]}]
                prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                md = dict(fps=meta['fps'], frames_indices=meta['frames_indices'], total_num_frames=meta['total_num_frames'],
                          duration=meta['duration'], width=meta['width'], height=meta['height'], do_sample_frames=False)
                reqs.append({'prompt': prompt, 'multi_modal_data': {'video': (fr, md)}, 'mm_processor_kwargs': {'do_sample_frames': False}})
            elif ad == 'gemma4':
                from PIL import Image
                content = []
                for k, (f, t) in enumerate(zip(fr, times)):
                    content += [{'type': 'text', 'text': 'Frame {} ({:.1f}s):'.format(k + 1, t)}, {'type': 'image'}]
                content.append({'type': 'text', 'text': user})
                msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': content}]
                prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                reqs.append({'prompt': prompt, 'multi_modal_data': {'image': [Image.fromarray(f) for f in fr]},
                             'mm_processor_kwargs': {'max_soft_tokens': GEMMA_SOFT_TOKENS}})
            else:
                from PIL import Image
                text = ''.join('Frame{} ({:.1f}s): <image>\n'.format(k + 1, t) for k, t in enumerate(times)) + user
                prompt = tok.apply_chat_template([{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': text}], tokenize=False, add_generation_prompt=True)
                reqs.append({'prompt': prompt, 'multi_modal_data': {'image': [Image.fromarray(f).resize((448, 448), Image.BICUBIC) for f in fr]}})
            info.append(dict(frames=len(fr), fps_eff=round(len(fr) / meta['duration'], 3)))
        t0 = time.time(); outs = llm.generate(reqs, sp, use_tqdm=False)
        with open(of, 'a') as fo:
            for q, inf, o in zip(batch, info, outs):
                c = o.outputs[0]
                fo.write(json.dumps(dict(question_id=q['question_id'], reply=normalize(c.text, a.box_order), raw=c.text, finish_reason=c.finish_reason,
                                         tokens=len(c.token_ids), prompt_tokens=len(o.prompt_token_ids), **inf)) + '\n')
        print('[{}] {}/{} ({:.0f}s)'.format(time.strftime('%T'), i + len(batch), len(qs), time.time() - t0), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('adapter', choices=['glm4v', 'gemma4', 'internvl']); p.add_argument('model'); p.add_argument('questions'); p.add_argument('out')
    p.add_argument('--tp', type=int, default=1); p.add_argument('--box_order', default='xyxy', choices=['xyxy', 'yxyx'])
    p.add_argument('--gpu_util', type=float, default=0.85); p.add_argument('--limit', type=int, default=0)
    p.add_argument('--quantization', default=None)   # vLLM quantization; 'fp8' for InternVL3.5-241B-A28B in the paper
    p.add_argument('--enforce_eager', action='store_true')   # no CUDA graphs (where an all-reduce fusion fails under CUDA graphs)
    p.add_argument('--moe_backend', default='')   # vLLM MoE kernel backend (where the default kernel is unsupported by the CUDA driver)
    main(p.parse_args())
