[← EgoSPARK](../README.md)

# Evaluation

Run the commands from the repository root, after the [setup](../README.md#setup) of the main README.

Zero-shot baselines, the LLM answer judge and the scorers of Table 3.

| File | What it does |
|---|---|
| `eval/baselines/inference.py` | vLLM inference of the Qwen-family baselines and the Joint SFT model (4 fps frame pairs, Qwen3-VL video input). |
| `eval/baselines/run_inference.sh` | Runs `inference.py` on 8 GPUs (8/TP engines of TP GPUs each). |
| `eval/baselines/mllm_infer.py` | GLM-4.6V-Flash, Gemma 4 31B and InternVL3.5 38B / 241B-A28B adapters (same task prompt and 4 fps frames). |
| `eval/baselines/proprietary/gpt_e2e_batch.py` | GPT-6.1 Sol through the OpenAI Batch API (4 fps frames, default reasoning effort). |
| `eval/baselines/proprietary/gemini_video_batch.py` | Gemini 3.8 Flash, Gemini 3.1 Pro and Gemini Robotics-ER 2 through the Gemini Batch API (native video at 4 fps). |
| `eval/baselines/proprietary/gemini_box_order.py` | Picks one box coordinate order for a whole Gemini run and converts the boxes to `[x1, y1, x2, y2]`. |
| `eval/judge/judge.py` | LLM answer judge library (prompt, yes/no rule, cached requests to an OpenAI-compatible endpoint). |
| `eval/judge/judge_answers.py` | Judges one model's answers against the reference answers and writes the verdict files the scorers read. |
| `eval/scoring/g1_eval.py` | Spatial matching library (interaction levels L1 / L2 / L3). |
| `eval/scoring/g1_rescore_gemini.py` | Scores predictions in the common JSON format of all MLLM baselines: evidence, grounding with role boxes, relations and answer. |
| `eval/scoring/g1_rescore_native.py` | Scores SPARK-G's native prediction format (`spark_g/g2b_infer.py` output). |
| `eval/scoring/hf_gt.py` | Builds the scorers' ground truth from the Hugging Face `eval.jsonl` (`--hf_eval`). |
| `eval/scoring/json_repair.py` | Rule-based recovery of truncated or malformed JSON replies, the same for every model. |
| `eval/prompts/e2e_schema.json` | JSON schema of the reply, used for constrained decoding and structured output. |

The task prompt is `SYSTEM_PROMPTS['e2e_v3j_json']` in `src/data/prompts.py`. The user text is `Question: <question>`.

## Inputs

- **Questions json** (inference): `[{question_id, question, answer, video_path, user_text}]`.
  - Table 3 used `user_text = "Question: " + question`.
  - `inference.py` and `gpt_e2e_batch.py` use `user_text` when it is present, and otherwise fall back to `USER_TEMPLATE`. Include it to reproduce the paper.
  - The default is `<test_gt_root>/test_questions.json`.
- **Ground truth for scoring**: the Hugging Face `eval.jsonl`, passed as `--hf_eval`. This is the primary path.
  - It carries the events, the interactions with their per-token participant boxes, `video.num_tokens` and the dependencies.
  - The scorers rebuild two things in code:
    - the token grid: the first `video.num_tokens` 4 fps frame pairs of `context_frames(video.num_frames, video.fps, 4.0)`;
    - each interaction's support tokens: the tokens where a target box overlaps a hand or tool box of another track.
  - `video.num_tokens` was added in the release that introduced this field. An older `eval.jsonl` without it cannot be scored.
  - `eval/scoring/hf_gt.py` turns a row into the scorers' GT. It is identical to the internal token-level GT for every metric: the scores of Table 3 are reproduced exactly.
  - By default the scorers score the 1,639 gold-labeled questions (`meta_info.is_gold`). `--all_questions` scores all 3,901.
- **Internal GT files** (secondary, only without `--hf_eval`):
  - **Question ids** (`eval_question_ids`): JSON list of the questions to score.
  - **Token-level GT** (`eval_token_gt_dir/<question_id>.json`):
    - `tokens`: the input token grid, `[[frame_a, frame_b, time_a, time_b], ...]`, with 4 fps frame pairs.
    - `events`: `[{id, old_id, start, end, description, actions}]`.
    - Each action is `{hand, tool, target, tokens, boxes}`: member track ids per role, the interaction-support token indices, and `{token index: {track id: [x1, y1, x2, y2] in 0-1000}}`.
  - **Labels** (`eval_labels_dir/<question_id>.json`): `{tokens, relations: [[old event id, causes|enables|before, old event id], ...]}`. With `G1_RELSRC=label`, the relations are the human-verified dependencies.

## 1. Predictions

Open-source Qwen-family models and the Joint SFT model:

```bash
cd eval/baselines
ARGS="--questions /path/to/questions.json --system_prompt e2e_v3j_json --max_tokens 8192 --max_model_len 40960 \
      --max_num_seqs 32 --json_schema ../prompts/e2e_schema.json --gpu_memory_utilization 0.70"
PY=/path/to/vllm_env/bin/python TP=1 bash run_inference.sh /path/to/models/Qwen3.5-2B  runs/Base2B $ARGS
PY=/path/to/vllm_env/bin/python TP=1 bash run_inference.sh /path/to/models/Qwen3.5-9B  runs/Base9B $ARGS
PY=/path/to/vllm_env/bin/python TP=2 bash run_inference.sh /path/to/models/Qwen3.6-27B runs/Q36 $ARGS
PY=/path/to/vllm_env/bin/python TP=2 bash run_inference.sh /path/to/models/Qwen3.8-27B runs/Q38 $ARGS
PY=/path/to/vllm_env/bin/python TP=4 bash run_inference.sh /path/to/models/Qwen3.5-397B-A17B-GPTQ-Int4 runs/Q35L $ARGS --gpu_memory_utilization 0.88
PY=/path/to/vllm_env/bin/python TP=1 bash run_inference.sh /path/to/joint_sft/hf runs/JointSFT $ARGS
```

- Model folders for Qwen3.6-27B, Qwen3.8-27B and Qwen3.5-397B-A17B: the paper loaded each from a copy of the official checkpoint. The only change was `"size": {"longest_edge": 402653184}` in `video_preprocessor_config.json` (official value: 25165824).
- A later `--gpu_memory_utilization` overrides the earlier one.
- `--enforce_eager`, `--moe_backend` and `--engine_json` are hardware workarounds only.

Other open-source MLLMs (greedy, max_tokens 8192, seed 0):

```bash
python mllm_infer.py glm4v    /path/to/models/GLM-4.6V-Flash        questions.json runs/GLM46VF     --tp 1 --box_order xyxy --gpu_util 0.80
python mllm_infer.py gemma4   /path/to/models/gemma-4-31B-it        questions.json runs/Gemma4      --tp 2 --box_order xyxy --gpu_util 0.80
python mllm_infer.py internvl /path/to/models/InternVL3_5-38B       questions.json runs/InternVL35  --tp 2 --box_order xyxy --gpu_util 0.80
python mllm_infer.py internvl /path/to/models/InternVL3_5-241B-A28B questions.json runs/InternVL35L --tp 4 --box_order xyxy --gpu_util 0.80 --quantization fp8
```

Proprietary models. API keys come from the environment variables `OPENAI_API_KEY` and `GEMINI_API_KEY` (or `GOOGLE_API_KEY`). The defaults reproduce the paper:

- GPT-6.1 Sol: `gpt-6.1-sol`, uniform 4 fps frames, no reasoning-effort field (the API default, medium), max output 32,768.
- Gemini: fps 4, media resolution HIGH, thinking low for Flash and Pro, minimal for Robotics-ER 2.

```bash
cd eval/baselines/proprietary
python gpt_e2e_batch.py build questions.json work_gpt && python gpt_e2e_batch.py submit work_gpt
python gpt_e2e_batch.py status work_gpt; python gpt_e2e_batch.py collect work_gpt runs/GPT/preds_0.jsonl

python gemini_video_batch.py upload questions.json work_gem                 # Files API, shared by all Gemini models
for M in gemini-3.8-flash gemini-3.1-pro-preview gemini-robotics-er-2-preview; do
  python gemini_video_batch.py submit questions.json work_gem $M
done
python gemini_video_batch.py status work_gem $M; python gemini_video_batch.py collect work_gem $M raw_$M/preds_0.jsonl
python gemini_box_order.py raw_$M runs/$M /path/to/eval.jsonl               # one box order per run -> [x1, y1, x2, y2]
```

`gemini_box_order.py` picked `yxyx` for Flash and Pro and `xyxy` for Robotics-ER 2 in the paper's runs.

All of these write `preds_*.jsonl` (`{question_id, reply, ...}`), with the reply in the JSON format of `e2e_schema.json`.

## 2. Answer judge

The judge is GPT-OSS-120B served by vLLM on one GPU, for example:

```bash
vllm serve /path/to/models/gpt-oss-120b --served-model-name gpt-oss-120b --port 8000 \
  --max-model-len 8192 --gpu-memory-utilization 0.90 --max-num-seqs 64
```

`judge_answers.py` judges the answers of one model. Its defaults are the paper's judge settings: served model name `gpt-oss-120b`, temperature 0, max_tokens 4096, reasoning effort low, 32 workers, 3 retries, 300 s timeout.

- **Predictions** (`--preds`):
  - the JSON reply format of the baselines: a `preds_*.jsonl` directory or file. The answer is `json_repair.answer_of(reply)`.
  - SPARK-G's `answers_<cond>.json` from `spark_g/test_answer_eval.py`. The answer is `pred`.
- **References** (`--refs`): a questions json with `question_id`, `question` and `answer`, or the Hugging Face `eval.jsonl`. Both give the same judge inputs. The default is `<test_gt_root>/test_questions.json`.
- **Rules**: an empty or unrecoverable answer is incorrect, and a bare yes/no pair is decided by string match. Every other answer goes to the LLM judge.
- **Cache**: verdicts are cached in `judge_cache.jsonl` and never sent again. `--cache_only` judges from the cache alone.

```bash
# baselines (JSON replies): -> <eval_root>/judge_root/judge/judge_gpt-oss-120b/verdicts.json, read by g1_rescore_gemini.py
for M in Base2B GPT; do
  python eval/judge/judge_answers.py --preds /path/to/eval_root/runs/$M --cond $M --refs /path/to/eval.jsonl \
    --questions /path/to/question_ids.json --judge_dir /path/to/eval_root/judge_root --base_url http://localhost:8000/v1
done
# SPARK-G (answering module): -> <pred json without .json>.verdicts.json ({question_id: true/false}), read by g1_rescore_native.py
python eval/judge/judge_answers.py --preds /path/to/answers/answers_pred.json --cond SPARK-G --refs /path/to/eval.jsonl \
  --questions /path/to/question_ids.json --verdicts /path/to/pred_eval.verdicts.json --base_url http://localhost:8000/v1
```

- Each run prints a summary: predictions, correct, accuracy, failed, and how many judge calls came from the cache or were sent.
- A failed judge call leaves the verdict empty, which is scored as incorrect. Rerun to retry it.
- `--judge_dir` keeps the rows of other conditions, so several models can share one judge dir. Each model is one entry `[preds dir, judge dir, cond]` of the scorer's `--runs`.

## 3. Scoring

The paper's setting is `G1_GT_FIXED=1 G1_REPAIR=1 G1_RELSRC=label G1_DIRECTED=1`:

- `G1_GT_FIXED=1`: model-independent GT participant count.
- `G1_REPAIR=1`: JSON repair of replies.
- `G1_RELSRC=label`: human-verified relations from the labels.
- `G1_DIRECTED=1`: a reversed causes/enables edge is wrong.

```bash
export G1_GT_FIXED=1 G1_REPAIR=1 G1_RELSRC=label G1_DIRECTED=1
cd eval/scoring
python g1_rescore_gemini.py scores_e2e.json --hf_eval /path/to/eval.jsonl \
  --runs '{"Base2B": ["runs/Base2B", "judge_root", "Base2B"], "GPT": ["runs/GPT", "judge_root", "GPT"]}' --runs_root /path/to/eval_root
python g1_rescore_native.py scores_sparkg.json SPARK-G=/path/to/pred_eval.json --hf_eval /path/to/eval.jsonl
```

- With `--hf_eval`:
  - the GT, the relations (the released dependencies, i.e. `G1_RELSRC=label`) and the question set come from `eval.jsonl`;
  - `--all_questions` scores all 3,901 questions, and `--questions ids.json` scores a chosen subset.
- Without `--hf_eval` (internal GT files):
  - pass `--questions`, `--gt_dir` and `--labels '<labels dir>/{}.json'`;
  - otherwise the scorers read `$G1_VAL` / `$G1_GD` / `$G1_LABS`, then the keys of `configs/paths.yaml`.
- The output file must not exist.
- `gemini_box_order.py` reads its GT from the `eval.jsonl` given as third argument. Without it, it reads the internal GT files (`$G1_GD` / `$G1_LABS`).

Table 3 columns from `models[name]` of the output json:

| Column | Field |
|---|---|
| Acc | `accuracy` |
| mTIoU | `temporal.mTIoU` |
| mTIoP / mTIoG | `temporal_extra.mTIoP` / `temporal_extra.mTIoG` |
| F1@0.3 | `temporal.F1_30` |
| L1 / L2 / L3 | `spatial["0.3"].L1_F1` / `L2_F1` / `L3_F1` |
| Macro-F1 | `relation.macroF1_end_to_end` |
| Edge F1 | `edge.F1` |
| DepAcc | `relation.covered_correct / relation.covered` |
| GCR_T / GCR_ST / GCR_STD | `gcr.GCR_T` / `GCR_ST` / `GCR_STD` |
| SS_T / SS_ST / SS_STD | `gcr.SCR_T / accuracy`, `gcr.SCR_ST / accuracy`, `gcr.SCR_STD / accuracy` |

## Requirements

- vLLM and transformers with Qwen3.5 / Qwen3-VL support, opencv-python (video decoding in `src/data/video.py`), numpy, scipy, Pillow, requests and PyYAML.
- Model checkpoints under their HF names: Qwen3.5-2B, Qwen3.5-9B, Qwen3.6-27B, Qwen3.8-27B, Qwen3.5-397B-A17B-GPTQ-Int4, GLM-4.6V-Flash, gemma-4-31B-it, InternVL3_5-38B, InternVL3_5-241B-A28B and gpt-oss-120b (judge).
- Paid API access for GPT-6.1 Sol and Gemini.
