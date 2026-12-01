# EgoSPARK

Code of **EgoSPARK: Do Video Models Find the Right Evidence for Egocentric Causal Question Answering?**

- Paper: [arXiv:2611.40737](https://arxiv.org/abs/2611.40737)
- Data: [KU-AGI/EgoSPARK](https://huggingface.co/datasets/KU-AGI/EgoSPARK) on Hugging Face

This repository contains
- `data_pipeline/`: the automatic construction of the benchmark annotations (questions and clips, entity tracks, event units, key events, interactions, dependencies, release files),
- `spark_g/`: training and inference of SPARK-G (grounding module and answering module),
- `eval/`: inference of the baselines, the LLM answer judge and the scorers,
- `src/`: shared code (system prompts, video input, auxiliary heads).

The dataset card on Hugging Face describes the data format.

## Setup

### Installation

```bash
conda create -n egospark python=3.12 -y && conda activate egospark
pip install -r requirements.txt
```

`requirements.txt` covers SPARK-G, baseline inference and the vLLM servers (baselines, answer judge, pipeline stages 2-5),
the scorers and the release files. It was tested with Python 3.12 and CUDA 12.8 / 12.9.
The external tools of the benchmark construction (HOI-DETR, SAM 2, EfficientGEBD) are installed from their own
repositories, in their own environments (see [External tools and data](#external-tools-and-data)).

### Paths and API keys

All local paths (datasets, model folders, pipeline outputs) are read from `configs/paths.yaml` through `egospark_paths.py`.
Copy the file, fill in the entries you need and point `EGOSPARK_PATHS` to the copy:

```bash
cp configs/paths.yaml my_paths.yaml      # edit it
export EGOSPARK_PATHS=$PWD/my_paths.yaml
```

A command-line argument of a script, where it has one, overrides the value in the file. API keys are read from the
environment only (`OPENAI_API_KEY`, `GEMINI_API_KEY` or `GOOGLE_API_KEY`).

## Benchmark construction (`data_pipeline/`)

`data_pipeline/run_pipeline.sh` builds the evidence labels of one split by running the stage scripts in order.
The comments at the top of the script say what each script does.

| Stage | What it produces |
|---|---|
| 0. Questions and clips | the questions of the source datasets in one format, and one 15 fps clip per question |
| 1. Entities | hand and object tracks (HOI-DETR, SAM 2.1, duplicate removal, identity fix) and event boundaries (EfficientGEBD) |
| 2. Event units | a caption with hand / tool / target roles for each segment, merged into event units (MLLM) |
| 3. Key events | the event units the answer rests on (MLLM) |
| 4. Interactions | the caption of each key event parsed into hand / tool / target interactions (Qwen3.6-27B) |
| 5. Dependencies | causes / enables relations between the key events (MLLM) |
| labels | the label files: the interactions with their boxes and interaction tokens, and the dependencies (no model) |

The MLLM of stages 2, 3 and 5 is GPT-5.4-mini for the evaluation split and Qwen3.6-27B for the training split, as in
the paper. Stages 4 and 5 both read the key events of stage 3.

### External tools and data

1. **Main environment**: `requirements.txt` (see [Installation](#installation)).
2. **External tools.** Install each in its own environment, as its repository describes:
   - [HOI-DETR](https://github.com/AhmadDarKhalil/HOI-DETR) with its `epoch_5.pth` checkpoint.
     Copy `data_pipeline/stage1_entities/demo_video_keyframes.py` and `demo_video_eocbench.py` into `<HOI-DETR>/demo/`.
   - [SAM 2](https://github.com/facebookresearch/sam2) with the `sam2.1_hiera_large.pt` checkpoint.
   - [EfficientGEBD](https://github.com/Ziwei-Zheng/EfficientGEBD) with its released checkpoint (CSN backbone).
     Copy `data_pipeline/stage2_event_units/inference_single_video.py` into `<EfficientGEBD>/`.
   - [DINOv2](https://github.com/facebookresearch/dinov2) needs no setup: the main environment loads it through `torch.hub`.

   In the paths file, set the repositories and checkpoints (`hoidetr_repo`, `hoidetr_checkpoint`, `sam2_repo`,
   `sam2_checkpoint`, `efficientgebd_repo`, `gebd_checkpoint`). Also set the Python interpreter of each environment
   (`python_hoi_detr`, `python_sam2`, `python_efficientgebd`).
3. **Qwen3.6-27B** for stage 4, and for stages 2, 3 and 5 of the training split. The script starts the vLLM servers with
   `data_pipeline/stage2_event_units/vllm_server.sh`.
   - Prepare the checkpoint folder with the larger video pixel budget, as the comments of that file describe.
   - Set `VLLM_MODEL` (that folder) and `VLLM_MEDIA_ROOT` (a folder that contains every video).
4. **Data and outputs.** In the paths file, set:
   - the source datasets (`egotaskqa_root`, `procobject_root`, `egoplan_root`, `ego4d_root`, `epic_kitchens_root`,
     `egotempo_root`, `egoplan2_root`);
   - `ffmpeg_bin`;
   - the annotation files (`train_annotations`, `test_annotations_raw`);
   - the output roots (`train_gt_root`, `test_gt_root`).

### Run

```bash
export EGOSPARK_PATHS=$PWD/my_paths.yaml
export VLLM_MODEL=/path/to/models/Qwen3.6-27B-video192k VLLM_MEDIA_ROOT=/path/to/data
bash data_pipeline/run_pipeline.sh train      # training split, under train_gt_root
bash data_pipeline/run_pipeline.sh eval       # evaluation split, under test_gt_root
```

The settings are environment variables. Their defaults are at the top of the script:
- `TRACK_LANES`, `GEBD_LANES`: GPUs of stage 1.
- `PORTS`: vLLM ports, two GPUs per server.
- `LLM`: the MLLM of stages 2, 3 and 5. The default is `gpt-5.4-mini` for `eval`, through the OpenAI API (paid, needs
  `OPENAI_API_KEY`), and empty for `train`, which uses Qwen3.6-27B on the vLLM servers. `LLM=` runs the evaluation split
  with Qwen3.6-27B.
- `STEPS`: the stages to run, e.g. `STEPS="5 labels"`.
- `DRY_RUN=1`: print the commands without running them.

Every stage skips the outputs that already exist, so a stopped run continues with the same command.

**Outputs** under the split root:
- stage 3: `key_units/auto/`
- stage 4: `interaction_parse/`
- stage 5: `relations/qwen3.6-27b/auto/` (`relations/gpt-5.4-mini/auto/` for the evaluation split)
- labels: `stage4_inputs/` and `interaction_gt/`

For the training split, the script ends by printing the entries of the paths file that the SPARK-G training data needs.

**Notes**
- **Reruns differ from the released labels.** Stages 2, 3 and 5 sample from an LLM, so a rerun gives other labels than the
  released ones. The labels of the paper are the [Hugging Face data](https://huggingface.co/datasets/KU-AGI/EgoSPARK).
  Given the paper's outputs of stages 3-5, the labels step reproduces the paper's training labels byte for byte
  (`EVENT_TEXT=sentence` for the first 8k questions).
- **Evaluation split.** The script produces the automatic labels. The paper's evaluation labels were verified by human
  annotators, starting from these.
- **Training questions.** `build_train_annotations.py` builds the training questions of EgoTaskQA, ProcObject-10K and
  EgoPlan-IT. To label other questions, add them to the annotation file in the same record format, which is described in
  the docstring of that script.
- **Hugging Face files.** `data_pipeline/release/build_hf_jsonl.py` converts the labels of both splits into `train.jsonl`
  and `eval.jsonl`.

## SPARK-G

SPARK-G is Qwen3.5-2B (or 9B) with LoRA. It is trained jointly to output the key events (as text), their interactions (heads for tokens, boxes and roles) and the dependencies between them. An answering module then answers the question from the predicted evidence only.

### Code

`spark_g/` holds every SPARK-G module in one folder. `src/` (repo root) is the shared package with prompts, video input and the auxiliary heads.

| File | What it does |
|---|---|
| `spark_g/g2b_train_ddp.py` | Trains the grounder (torchrun, manual gradient all-reduce). Writes `<out>/g2b_step<step>.pt` at each epoch end. |
| `spark_g/g2b_infer.py` | Grounder inference from video + question only (sharded with `RANK` / `WORLD_SIZE`; `--merge`). Writes `{qid: {evidence, actions, relations}}`. |
| `spark_g/bn_train.py` | Trains the answering module (evidence bottleneck, LoRA_A, initialised from the grounder checkpoint). |
| `spark_g/test_answer_eval.py` | Answering inference from the predicted evidence (sharded; `--merge` writes `answers_<cond>.json`). |
| `spark_g/data/freeze.py` | Builds the training question list. It applies structural sanity checks and excludes recordings that overlap the evaluation set. It also writes the loader views and the candidate units. |
| `spark_g/data/bundle.py` | Turns a freeze dir into the training data folder (`rows/`, `ftaux/`, `gt/`, `lists/`, `cand_units_full.json`, `data_summary.json`). |
| `spark_g/g2b_model.py`, `g2b_data.py` | Grounder model (boundary proposals, candidate tokens, pointer selection with END) and its training labels. |
| `spark_g/g2_model.py`, `g2_data.py`, `g2_infer.py` | Predecessor grounder. g2b reuses its LM pass, proposals, event representations and f_S readout. |
| `spark_g/g1_model.py`, `g1_data.py` | Interaction heads f_S (action queries, role entity sets) and the training items (rows + action-set GT). |
| `spark_g/stage_g.py` | Base model: backbone + LoRA, LM pass, relation head f_R, auxiliary heads, row loader. |
| `spark_g/bn_model.py`, `ec_model.py`, `ib_model.py` | Answering module: evidence package, dual-LoRA language model, system prompts. |
| `spark_g/c2model.py`, `b1_train.py`, `b3_train.py`, `t1_s1.py` | Components used by `stage_g` (LoRA layer, box readout, set head, instant scorer). Their own `main()` trainers need feature caches that are not part of this release. |
| `spark_g/configs/sparkg_2b.args` | Extra training arguments of the paper grounder. |
| `spark_g/configs/backbone_config.yaml` | Head configuration (section `aux`). |
| `spark_g/scripts/*.sh` | Launch scripts (see below). |

### Requirements

- Qwen3.5-2B (and Qwen3.5-9B for the 9B model) in Hugging Face format under `models_dir` (`configs/paths.yaml`). To use another folder, set `C2_BASE=<folder>`; the 9B model needs `C2_BASE=<models_dir>/Qwen3.5-9B`.
- Python with `torch`, `transformers` (with Qwen3.5 support), `scipy`, `numpy`, `opencv-python`, `pillow` and `pyyaml`.
- GPUs:
  - Training: 4 per node.
  - The paper grounder: 4 nodes x 4 GPUs.
  - The answering module: 1 node x 4 GPUs.
- Paths keys: `models_dir` and `sparkg_data_dir`; for the data freeze also `train_gt_root`, `train_token_gt_dir`, `train_annotations`, `fulltrace_rows`, `stage2_rows`, `ftaux_dir` (the outputs of `build_stage4_inputs.py`), `test_annotations`, `test_gt_root` and `test_pipeline_questions`. See `configs/paths.yaml`.

### Order

```bash
# 0. training data (needs the data_pipeline outputs of the training split: the stage-4 inputs of build_stage4_inputs.py and the g1_gt.py labels)
python spark_g/data/freeze.py /path/to/freeze /path/to/hf/train.jsonl   # question list (restricted to the released training questions), sanity checks, test-overlap exclusion, views, candidates
#    a video decode check writes /path/to/freeze/verify.json ({"ok": [...]}, the questions whose rows load and whose video decodes)
python spark_g/data/bundle.py /path/to/freeze              # -> /path/to/freeze/bundle = the training data folder (DATA / sparkg_data_dir)

# 1. grounder (paper: 4 nodes x 4 GPUs, ACCUM=1; one node: ACCUM=4 for the same global batch of 16)
OUT=/path/to/runs/grounder DATA=/path/to/freeze/bundle bash spark_g/scripts/train_grounding.sh

# 2. predicted evidence of the training questions (END bias -2.25)
CK=/path/to/runs/grounder/g2b_step06472.pt DATA=/path/to/freeze/bundle OUT=/path/to/pred_train.json bash spark_g/scripts/infer_grounding.sh

# 3. answering module (3 epochs; the final checkpoint is ckpt_ep3.pt)
PRED=/path/to/pred_train.json G1CK=/path/to/runs/grounder/g2b_step06472.pt DATA=/path/to/freeze/bundle OUT=/path/to/runs/answering \
  bash spark_g/scripts/train_answering.sh

# 4. evaluation questions: grounding, then answers from the predicted evidence only
CK=/path/to/runs/grounder/g2b_step06472.pt ROWS=/path/to/test_rows.jsonl QIDS=/path/to/test_qids.json OUT=/path/to/pred_test.json \
  bash spark_g/scripts/infer_grounding.sh
CK=/path/to/runs/answering/ckpt_ep3.pt G1=/path/to/runs/grounder/g2b_step06472.pt ROWS=/path/to/test_rows.jsonl QIDS=/path/to/test_qids.json \
  PRED=/path/to/pred_test.json W=/path/to/answers bash spark_g/scripts/infer_answering.sh     # -> /path/to/answers/answers_pred.json
```

`pred_test.json` (evidence) and `answers_pred.json` (answers) are the inputs of the scoring and the answer judge in `eval/`. For the 9B model, set `C2_BASE=<models_dir>/Qwen3.5-9B` in every step.

## Evaluation (`eval/`)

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

### Inputs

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

### 1. Predictions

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

### 2. Answer judge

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
  --questions /path/to/question_ids.json --verdicts /path/to/pred_test.verdicts.json --base_url http://localhost:8000/v1
```

- Each run prints a summary: predictions, correct, accuracy, failed, and how many judge calls came from the cache or were sent.
- A failed judge call leaves the verdict empty, which is scored as incorrect. Rerun to retry it.
- `--judge_dir` keeps the rows of other conditions, so several models can share one judge dir. Each model is one entry `[preds dir, judge dir, cond]` of the scorer's `--runs`.

### 3. Scoring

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
python g1_rescore_native.py scores_sparkg.json SPARK-G=/path/to/pred_test.json --hf_eval /path/to/eval.jsonl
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

### Requirements

- vLLM and transformers with Qwen3.5 / Qwen3-VL support, opencv-python (video decoding in `src/data/video.py`), numpy, scipy, Pillow, requests and PyYAML.
- Model checkpoints under their HF names: Qwen3.5-2B, Qwen3.5-9B, Qwen3.6-27B, Qwen3.8-27B, Qwen3.5-397B-A17B-GPTQ-Int4, GLM-4.6V-Flash, gemma-4-31B-it, InternVL3_5-38B, InternVL3_5-241B-A28B and gpt-oss-120b (judge).
- Paid API access for GPT-6.1 Sol and Gemini.


## Citation

```bibtex
@article{kim2026egospark,
  title   = {{EgoSPARK}: Do Video Models Find the Right Evidence for Egocentric Causal Question Answering?},
  author  = {Kim, Junghye and Lee, Sehun and Oh, Soohyun and Oh, Yoonjin and Lee, Eunseo and Lim, Sungbin and Kim, Sungwoong},
  journal = {arXiv preprint arXiv:2611.40737},
  year    = {2026}
}
```

## License

The code in this repository is released under the Apache License 2.0 (`LICENSE`). Third-party code and models it builds on
keep their own licenses (`NOTICE`). The benchmark annotations are released under the license given on the dataset card; the
videos stay under the licenses of their source datasets.
