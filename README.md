<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/egospark_logo_dark.svg">
    <img src="assets/egospark_logo_light.svg" alt="EgoSPARK" width="460">
  </picture>
</p>

<h3 align="center">Do Video Models Find the Right Evidence for<br>Egocentric Causal Question Answering?</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2611.40737"><img src="https://img.shields.io/badge/arXiv-2611.40737-b31b1b?logo=arxiv&logoColor=white" alt="Paper on arXiv"></a>
  <a href="https://huggingface.co/datasets/KU-AGI/EgoSPARK"><img src="https://img.shields.io/badge/Hugging%20Face-Dataset-ffd21e?logo=huggingface&logoColor=black" alt="Dataset on Hugging Face"></a>
  <a href="https://ku-agi.github.io/EgoSPARK/"><img src="https://img.shields.io/badge/Project-Page-14b8a6?logo=data:image/svg%2bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyMDAgMjAwIj48cGF0aCBkPSJNMTAwIDE5MiBDNTggMTkyIDM0IDE2NiAzNiAxMzIgQzM3IDExMiA0NiA5OCA1MiA4NCBDNTQgNzYgNTIgNjYgNDYgNTYgQzYyIDYwIDcyIDcyIDc2IDg2IEM3OCA2MiA5MiA0MCAxMTIgMjYgQzExOCAyMiAxMjQgMTYgMTI2IDEwIEMxMzIgMzAgMTMwIDUwIDEzNiA2NiBDMTQyIDgwIDE1MCA3NiAxNTYgNjQgQzE2NiA4NCAxNjggMTA2IDE2NCAxMzIgQzE2MiAxNjggMTM4IDE5MiAxMDAgMTkyIFoiIGZpbGw9IiMxNEI4QTYiIHN0cm9rZT0iIzBGMUIzMyIgc3Ryb2tlLXdpZHRoPSIxMiIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCIvPjxwYXRoIGQ9Ik0xMDAgMTgyIEM3MiAxODIgNTYgMTY0IDU4IDE0MiBDNjAgMTIyIDc0IDExMCA4NCA5NiBDOTAgMTA4IDk4IDExMCAxMDQgOTggQzExMCA4OCAxMTIgNzggMTEwIDY2IEMxMjggODYgMTQ0IDExMCAxNDIgMTQyIEMxNDIgMTY2IDEyNiAxODIgMTAwIDE4MiBaIiBmaWxsPSIjRTZGQkZGIi8+PGVsbGlwc2UgY3g9Ijg0IiBjeT0iMTM4IiByeD0iMTAiIHJ5PSIxMyIgZmlsbD0iIzBGMUIzMyIvPjxlbGxpcHNlIGN4PSIxMTYiIGN5PSIxMzgiIHJ4PSIxMCIgcnk9IjEzIiBmaWxsPSIjMEYxQjMzIi8+PC9zdmc+" alt="Project page"></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/egospark_demo_dark.webp">
    <img src="assets/egospark_demo_light.webp" alt="The example of the paper: the frames of the clip stacked in time, its two key events pulled out with their hand, knife and tortilla boxes, and the enables dependency between them." width="100%">
  </picture>
</p>

EgoSPARK tests whether video models answer causal questions about egocentric videos for the right reasons.
With its answer, a model gives three kinds of causal evidence:

- **Key events** (when): the events the answer rests on, each with a time interval.
- **Interactions** (what and where): the hands, tools and targets of each manipulation, with the box, role and association of every participant.
- **Dependencies** (how): whether an earlier key event *causes* or *enables* a later one.

An answer counts as grounded only when this evidence is also right. The benchmark has 29.8K questions from 13 egocentric
datasets: 25,894 for training and 3,901 for evaluation, of which 1,639 have human-verified evidence.

## Repository

| Folder | What it does | Guide |
|---|---|---|
| `eval/` | Runs the baselines, judges the answers and scores the evidence | [eval/README.md](eval/README.md) |
| `data_pipeline/` | Builds the annotations of a split (stages 0-5) | [data_pipeline/README.md](data_pipeline/README.md) |
| `spark_g/` | Trains and runs SPARK-G, the paper's two-stage baseline | [spark_g/README.md](spark_g/README.md) |
| `src/` | Shared code: prompts, video input, model heads | |

## Setup

```bash
conda create -n egospark python=3.12 -y && conda activate egospark
pip install -r requirements.txt
cp configs/paths.yaml my_paths.yaml      # fill in the paths you need
export EGOSPARK_PATHS=$PWD/my_paths.yaml
```

- Local paths are read from the paths file. A command-line argument of a script, where it has one, overrides it.
- API keys are read from the environment only (`OPENAI_API_KEY`, `GEMINI_API_KEY` or `GOOGLE_API_KEY`).
- Tested with Python 3.12 and CUDA 12.8 / 12.9. The external tools of the benchmark construction (HOI-DETR, SAM 2,
  EfficientGEBD) are installed separately, as described in [data_pipeline/README.md](data_pipeline/README.md#external-tools-and-data).

## Evaluate a model

The ground truth is the Hugging Face `eval.jsonl`. The scorers use its 1,639 gold-labeled questions by default.

1. **Clips and questions.** Stage 0 of the data pipeline cuts the evaluation clips and writes `<test_gt_root>/test_questions.json`:
   `STEPS=0 bash data_pipeline/run_pipeline.sh eval`
2. **Predictions.** The model returns its answer and evidence as one JSON reply per question
   (task prompt `SYSTEM_PROMPTS['e2e_v3j_json']` in `src/data/prompts.py`, user text `Question: <question>`,
   reply format `eval/prompts/e2e_schema.json`), saved as `preds_*.jsonl` lines `{question_id, reply}`.
   `eval/baselines/` runs the models of the paper.
3. **Answer judge and scores.** The judge is GPT-OSS-120B served by vLLM.

```bash
python eval/judge/judge_answers.py --preds runs/MyModel --cond MyModel --refs /path/to/eval.jsonl \
  --judge_dir judge_root --base_url http://localhost:8000/v1
export G1_GT_FIXED=1 G1_REPAIR=1 G1_RELSRC=label G1_DIRECTED=1
python eval/scoring/g1_rescore_gemini.py scores.json --hf_eval /path/to/eval.jsonl \
  --runs '{"MyModel": ["runs/MyModel", "judge_root", "MyModel"]}' --runs_root $PWD
```

The baseline commands, the input formats and the mapping from the output to the columns of Table 3 are in
[eval/README.md](eval/README.md).

## Build the annotations

`data_pipeline/run_pipeline.sh` runs the construction stages of one split: questions and clips, entity tracks,
event units, key events, interactions, dependencies and the label files.

```bash
bash data_pipeline/run_pipeline.sh train     # training split
bash data_pipeline/run_pipeline.sh eval      # evaluation split
```

Stages 2, 3 and 5 sample from an LLM, so a rerun gives other labels than the released ones. The labels of the paper
are the [Hugging Face data](https://huggingface.co/datasets/KU-AGI/EgoSPARK). External tools, settings and outputs:
[data_pipeline/README.md](data_pipeline/README.md).

## SPARK-G

SPARK-G first predicts the evidence (grounding module) and then answers from it alone (answering module).

| | Training | Inference |
|---|---|---|
| Stage 1 (grounding) | `spark_g/scripts/train_grounding.sh` | `spark_g/scripts/infer_grounding.sh` |
| Stage 2 (answering) | `spark_g/scripts/train_answering.sh` | `spark_g/scripts/infer_answering.sh` |

Training data and commands: [spark_g/README.md](spark_g/README.md).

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
