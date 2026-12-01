[← EgoSPARK](../README.md)

# SPARK-G

Run the commands from the repository root, after the [setup](../README.md#setup) of the main README.

SPARK-G answers in two stages, as in the paper. Both modules are Qwen3.5-2B (or 9B), each with its own LoRA.
- **Stage 1, grounding module:** predicts the evidence from the video and the question: the key events, their
  interactions with boxes and roles, and the dependencies.
- **Stage 2, answering module:** answers the question from the predicted evidence only.

| | Training | Inference |
|---|---|---|
| Stage 1 (grounding) | `scripts/train_grounding.sh` (`g2b_train_ddp.py`) | `scripts/infer_grounding.sh` (`g2b_infer.py`) |
| Stage 2 (answering) | `scripts/train_answering.sh` (`bn_train.py`) | `scripts/infer_answering.sh` (`test_answer_eval.py`) |

The other files in `spark_g/` are the models and data loaders that these scripts import.

## Setup

- Qwen3.5-2B under `models_dir` of the paths file. For the 9B model, set `C2_BASE=<models_dir>/Qwen3.5-9B` in every step.
- GPUs: 4 per node. The paper trained the grounding module on 4 nodes (on one node, `ACCUM=4` keeps the global batch)
  and the answering module on 1 node.
- Training data, from the labels of the training split. `freeze.py` finds them through the paths-file entries that
  `run_pipeline.sh train` prints, and drops the recordings shared with the evaluation split.

```bash
python spark_g/data/freeze.py /path/to/freeze /path/to/hf/train.jsonl
python spark_g/data/bundle.py /path/to/freeze      # checks the labels and videos, then -> /path/to/freeze/bundle (DATA)
```

## Stage 1: grounding module

```bash
DATA=/path/to/freeze/bundle
EVAL_ROWS=/path/to/grounding_gt/test/test_questions.json   # the evaluation questions with their clips (see below)
EVAL_QIDS=/path/to/hf/eval.jsonl                            # the question ids of the benchmark (3,901)
GCK=/path/to/runs/grounding/g2b_step06472.pt       # the last checkpoint of the training run (paper: step 6472)

# training (4 epochs)
OUT=/path/to/runs/grounding DATA=$DATA bash spark_g/scripts/train_grounding.sh

# inference: the evidence of the training questions (the input of Stage 2 training) and of the evaluation questions
CK=$GCK DATA=$DATA OUT=/path/to/pred_train.json bash spark_g/scripts/infer_grounding.sh
CK=$GCK ROWS=$EVAL_ROWS QIDS=$EVAL_QIDS OUT=/path/to/pred_eval.json bash spark_g/scripts/infer_grounding.sh
```

## Stage 2: answering module

```bash
# training (initialized from the grounding module, 3 epochs; ckpt_ep3.pt is the final checkpoint)
PRED=/path/to/pred_train.json G1CK=$GCK DATA=$DATA OUT=/path/to/runs/answering bash spark_g/scripts/train_answering.sh

# inference: the answers of the evaluation questions from the predicted evidence -> /path/to/answers/answers_pred.json
CK=/path/to/runs/answering/ckpt_ep3.pt G1=$GCK ROWS=$EVAL_ROWS QIDS=$EVAL_QIDS \
  PRED=/path/to/pred_eval.json W=/path/to/answers bash spark_g/scripts/infer_answering.sh
```

- `EVAL_ROWS` is the `test_questions.json` that stage 0 of the data pipeline writes with the 15 fps clips
  (`STEPS=0 bash data_pipeline/run_pipeline.sh eval`). `EVAL_QIDS` takes the question ids from the Hugging Face
  `eval.jsonl`, or from a JSON list of ids.
- `pred_eval.json` (evidence) and `answers_pred.json` (answers) are scored as described in [eval/README.md](../eval/README.md).
