#!/bin/bash
# SPARK-G answering inference (spark_g/test_answer_eval.py --arm bn --bn_arm full --g1_kind g2b --conds pred): the answering module
# answers the evaluation questions from the grounder's PREDICTED evidence only (infer_grounding.sh output on the same questions).
# One independent shard per GPU (RANK / WORLD_SIZE); the parts are merged into <W>/answers_pred.json.
#   CK=/path/to/runs/answering/ckpt_ep3.pt G1=/path/to/runs/grounder/g2b_step06472.pt ROWS=... QIDS=... PRED=... W=/path/to/answers bash spark_g/scripts/infer_answering.sh
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PY:-python}                                  # Python of the training environment (torch, transformers)
W=${W:-/path/to/answers}                          # output dir (part_pred_<rank>.json, eval_<rank>.log, answers_pred.json)
ROWS=${ROWS:-/path/to/grounding_gt/test/test_questions.json}   # the evaluation questions (test_questions.json of the data pipeline)
QIDS=${QIDS:-/path/to/hf/eval.jsonl}                # question ids: json list, or records with question_id (Hugging Face eval.jsonl)
PRED=${PRED:-/path/to/pred_test.json}             # grounder predictions of these questions (infer_grounding.sh output)
CK=${CK:-/path/to/runs/answering/ckpt_ep3.pt}    # answering-module checkpoint (train_answering.sh, final epoch)
G1=${G1:-/path/to/runs/grounder/g2b_step06472.pt}   # grounder checkpoint the answering module was initialised from
NGPU=${NGPU:-4}
# C2_BASE: backbone folder; default <models_dir>/Qwen3.5-2B from configs/paths.yaml, C2_BASE=<models_dir>/Qwen3.5-9B for the 9B model
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 OPENCV_FFMPEG_THREAD_COUNT=4 EGO_VIDEO_OPEN_RETRIES=5 PYTHONUNBUFFERED=1
[ -f "$CK" ] && [ -f "$G1" ] && [ -f "$PRED" ] || { echo "need CK G1 PRED"; exit 1; }
mkdir -p $W; cd $REPO/spark_g
for g in $(seq 0 $((NGPU-1))); do
  CUDA_VISIBLE_DEVICES=$g RANK=$g WORLD_SIZE=$NGPU $PY test_answer_eval.py $W --arm bn --bn_arm full --ckpt $CK --g1 $G1 --g1_kind g2b \
    --rows $ROWS --pred $PRED --qids $QIDS --conds pred > $W/eval_$g.log 2>&1 &
done; wait
echo "parts $(ls $W/part_pred_*.json 2>/dev/null | wc -l) / $NGPU $(date)"
$PY test_answer_eval.py $W --merge --conds pred; echo "rc=$?"
