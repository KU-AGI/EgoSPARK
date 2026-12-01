#!/bin/bash
# SPARK-G grounder inference (spark_g/g2b_infer.py --stage full --mode combined, END bias BIAS) on a question list:
# the predicted evidence the answering module is trained on (training questions, the defaults below) or answers from (evaluation questions).
# NSH fixed shards (RANK / WORLD_SIZE), NGPU at a time, one per GPU; a shard whose part file exists is skipped, so a rerun resumes;
# the parts are merged into OUT once all exist.
#   CK=/path/to/runs/grounder/g2b_step06472.pt OUT=/path/to/pred_train.json bash spark_g/scripts/infer_grounding.sh
#   CK=... ROWS=<test_gt_root>/test_questions.json QIDS=/path/to/hf/eval.jsonl OUT=/path/to/pred_eval.json bash spark_g/scripts/infer_grounding.sh
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PY:-python}                                  # Python of the training environment (torch, transformers)
DATA=${DATA:-/path/to/sparkg_data}                # training data folder (spark_g/data/bundle.py output)
ROWS=${ROWS:-$DATA/rows/fulltrace.jsonl}          # question rows: jsonl or json list (evaluation: <test_gt_root>/test_questions.json)
QIDS=${QIDS:-$DATA/lists/train_full.json}         # question ids: json list, or records with question_id (Hugging Face eval.jsonl)
CK=${CK:-/path/to/runs/grounder/g2b_step06472.pt}   # grounder checkpoint (final g2b_step*.pt of train_grounding.sh)
OUT=${OUT:-/path/to/pred_train.json}              # output json {qid: {evidence, actions, relations, ...}}
BIAS=${BIAS:--2.25}                               # END bias of the pointer (the paper setting)
NSH=${NSH:-16}; NGPU=${NGPU:-4}
# C2_BASE: backbone folder; default <models_dir>/Qwen3.5-2B from configs/paths.yaml, C2_BASE=<models_dir>/Qwen3.5-9B for the 9B model
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 OPENCV_FFMPEG_THREAD_COUNT=4 EGO_VIDEO_OPEN_RETRIES=5 PYTHONUNBUFFERED=1
[ -f "$CK" ] || { echo "no ckpt $CK"; exit 1; }
[ -f "$OUT" ] && { echo "exists $OUT"; exit 0; }
echo "ck $CK bias $BIAS out $OUT nsh $NSH $(date)"
cd $REPO/spark_g; k=0
for r in $(seq 0 $((NSH-1))); do
  [ -f $OUT.part$r.json ] && { echo "shard $r exists"; continue; }
  CUDA_VISIBLE_DEVICES=$((k % NGPU)) WORLD_SIZE=$NSH RANK=$r $PY g2b_infer.py $CK $ROWS $QIDS $OUT --stage full --mode combined --end_bias=$BIAS > $OUT.shard$r.log 2>&1 &
  k=$((k+1)); [ $((k % NGPU)) -eq 0 ] && wait
done; wait; echo "shards finished $(date)"
n=$(ls $OUT.part*.json 2>/dev/null | wc -l)
if [ $n -eq $NSH ]; then $PY g2b_infer.py --merge $OUT $NSH && $PY -c "
import json,sys; d=json.load(open('$OUT')); e=sum('error' in v for v in d.values()); print('merged', len(d), 'errors', e, 'empty', sum(not v.get('evidence') for v in d.values()))"; echo "rc=$?"
else echo "only $n / $NSH parts; rerun this script to resume"; exit 3; fi
