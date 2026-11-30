#!/bin/bash
# SPARK-G answering module (spark_g/bn_train.py): evidence bottleneck, answers from the predicted evidence package ONLY (arm full,
# system prompt 'bn'); LoRA_A initialised from the final grounder checkpoint (--g1_kind g2b). 1 node x 4 GPUs, accum 1 (global batch 4),
# lr_lora 2e-4 (default), 3 epochs, no in-run evaluation. Checkpoints: <OUT>/ckpt_ep{1,2,3}.pt (final = ep3).
#   PRED=/path/to/pred_train.json G1CK=/path/to/runs/grounder/g2b_step06472.pt OUT=/path/to/runs/answering bash spark_g/scripts/train_answering.sh
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PY:-python}                                  # Python of the training environment (torch, transformers)
DATA=${DATA:-/path/to/sparkg_data}                # training data folder (spark_g/data/bundle.py output)
ROWS=${ROWS:-$DATA/rows/fulltrace.jsonl}          # rows of the training questions
PRED=${PRED:-/path/to/pred_train.json}            # predicted evidence of the training questions (infer_grounding.sh output)
OUT=${OUT:-/path/to/runs/answering}              # run directory (must not exist)
GROUNDER_RUN=${GROUNDER_RUN:-/path/to/runs/grounder}   # grounder run of train_grounding.sh
G1CK=${G1CK:-$(ls $GROUNDER_RUN/g2b_step*.pt 2>/dev/null | sort | tail -1)}; G1KIND=${G1KIND:-g2b}
# C2_BASE: backbone folder; default <models_dir>/Qwen3.5-2B from configs/paths.yaml, C2_BASE=<models_dir>/Qwen3.5-9B for the 9B model
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 OPENCV_FFMPEG_THREAD_COUNT=4 EGO_VIDEO_OPEN_RETRIES=5 PYTHONUNBUFFERED=1
[ -f "$PRED" ] || { echo "no pred $PRED"; exit 1; }
[ -f "$G1CK" ] || { echo "no G1CK"; exit 1; }
echo "answer LoRA init $G1CK ($G1KIND)"
mkdir -p "$(dirname "$OUT")"; cd $REPO/spark_g
# --train / --gt_dir are required by the CLI but not read with --train_rows (the training questions come from ROWS + PRED)
$PY -m torch.distributed.run --standalone --nproc_per_node 4 bn_train.py $OUT --g1_ckpt $G1CK --g1_kind $G1KIND --train $DATA/lists/train_full.json --gt_dir $DATA/gt \
  --train_rows $ROWS --train_pred $PRED --arm full --eval_conds pred --epochs ${EPOCHS:-3} --accum 1 --sys bn ${EXTRA:-} > ${OUT%/}.log 2>&1
echo "rc=$?"
