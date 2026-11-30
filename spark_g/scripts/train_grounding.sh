#!/bin/bash
# SPARK-G grounder training (spark_g/g2b_train_ddp.py), torchrun with 4 GPUs per node.
# Paper model: 4 nodes x 4 GPUs (16 processes), ACCUM=1 (global batch 16), 4 epochs, seed 0, plus the arguments of
# spark_g/configs/sparkg_2b.args (copied to <OUT>.args, which g2b_train_ddp.py reads). On one node, ACCUM=4 gives the same
# global batch of 16 (about the same number of steps; the per-rank data split differs, so the run is not identical).
#   OUT=/path/to/runs/grounder DATA=/path/to/sparkg_data bash spark_g/scripts/train_grounding.sh
#   multi-node: start it on every node with NNODES=4 MASTER_ADDR=<host of the first node> (same MASTER_PORT, RDZV_ID)
# Always --resume 1: a fresh OUT starts, an OUT with resume_latest.json continues, an OUT with DONE.json exits.
# Checkpoints: <OUT>/g2b_step<step>.pt at each epoch end (the last one is the final grounder).
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PY:-python}                                  # Python of the training environment (torch, transformers)
DATA=${DATA:-/path/to/sparkg_data}                # training data folder = spark_g/data/bundle.py output (rows/, ftaux/, gt/, lists/, cand_units_full.json)
OUT=${OUT:-/path/to/runs/grounder}                  # run directory (created by the trainer)
ARGS=${ARGS:-$REPO/spark_g/configs/sparkg_2b.args}   # extra training arguments of the paper recipe
# C2_BASE: backbone folder; default <models_dir>/Qwen3.5-2B from configs/paths.yaml, C2_BASE=<models_dir>/Qwen3.5-9B for the 9B model
export C2_DATA=$DATA/rows/fulltrace.jsonl C2_S2=$DATA/rows/stage2.jsonl C2_FTAUX=$DATA/ftaux
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 OPENCV_FFMPEG_THREAD_COUNT=4 EGO_VIDEO_OPEN_RETRIES=5 TORCH_NCCL_ASYNC_ERROR_HANDLING=1 PYTHONUNBUFFERED=1
NNODES=${NNODES:-1}; MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}; MASTER_PORT=${MASTER_PORT:-29500}; RDZV_ID=${RDZV_ID:-sparkg}
mkdir -p "$(dirname "$OUT")"
[ -f "${OUT%/}.args" ] || cp "$ARGS" "${OUT%/}.args"
echo "nodes $NNODES master $MASTER_ADDR:$MASTER_PORT out $OUT accum ${ACCUM:-1} $(date)"
$PY -m torch.distributed.run --nnodes $NNODES --nproc_per_node 4 --rdzv_backend c10d \
  --rdzv_endpoint $MASTER_ADDR:$MASTER_PORT --rdzv_id $RDZV_ID $REPO/spark_g/g2b_train_ddp.py $OUT --gt_dir ${GT_DIR:-$DATA/gt} --train ${TRAIN:-$DATA/lists/train_full.json} \
  --cand_file ${CAND:-$DATA/cand_units_full.json} --epochs ${EPOCHS:-4} --accum ${ACCUM:-1} --seed 0 --resume 1 --nccl_min 10 ${EXTRA:-} >> ${OUT%/}.log 2>&1
echo "rc=$? $(date)"
