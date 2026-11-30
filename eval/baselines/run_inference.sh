#!/bin/bash
# inference on 8 GPUs, one vLLM process per GPU (shard i of 8), or 8/TP engines of TP GPUs each:
#   bash run_inference.sh <model> <out_dir> [extra inference.py args]
# logs: <out_dir>/logs/inference_<i>.log; exits non-zero when any shard fails
MODEL=$1; OUT=$2; shift 2
cd "$(dirname "$0")"
PY=${PY:-python}                   # Python interpreter of the vLLM environment
export PATH="$(dirname "$(command -v "$PY")"):$PATH"   # ninja of that environment (vLLM JIT-builds kernels)
mkdir -p "$OUT/logs"
TP=${TP:-1}                        # option: GPUs per engine; 8/TP shards, default 1
NS=$((8 / TP)); TPA=(); [ $TP -gt 1 ] && TPA=(--tensor_parallel_size $TP)
PIDS=()
for i in $(seq 0 $((NS - 1))); do
  DEV=$(seq -s, $((i * TP)) $((i * TP + TP - 1)))
  CUDA_VISIBLE_DEVICES=$DEV $PY inference.py --model "$MODEL" --out_dir "$OUT" --shard $i --num_shards $NS "${TPA[@]}" "$@" \
    > "$OUT/logs/inference_$i.log" 2>&1 &
  PIDS+=($!)
  [ $i -eq 0 ] && sleep 5          # shard 0 writes settings.json first
done
FAILED=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" || { echo "shard $i failed: $OUT/logs/inference_$i.log"; FAILED=1; }
done
[ $FAILED -ne 0 ] && { echo "inference failed"; exit 1; }
echo "inference done"
