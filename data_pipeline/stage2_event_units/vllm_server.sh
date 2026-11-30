#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# vllm_server.sh -- the Qwen3.6-27B servers the labelling pipeline talks to.
#
# The captioning, merge and key-unit steps (run_train_gt.py --ports) send their
# requests here over HTTP; none of them starts a server of its own. Several
# servers rather than one, so the caption lanes never queue behind each other:
#
#     :8004  GPUs 0,1   :8005  GPUs 2,3   :8006  GPUs 4,5   :8007  GPUs 6,7
#
# Usage
#   ./vllm_server.sh          # start 8004 and 8005, wait until they answer, return
#   ./vllm_server.sh 8004     # just one of them
#   ./vllm_server.sh 8004 8005 8006 8007   # four servers, GPUs 0-7 (run_train_gt.py's default --ports)
#
# Another model (all optional, defaults = the Qwen3.6-27B setup): VLLM_MODEL, VLLM_SERVED_NAME,
# VLLM_TP, VLLM_MAX_MODEL_LEN, VLLM_GPU_UTIL, VLLM_MAX_NUM_SEQS, VLLM_GPUS, VLLM_EXTRA, e.g.
#   VLLM_MODEL=/path/to/models/Qwen3.5-122B-A10B-video192k \
#   VLLM_SERVED_NAME=Qwen/Qwen3.5-122B-A10B VLLM_TP=4 VLLM_GPU_UTIL=0.90 \
#   VLLM_GPUS="8004=0,1,2,3 8005=4,5,6,7" ./vllm_server.sh 8004 8005
#
# The servers keep running after this exits. Stop them with:
#   pkill -f "vllm serve $VLLM_MODEL"
# ---------------------------------------------------------------------------
set -uo pipefail

VLLM=${VLLM_BIN:-$(command -v vllm)}           # the vllm executable (default: the one on PATH)
# VLLM_MODEL: the Qwen3.6-27B checkpoint (<models_dir>/Qwen3.6-27B) with one file swapped:
# video_preprocessor_config.json raises the per-video pixel budget (size.longest_edge)
# from 25165824 (~12k video tokens) to 402653184 (~192k), the route the model card gives
# for long videos (its own long-video value is 469762048 = 224k). Every other file is a
# symlink to the checkpoint. It is done in that file and not with --mm-processor-kwargs
# because a server-level `size` reaches the image processor too, which would change how
# the captioning stage's crops are resized. vLLM sizes its encoder cache from this
# budget, so a single video up to 192k tokens is accepted; a request can still ask for
# less through mm_processor_kwargs.size.
# To build it: symlink every file of the checkpoint into a new folder and replace
# video_preprocessor_config.json by a copy with size.longest_edge = 402653184.
# Overridable from the environment, so another model can be served without editing this
# file; the defaults are what the labelling pipeline uses.
MODEL=${VLLM_MODEL:-/path/to/models/Qwen3.6-27B-video192k}
SERVED_NAME=${VLLM_SERVED_NAME:-Qwen/Qwen3.6-27B}
TP=${VLLM_TP:-2}                              # GPUs per server: must match the GPUS table below
MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-262144}
GPU_UTIL=${VLLM_GPU_UTIL:-0.85}               # --gpu-memory-utilization
MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-16}         # concurrent requests per server
read -r -a SERVE_EXTRA <<< "${VLLM_EXTRA:-}"  # further `vllm serve` options, e.g. --enable-expert-parallel
LOG_DIR=${VLLM_LOG_DIR:-logs}                 # server logs vllm_<port>.log
MEDIA_ROOT=${VLLM_MEDIA_ROOT:-/path/to/data}   # --allowed-local-media-path: a folder holding every video / frame the requests name
READY_TIMEOUT=${READY_TIMEOUT:-900}          # seconds to wait per server

# port -> GPUs
# 8006/8007 are only started when asked for by name; the default stays 8004 8005.
declare -A GPUS=( [8004]=0,1 [8005]=2,3 [8006]=4,5 [8007]=6,7 )
# VLLM_GPUS="8004=0,1,2,3 8005=4,5,6,7" replaces the entries of the ports it names (a model
# that needs more GPUs per server; VLLM_TP must then be the GPU count of each)
for entry in ${VLLM_GPUS:-}; do
    [[ $entry =~ ^([0-9]+)=([0-9]+(,[0-9]+)*)$ ]] || { echo "VLLM_GPUS: bad entry '$entry' (want port=gpu,gpu,...)" >&2; exit 1; }
    GPUS[${BASH_REMATCH[1]}]=${BASH_REMATCH[2]}
done

read -r -a WANTED <<< "${*:-8004 8005}"

[[ -x $VLLM ]] || { echo "no vllm at $VLLM" >&2; exit 1; }
# vLLM JIT-builds kernels with the env's own `ninja`. Called by absolute path
# from a shell where that env is not active, the env's bin/ is not on PATH and
# engine start-up dies on "No such file: ninja".
export PATH="$(dirname "$VLLM"):$PATH"
declare -A PIDS=()
mkdir -p "$LOG_DIR"

serve() {                                     # serve <port>
    local port=$1 gpus=${GPUS[$1]:-}
    [[ -n $gpus ]] || { echo "unknown port $port (known: ${!GPUS[*]})" >&2; return 1; }
    local n_gpus=$(( $(tr -cd , <<< "$gpus" | wc -c) + 1 ))
    (( n_gpus == TP )) || { echo "port $port: $n_gpus GPU(s) ($gpus) but VLLM_TP=$TP" >&2; return 1; }
    if curl -sf -m 3 "http://localhost:$port/v1/models" >/dev/null 2>&1; then
        echo "vllm :$port already up"; return 0
    fi
    echo "starting vllm :$port on gpu $gpus  -> $LOG_DIR/vllm_$port.log"
    CUDA_VISIBLE_DEVICES=$gpus nohup "$VLLM" serve "$MODEL" \
        --served-model-name "$SERVED_NAME" \
        --tensor-parallel-size "$TP" \
        --gpu-memory-utilization "$GPU_UTIL" \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens 32768 \
        --max-model-len "$MAX_MODEL_LEN" \
        --enable-prefix-caching \
        --enable-chunked-prefill \
        --allowed-local-media-path "$MEDIA_ROOT" \
        --media-io-kwargs '{"video": {"num_frames": -1}}' \
        --mm-processor-cache-gb 0 \
        --host 0.0.0.0 \
        --port "$port" "${SERVE_EXTRA[@]}" >"$LOG_DIR/vllm_$port.log" 2>&1 &
    PIDS[$port]=$!
}

# Loading 27B over two GPUs takes a while; returning before the servers
# answer would only move the failure into the first request.
wait_ready() {                                # wait_ready <port>
    local port=$1 waited=0
    while (( waited < READY_TIMEOUT )); do
        curl -sf -m 3 "http://localhost:$port/v1/models" >/dev/null 2>&1 && {
            echo "vllm :$port ready after ${waited}s"; return 0; }
        # a server that already died will never answer; say so now rather
        # than after READY_TIMEOUT
        if [[ -n ${PIDS[$port]:-} ]] && ! kill -0 "${PIDS[$port]}" 2>/dev/null; then
            echo "vllm :$port exited during start-up -- see $LOG_DIR/vllm_$port.log" >&2
            return 1
        fi
        sleep 5; waited=$(( waited + 5 ))
    done
    echo "vllm :$port did not come up in ${READY_TIMEOUT}s -- see $LOG_DIR/vllm_$port.log" >&2
    return 1
}

rc=0
started=()
for port in "${WANTED[@]}"; do serve "$port" && started+=("$port") || rc=1; done
# a port that could not be started (unknown, GPU count != VLLM_TP) is not waited for
for port in "${started[@]}"; do wait_ready "$port" || rc=1; done
exit $rc
