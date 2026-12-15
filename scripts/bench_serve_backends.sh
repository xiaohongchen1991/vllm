#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Measure `vllm bench serve` with the default MoE backend and with the Helion
# MoE backend, at several concurrency levels.
#
# Per backend: clear ~/.cache/vllm, start `vllm serve`, wait for startup, then
# run one `vllm bench serve` per batch size, clearing the GPU L2 cache before
# each run. The server is stopped between backends.
#
# Logs, in one directory per invocation (LOG_DIR):
#   script.log                 orchestration messages and bench summaries
#   server_<backend>.log       the `vllm serve` output
#   bench_<backend>.log        every `vllm bench serve` run for that backend,
#                              one section per batch size
#
# Usage: scripts/bench_serve_backends.sh

set -u -o pipefail

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL="Qwen/Qwen4-35B-A3B-FP8"
MAX_NUM_SEQS=64
MAX_NUM_BATCHED_TOKENS=1024             # tokens per step (decodes + prefill chunk)
MAX_CUDAGRAPH_CAPTURE_SIZE=256         # also raises the Helion MoE cutoff
TP=1
EP=false                                # true -> add --enable-expert-parallel
PORT=8000

BATCH_SIZES="64 64 32 16 8 4 2 1"
PROMPTS_PER_BATCH=64                    # PROMPTS = BATCH_SIZE * PROMPTS_PER_BATCH
WARMUPS_PER_BATCH=4                     # NUM_WARMUPS = BATCH_SIZE * WARMUPS_PER_BATCH

BACKENDS="default helion"               # "default" -> no --moe-backend flag
DATASET="random"                      # sharegpt | random
RANDOM_INPUT_LEN=1                      # used when DATASET=random
RANDOM_OUTPUT_LEN=256                   # used when DATASET=random
STARTUP_TIMEOUT_S=1800
SHUTDOWN_TIMEOUT_S=120

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${LOG_DIR:-$REPO/scripts/logs/serve_bench_$(date +%Y%m%d_%H%M%S)}"
DATASET_PATH="${DATASET_PATH:-$REPO/ShareGPT_V3_unfiltered_cleaned_split.json}"
VLLM_CACHE_DIR="${VLLM_CACHE_DIR:-$HOME/.cache/vllm}"
VLLM="$REPO/.venv/bin/vllm"
PYTHON="$REPO/.venv/bin/python"

export PATH="$REPO/.venv/bin:$PATH"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"

mkdir -p "$LOG_DIR"
SCRIPT_LOG="$LOG_DIR/script.log"
: > "$SCRIPT_LOG"

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$SCRIPT_LOG"; }

# ---------------------------------------------------------------------------
# Server lifecycle
# ---------------------------------------------------------------------------
server_pid=""

stop_server() {
    local pid="${server_pid:-}"
    server_pid=""
    [ -n "$pid" ] || return 0
    kill "$pid" 2>/dev/null
    local waited=0
    while kill -0 "$pid" 2>/dev/null && [ "$waited" -lt "$SHUTDOWN_TIMEOUT_S" ]; do
        sleep 2
        waited=$((waited + 2))
    done
    if kill -0 "$pid" 2>/dev/null; then
        log "server pid $pid did not exit after ${SHUTDOWN_TIMEOUT_S}s; killing it"
        kill -9 "$pid" 2>/dev/null
    fi
    # Engine-core children share the served model's command line.
    for p in $(pgrep -f "vllm serve --model ${MODEL}" 2>/dev/null); do
        kill "$p" 2>/dev/null
    done
    sleep 5
    log "server stopped"
}

trap 'stop_server' EXIT

start_server() {
    local backend="$1"
    local server_log="$LOG_DIR/server_${backend}.log"
    local -a cmd=(
        "$VLLM" serve
        --model "$MODEL"
        --trust-remote-code
        --max-num-seqs "$MAX_NUM_SEQS"
        # --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
        --max-cudagraph-capture-size "$MAX_CUDAGRAPH_CAPTURE_SIZE"
        --tensor-parallel-size "$TP"
        --reasoning-parser qwen4
        --enable-auto-tool-choice
        --tool-call-parser qwen4
        --no-enable-prefix-caching
        --port "$PORT"
    )
    if [ "$EP" = "true" ]; then
        cmd+=(--enable-expert-parallel)
    fi
    if [ "$backend" = "helion" ]; then
        cmd+=(--moe-backend helion)
    fi

    wait_for_port_free || return 1
    log "starting server ($backend): ${cmd[*]}"
    "${cmd[@]}" > "$server_log" 2>&1 &
    server_pid=$!
    log "server pid $server_pid, log $server_log"
}

wait_for_server() {
    local server_log="$1" pid="$2"
    local started=$SECONDS
    while [ $((SECONDS - started)) -lt "$STARTUP_TIMEOUT_S" ]; do
        if ! kill -0 "$pid" 2>/dev/null; then
            log "server exited during startup (see $server_log)"
            return 1
        fi
        if grep -q "Application startup complete" "$server_log" 2>/dev/null; then
            log "server ready after $((SECONDS - started))s"
            return 0
        fi
        sleep 2
    done
    log "server startup timed out after ${STARTUP_TIMEOUT_S}s"
    return 1
}

wait_for_port_free() {
    command -v curl >/dev/null 2>&1 || return 0
    local waited=0
    while curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1; do
        if [ "$waited" -ge 60 ]; then
            log "port ${PORT} is still serving after 60s; aborting"
            return 1
        fi
        sleep 2
        waited=$((waited + 2))
    done
    return 0
}

# ---------------------------------------------------------------------------
# Measurement steps
# ---------------------------------------------------------------------------
clear_vllm_cache() {
    log "clearing $VLLM_CACHE_DIR"
    rm -rf "$VLLM_CACHE_DIR"
}

clear_l2() {
    if ! "$PYTHON" "$SCRIPT_DIR/clear_l2_cache.py" >> "$SCRIPT_LOG" 2>&1; then
        log "L2 clear failed (see $SCRIPT_LOG)"
    fi
}

run_bench() {
    local backend="$1" bs="$2"
    local prompts=$((bs * PROMPTS_PER_BATCH))
    local warmups=$((bs * WARMUPS_PER_BATCH))
    local bench_log="$LOG_DIR/bench_${backend}.log"
    local -a dataset_args
    case "$DATASET" in
        sharegpt)
            dataset_args=(--dataset-name sharegpt --dataset-path "$DATASET_PATH")
            ;;
        random)
            dataset_args=(--dataset-name random
                --random-input-len "$RANDOM_INPUT_LEN"
                --random-output-len "$RANDOM_OUTPUT_LEN")
            ;;
        *)
            log "unknown DATASET '$DATASET' (expected sharegpt or random)"
            return 1
            ;;
    esac

    clear_l2

    log "bench ($backend, concurrency $bs, dataset $DATASET): prompts=$prompts warmups=$warmups -> $bench_log"
    {
        echo
        echo "===== bench ($backend, concurrency $bs, dataset $DATASET, prompts=$prompts," \
            "warmups=$warmups) $(date '+%F %T') ====="
    } >> "$bench_log"
    "$VLLM" bench serve \
        --backend vllm \
        --model "$MODEL" \
        --trust-remote-code \
        --endpoint /v1/completions \
        "${dataset_args[@]}" \
        --max-concurrency "$bs" \
        --num-warmups "$warmups" \
        --num-prompts "$prompts" \
        --ignore-eos \
        --port "$PORT" \
        >> "$bench_log" 2>&1
    local rc=$?
    if [ "$rc" -ne 0 ]; then
        log "bench failed (rc=$rc), see $bench_log"
        return 1
    fi
    {
        echo "---- bench result ($backend, concurrency $bs) ----"
        grep -E "Successful requests|Benchmark duration|throughput|TTFT|TPOT" \
            "$bench_log" || true
    } >> "$SCRIPT_LOG"
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
log "model=$MODEL max_num_seqs=$MAX_NUM_SEQS max_num_batched_tokens=$MAX_NUM_BATCHED_TOKENS max_cudagraph_capture_size=$MAX_CUDAGRAPH_CAPTURE_SIZE tp=$TP ep=$EP port=$PORT"
log "batches: $BATCH_SIZES (prompts=bs*$PROMPTS_PER_BATCH, warmups=bs*$WARMUPS_PER_BATCH)"
log "backends: $BACKENDS (L2 cleared before each bench)"
if [ "$DATASET" = "sharegpt" ]; then
    log "dataset: sharegpt ($DATASET_PATH)"
elif [ "$DATASET" = "random" ]; then
    log "dataset: random (input_len=$RANDOM_INPUT_LEN output_len=$RANDOM_OUTPUT_LEN)"
else
    log "unknown DATASET '$DATASET' (expected sharegpt or random)"
    exit 1
fi
log "vllm: $("$VLLM" --version 2>/dev/null | head -1)"
log "triton: $("$PYTHON" -c 'import triton; print(triton.__version__)' 2>/dev/null)"
log "git: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)"
log "log dir: $LOG_DIR"

if [ "$DATASET" = "sharegpt" ] && [ ! -f "$DATASET_PATH" ]; then
    log "dataset not found: $DATASET_PATH"
    exit 1
fi
if command -v curl >/dev/null 2>&1 \
    && curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1; then
    log "a server is already listening on port ${PORT}; aborting"
    exit 1
fi

for backend in $BACKENDS; do
    log "=== backend: $backend ==="
    clear_vllm_cache
    start_server "$backend" || { stop_server; continue; }
    if ! wait_for_server "$LOG_DIR/server_${backend}.log" "$server_pid"; then
        stop_server
        continue
    fi
    : > "$LOG_DIR/bench_${backend}.log"
    for bs in $BATCH_SIZES; do
        run_bench "$backend" "$bs"
    done
    stop_server
done

log "done"
"$PYTHON" "$SCRIPT_DIR/summarize_serve_bench.py" "$LOG_DIR" 2>&1 | tee -a "$SCRIPT_LOG" || true
