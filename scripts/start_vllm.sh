#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:?set MODEL to a local path or Hugging Face model id}"
PORT="${PORT:-8000}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
LIMIT_MM="${LIMIT_MM:-}"

# --- Parallelism (defaults: single-GPU lab) ---
# Record these in result JSON meta even when all are 1 / false.
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
DATA_PARALLEL_SIZE="${DATA_PARALLEL_SIZE:-1}"
# Expert Parallel / EPLB: multi-GPU MoE only. Keep OFF on single L20.
# See docs/MECHANISMS.md §3–4. Uncomment and set ENABLE_*=1 when you have
# enough GPUs and a MoE checkpoint; verify exact flag names against your
# installed vLLM version before enabling.
ENABLE_EXPERT_PARALLEL="${ENABLE_EXPERT_PARALLEL:-0}"
ENABLE_EPLB="${ENABLE_EPLB:-0}"
# EPLB_STEP_INTERVAL="${EPLB_STEP_INTERVAL:-3000}"   # example; confirm in docs
# Example future launch (DO NOT enable on 1×L20):
#   TENSOR_PARALLEL_SIZE=2 ENABLE_EXPERT_PARALLEL=1 ENABLE_EPLB=1 \
#     MODEL=... bash scripts/start_vllm.sh

args=(
  --model "$MODEL"
  --host "${HOST:-127.0.0.1}"
  --port "$PORT"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --max-model-len "$MAX_MODEL_LEN"
)

if [[ -n "$MAX_NUM_SEQS" ]]; then
  args+=(--max-num-seqs "$MAX_NUM_SEQS")
fi
if [[ -n "$MAX_NUM_BATCHED_TOKENS" ]]; then
  args+=(--max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS")
fi
if [[ "$ENFORCE_EAGER" == "1" || "$ENFORCE_EAGER" == "true" ]]; then
  args+=(--enforce-eager)
fi
if [[ -n "$LIMIT_MM" ]]; then
  # Example: LIMIT_MM='{"image":0,"video":0}'
  args+=(--limit-mm-per-prompt "$LIMIT_MM")
fi

if [[ "$TENSOR_PARALLEL_SIZE" != "1" ]]; then
  args+=(--tensor-parallel-size "$TENSOR_PARALLEL_SIZE")
fi
# Data-parallel / expert-parallel / EPLB: wire only when explicitly enabled.
# Flag names differ across vLLM versions — confirm before un-commenting.
# if [[ "$DATA_PARALLEL_SIZE" != "1" ]]; then
#   args+=(--data-parallel-size "$DATA_PARALLEL_SIZE")
# fi
# if [[ "$ENABLE_EXPERT_PARALLEL" == "1" || "$ENABLE_EXPERT_PARALLEL" == "true" ]]; then
#   args+=(--enable-expert-parallel)
# fi
# if [[ "$ENABLE_EPLB" == "1" || "$ENABLE_EPLB" == "true" ]]; then
#   args+=(--enable-eplb)
#   # args+=(--eplb-config "{\"step_interval\": ${EPLB_STEP_INTERVAL}}")
# fi

exec python3 -m vllm.entrypoints.openai.api_server "${args[@]}"
