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
  # Example: LIMIT_MM='image=0,video=0'
  args+=(--limit-mm-per-prompt "$LIMIT_MM")
fi

exec python3 -m vllm.entrypoints.openai.api_server "${args[@]}"
