#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:?set MODEL to a local path or Hugging Face model id}"
PORT="${PORT:-8000}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
exec python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --host "${HOST:-127.0.0.1}" \
  --port "$PORT" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --max-model-len "$MAX_MODEL_LEN"
