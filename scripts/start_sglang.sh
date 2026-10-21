#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:?set MODEL to a local path or Hugging Face model id}"
PORT="${PORT:-30000}"
MEM_FRACTION="${MEM_FRACTION:-0.85}"
exec python3 -m sglang.launch_server \
  --model-path "$MODEL" \
  --host "${HOST:-127.0.0.1}" \
  --port "$PORT" \
  --mem-fraction-static "$MEM_FRACTION"
