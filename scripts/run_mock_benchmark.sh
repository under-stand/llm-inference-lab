#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
python3 -m llmbench.mock_server --port 18080 --token-delay-ms 4 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
sleep 0.2
python3 -m llmbench.benchmark \
  --base-url http://127.0.0.1:18080 \
  --model mock-model \
  --warmup-requests 2 \
  --requests 20 \
  --concurrency 4 \
  --max-tokens 24 \
  --output results/mock.json
