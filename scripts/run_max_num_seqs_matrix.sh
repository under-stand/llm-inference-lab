#!/usr/bin/env bash
# Sweep max_num_seqs x concurrency against a running OpenAI-compatible server.
# Does NOT start vLLM for you: start one server per MAX_NUM_SEQS value, then run
# this script with BASE_URL/MODEL pointing at it. See results/real-vllm/PLAN-max-num-seqs.md.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
MODEL="${MODEL:?set MODEL to the served model id}"
OUT_DIR="${OUT_DIR:-$ROOT/results/real-vllm/matrix}"
PROMPT="${PROMPT:-Explain KV cache paging in three sentences.}"
MAX_TOKENS="${MAX_TOKENS:-32}"
SEED="${SEED:-17}"
WARMUP="${WARMUP:-2}"
REQUESTS="${REQUESTS:-4}"
# Tag this sweep with the server-side max_num_seqs you launched with.
SERVER_MAX_NUM_SEQS="${SERVER_MAX_NUM_SEQS:?set SERVER_MAX_NUM_SEQS to the vLLM --max-num-seqs used for this server}"
CONCURRENCIES="${CONCURRENCIES:-1 2 4}"

mkdir -p "$OUT_DIR"
stamp="$(date +%Y%m%d-%H%M%S)"
meta="$OUT_DIR/meta-mns${SERVER_MAX_NUM_SEQS}-${stamp}.txt"
{
  echo "BASE_URL=$BASE_URL"
  echo "MODEL=$MODEL"
  echo "SERVER_MAX_NUM_SEQS=$SERVER_MAX_NUM_SEQS"
  echo "PROMPT=$PROMPT"
  echo "MAX_TOKENS=$MAX_TOKENS"
  echo "SEED=$SEED"
  echo "WARMUP=$WARMUP"
  echo "REQUESTS=$REQUESTS"
  echo "CONCURRENCIES=$CONCURRENCIES"
  echo "started_at=$(date -Iseconds)"
} > "$meta"

for c in $CONCURRENCIES; do
  out="$OUT_DIR/mns${SERVER_MAX_NUM_SEQS}-c${c}-${stamp}.json"
  echo "=== max_num_seqs=$SERVER_MAX_NUM_SEQS concurrency=$c -> $out ==="
  python3 -m llmbench.benchmark \
    --base-url "$BASE_URL" \
    --model "$MODEL" \
    --prompt "$PROMPT" \
    --max-tokens "$MAX_TOKENS" \
    --seed "$SEED" \
    --warmup-requests "$WARMUP" \
    --requests "$REQUESTS" \
    --concurrency "$c" \
    --output "$out"
done

echo "done. meta=$meta"
