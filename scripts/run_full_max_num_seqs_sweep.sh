#!/usr/bin/env bash
# Full max_num_seqs matrix: restart vLLM per MNS, then client concurrencies.
set -euo pipefail

LAB="/mnt/sample03/lijiegang/lijiegang_l20/l20-03-img/projects/llm-inference-lab"
MODEL_HOST="/data3/luyunli/agent/opensource_model/cyankiwi/Qwen3-VL-30B-A3B-Instruct-AWQ-4bit"
IMAGE="qwen3-l20-infer:20260717-v3-agent"
CNAME="lijiegang-vllm-mns-sweep"
PORT=18081
SERVED_NAME="qwen3-vl-awq"
OUT_DIR="$LAB/results/real-vllm/matrix"
LOG_DIR="$OUT_DIR/logs"
MNS_LIST=(1 2 4 8)
STAMP="$(date +%Y%m%d-%H%M%S)"
SUMMARY="$OUT_DIR/SUMMARY-${STAMP}.md"

mkdir -p "$OUT_DIR" "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/sweep-${STAMP}.log") 2>&1

echo "=== sweep start $(date -Iseconds) ==="
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv

cleanup() {
  echo "=== cleanup $(date -Iseconds) ==="
  sudo -n docker rm -f "$CNAME" >/dev/null 2>&1 || true
}
trap cleanup EXIT

sudo -n docker rm -f "$CNAME" >/dev/null 2>&1 || true
sudo -n docker run -d --name "$CNAME" --gpus all --network host \
  -e HOME=/tmp \
  -e XDG_CACHE_HOME=/tmp/.cache \
  -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
  -e HF_HOME=/tmp/hf \
  -v "$MODEL_HOST:/models/base:ro" \
  -v "$LAB:/lab" \
  "$IMAGE" \
  sleep infinity

for i in $(seq 1 30); do
  sudo -n docker exec "$CNAME" true 2>/dev/null && break
  sleep 1
done

{
  echo "# max_num_seqs matrix summary"
  echo
  echo "- Started: $(date -Iseconds)"
  echo "- Image: \`$IMAGE\`"
  echo "- Model host path: \`$MODEL_HOST\`"
  echo "- Served name: \`$SERVED_NAME\`"
  echo "- Port: $PORT"
  echo "- Fixed: max_model_len=1024, gpu_memory_utilization=0.60, enforce_eager, limit_mm JSON image/video 0, max_num_batched_tokens=1024"
  echo "- Client: prompt fixed, max_tokens=32, seed=17, warmup=2, measured=4"
  echo
  echo "| max_num_seqs | concurrency | RPS | TTFT P95 ms | TPOT mean ms | unique_outputs | artifact |"
  echo "| ---: | ---: | ---: | ---: | ---: | ---: | --- |"
} > "$SUMMARY"

wait_healthy() {
  local url="http://127.0.0.1:${PORT}/health"
  for i in $(seq 1 180); do
    if curl -sf "$url" >/dev/null 2>&1; then
      echo "healthy after ${i} checks"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: server not healthy on $url"
  sudo -n docker exec "$CNAME" tail -80 /tmp/vllm-mns-latest.log || true
  return 1
}

stop_vllm() {
  sudo -n docker exec "$CNAME" bash -lc 'pkill -f vllm.entrypoints.openai.api_server || true' || true
  sleep 4
}

for mns in "${MNS_LIST[@]}"; do
  echo "======== max_num_seqs=$mns ========"
  stop_vllm
  srv_log="/tmp/vllm-mns${mns}.log"
  sudo -n docker exec "$CNAME" bash -lc "ln -sf ${srv_log} /tmp/vllm-mns-latest.log"
  sudo -n docker exec -d "$CNAME" bash -lc "export HOME=/tmp XDG_CACHE_HOME=/tmp/.cache TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor HF_HOME=/tmp/hf; python3 -m vllm.entrypoints.openai.api_server --model /models/base --host 127.0.0.1 --port ${PORT} --served-model-name ${SERVED_NAME} --trust-remote-code --max-model-len 1024 --max-num-seqs ${mns} --max-num-batched-tokens 1024 --gpu-memory-utilization 0.60 --enforce-eager --limit-mm-per-prompt '{\"image\":0,\"video\":0}' > ${srv_log} 2>&1"
  echo "server log inside container: $srv_log"
  wait_healthy
  sudo -n docker exec "$CNAME" tail -40 "$srv_log" || true

  ( cd "$LAB" && \
    BASE_URL="http://127.0.0.1:${PORT}" \
    MODEL="$SERVED_NAME" \
    SERVER_MAX_NUM_SEQS="$mns" \
    OUT_DIR="$OUT_DIR" \
    bash "$LAB/scripts/run_max_num_seqs_matrix.sh" )

  python3 - "$OUT_DIR" "$mns" "$SUMMARY" <<'PY'
import json, glob, os, sys
out_dir, mns, summary = sys.argv[1:4]
files = sorted(glob.glob(f"{out_dir}/mns{mns}-c*-*.json"), key=os.path.getmtime)[-3:]
with open(summary, "a") as sf:
    if not files:
        sf.write(f"| {mns} | - | - | - | - | - | missing |\n")
    for f in files:
        d = json.load(open(f))
        s = d.get("summary", d)
        name = os.path.basename(f)
        try:
            c = name.split("-c")[1].split("-")[0]
        except Exception:
            c = "?"
        rps = s.get("throughput_rps") or s.get("requests_per_second")
        if rps is None and isinstance(s.get("throughput"), dict):
            rps = s["throughput"].get("rps")
        ttft = s.get("ttft_p95_ms") or s.get("ttft_ms_p95")
        if ttft is None and isinstance(s.get("ttft"), dict):
            ttft = s["ttft"].get("p95") or s["ttft"].get("p95_ms")
        tpot = s.get("tpot_mean_ms") or s.get("tpot_ms_mean")
        if tpot is None and isinstance(s.get("tpot"), dict):
            tpot = s["tpot"].get("mean") or s["tpot"].get("mean_ms")
        uniq = s.get("unique_outputs")
        sf.write(f"| {mns} | {c} | {rps} | {ttft} | {tpot} | {uniq} | `{name}` |\n")
PY

  stop_vllm
  sleep 5
  nvidia-smi --query-gpu=memory.used,memory.free --format=csv
done

echo >> "$SUMMARY"
echo "- Finished: $(date -Iseconds)" >> "$SUMMARY"
echo "=== sweep done $(date -Iseconds) summary=$SUMMARY ==="
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv
