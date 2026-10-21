# Plan: max_num_seqs sweep (not yet run)

Status: **plan only** — no new numbers until the matrix below is executed.
Goal: close the loop from the warmup c1/c2 observation (`max_num_seqs=1` → queueing, not compute saturation).

## Hypothesis

With KV cache capacity already large (~9.46 GiB / ~103k tokens on the L20 run), raising `max_num_seqs` should:

1. Keep TPOT roughly flat (decode still token-bound).
2. Lower TTFT P95 under concurrency > 1 (less head-of-line blocking).
3. Raise throughput until either GPU compute, `max_num_batched_tokens`, or KV pressure becomes the new limit.

If TTFT stays high after raising `max_num_seqs`, look for other serializing flags (`enforce_eager`, single-GPU sync, client-side limits) before blaming KV size.

## Fixed factors (match EXPERIMENT.md when possible)

| Factor | Value |
| --- | --- |
| GPU | NVIDIA L20 |
| Model | Same AWQ checkpoint as EXPERIMENT.md (or document a deliberate change) |
| vLLM | Record exact version |
| Prompt | `Explain KV cache paging in three sentences.` |
| `max_tokens` | 32 |
| `temperature` | 0 |
| `seed` | 17 |
| Warmup | 2 (excluded from measured summary) |
| Measured requests | ≥4 per cell (8+ preferred if GPU time allows) |
| `gpu_memory_utilization` | 0.60 (or record if changed) |
| Multimodal | disabled for text-only (`image=0,video=0`) if applicable |

## Sweep grid

Vary **one server setting at a time**: restart vLLM for each `max_num_seqs`.

| Server `max_num_seqs` | Client concurrency |
| ---: | --- |
| 1 (baseline, already have warm c1/c2) | 1, 2, 4 |
| 2 | 1, 2, 4 |
| 4 | 1, 2, 4 |
| 8 | 1, 2, 4 |

Optional later (only after the grid above): change `max_num_batched_tokens`, enable CUDA graphs (`enforce_eager=false`), or long prompts.

## How to run

```bash
# Terminal A — example for max_num_seqs=4
MODEL=/path/to/model \
MAX_NUM_SEQS=4 \
MAX_MODEL_LEN=1024 \
GPU_MEMORY_UTILIZATION=0.60 \
ENFORCE_EAGER=1 \
LIMIT_MM='image=0,video=0' \
bash scripts/start_vllm.sh

# Terminal B — client sweep tagged with the same SERVER_MAX_NUM_SEQS
cd /path/to/llm-inference-lab
MODEL=<served-model-id> \
SERVER_MAX_NUM_SEQS=4 \
BASE_URL=http://127.0.0.1:8000 \
bash scripts/run_max_num_seqs_matrix.sh
```

Artifacts land in `results/real-vllm/matrix/` (gitignored JSON under `results/*.json` except `real-vllm/`; matrix JSON under `real-vllm/matrix/` will be tracked once committed — keep only intentional runs).

Update `.gitignore` if you want matrix dumps local-only until curated.

## Metrics to record per cell

- Throughput RPS, latency P50/P95
- TTFT P50/P95, TPOT mean/P95
- `unique_outputs` (seed=0 / temperature=0 should stay 1 after warmup)
- Server log lines for KV size and any preemption
- Optional: `nvidia-smi` utilization / memory during the measured window

## Decision rules (for the write-up)

- **Confirmed scheduling bottleneck**: TTFT drops sharply when `max_num_seqs` ≥ concurrency, TPOT flat.
- **New compute bottleneck**: throughput rises then flattens; TPOT increases with concurrency.
- **KV / memory wall**: OOMs, preemption, or KV utilization warnings appear before compute saturates.

## Resume / interview talking point

One sentence: "I used TTFT vs TPOT under controlled `max_num_seqs` to separate queueing from decode cost, then swept the schedule limit to show when the bottleneck moves."
