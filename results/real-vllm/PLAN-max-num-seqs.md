# Plan: max_num_seqs sweep — COMPLETED

Status: **completed** 2026-10-21 (Asia/Shanghai). Curated results: `matrix/SUMMARY.md`.
Original hypothesis retained below for the evidence chain.

## Hypothesis

With KV cache capacity already large (~9.46 GiB / ~103k tokens on the L20 run), raising `max_num_seqs` should:

1. Keep TPOT roughly flat (decode still token-bound).
2. Lower TTFT P95 under concurrency > 1 (less head-of-line blocking).
3. Raise throughput until either GPU compute, `max_num_batched_tokens`, or KV pressure becomes the new limit.

If TTFT stays high after raising `max_num_seqs`, look for other serializing flags (`enforce_eager`, single-GPU sync, client-side limits) before blaming KV size.

## Outcome (2026-10-21)

| Decision rule | Result |
| --- | --- |
| Confirmed scheduling bottleneck | **Yes** — TTFT collapsed when `max_num_seqs ≥ concurrency`; TPOT flat ~33–35 ms |
| New compute bottleneck | **Not yet** on this grid — MNS 4 and 8 match at concurrency 4 (~3.37 RPS) |
| KV / memory wall | **No** — no OOM/preemption in the 12 cells |

**Recommended default:** `max_num_seqs=4` for this short-text AWQ L20 config; see `matrix/SUMMARY.md` caveats.

## Fixed factors (as run)

| Factor | Value |
| --- | --- |
| GPU | NVIDIA L20 |
| Model | Qwen3-VL-30B-A3B-Instruct AWQ 4-bit |
| vLLM | 0.11.0 |
| Prompt | `Explain KV cache paging in three sentences.` |
| `max_tokens` | 32 |
| `temperature` | 0 |
| `seed` | 17 |
| Warmup | 2 |
| Measured requests | 4 per cell |
| `gpu_memory_utilization` | 0.60 |
| Multimodal | disabled (`image=0,video=0`) |

## Sweep grid (executed)

| Server `max_num_seqs` | Client concurrency |
| ---: | --- |
| 1 | 1, 2, 4 |
| 2 | 1, 2, 4 |
| 4 | 1, 2, 4 |
| 8 | 1, 2, 4 |

Runner: `scripts/run_full_max_num_seqs_sweep.sh`.

## How to re-run

```bash
# Full Docker restart × MNS grid (L20 lab checkout)
bash scripts/run_full_max_num_seqs_sweep.sh

# Or client-only against an already-running server:
MODEL=<served-model-id> \
SERVER_MAX_NUM_SEQS=4 \
BASE_URL=http://127.0.0.1:18081 \
bash scripts/run_max_num_seqs_matrix.sh
```

## Resume / interview talking point

"I used TTFT vs TPOT under controlled `max_num_seqs` to separate queueing from decode cost, then swept the schedule limit and showed TTFT recover and RPS scale once the cap meets concurrency — recommending `max_num_seqs=4` for this L20 short-text setup."
