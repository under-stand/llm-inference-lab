# Mechanisms map

This note maps serving mechanisms to **what we can measure in this lab**.
Each entry uses the same four-part template:

1. **Problem** — what slows down or idles
2. **Knob** — flag / env that changes the behavior
3. **Observable** — metric that separates causes
4. **Boundary** — when the knob does nothing (or hurts)

Link measured claims back to `results/real-vllm/EXPERIMENT.md`. Do not paste
marketing percentages from elsewhere into conclusions.

---

## 1. Schedule hard-cap (`max_num_seqs`) — measured on L20

| | |
| --- | --- |
| **Problem** | Concurrent clients wait even when KV looks free |
| **Knob** | `--max-num-seqs` / `MAX_NUM_SEQS` in `scripts/start_vllm.sh` |
| **Observable** | TTFT rises while TPOT stays flat (queue vs decode) |
| **Boundary** | If TPOT also blows up, look at compute/memory bandwidth, not only the queue |

Evidence: warm c1 vs c2 with `max_num_seqs=1` in `results/real-vllm/EXPERIMENT.md`
(Mechanism interpretation). **Sweep completed 2026-10-21** — curated table
`results/real-vllm/matrix/SUMMARY.md`; recommend `max_num_seqs=4` for the short-text
L20 AWQ config (MNS 8 ≈ MNS 4 at concurrency ≤ 4). Plan archive:
`PLAN-max-num-seqs.md` + `scripts/run_max_num_seqs_matrix.sh`.

---

## 2. Continuous batching / PagedAttention — conceptual baseline

| | |
| --- | --- |
| **Problem** | Idle GPU between requests; fragmented KV |
| **Knob** | Engine defaults; related: `max_num_batched_tokens`, `gpu_memory_utilization` |
| **Observable** | Throughput (RPS / tokens/s), KV util, admission rate under load |
| **Boundary** | Still gated by `max_num_seqs` and model length; paging alone does not raise the schedule cap |

Use these as vocabulary when reading vLLM scheduler docs. Add a "testable
prediction" in EXPERIMENT when you change one of these knobs.

---

## 3. Expert Parallel (EP / Wide-EP) — multi-GPU MoE only

| | |
| --- | --- |
| **Problem** | MoE experts do not fit / saturate a single GPU; need to shard experts |
| **Knob** | Expert-parallel enablement (vLLM serving EP flags; see commented block in `scripts/start_vllm.sh`) |
| **Observable** | tokens/s/GPU, per-rank busy time, expert placement locality |
| **Boundary** | **Single-GPU L20 cannot reproduce Wide-EP numbers.** `EP ≈ TP × DP` is a cluster topology story. This lab records `parallelism: {tp,dp,ep}` in result meta as `1/1/1` until multi-GPU is available. |

Relation to this project’s model: Qwen3-VL-30B-A3B is MoE-shaped, but the
recorded L20 run was single-process. Do not claim EP gains without a multi-GPU
A/B under fixed prompt/seed/SLO.

---

## 4. Expert load balancing (EPLB) — multi-GPU MoE only

| | |
| --- | --- |
| **Problem** | Routing skew: some EP ranks busy, others idle |
| **Knob** | EPLB enable + rebalance interval (commented template in `start_vllm.sh`) |
| **Observable** | Expert load balancedness (e.g. avg/max), TTFT/TPOT under skewed traffic, tokens/s/GPU |
| **Boundary** | Needs redundant expert capacity (VRAM cost). Useless / misleading on single GPU. Marketing "≈ DeepInfer decode" deltas are **not** transferable without the same hardware and workload. |

When hardware allows: same model + prompts, EPLB off vs on, report balancedness
alongside latency—not latency alone.

---

## Result JSON meta (convention)

When writing new result dumps, prefer:

```json
"meta": {
  "parallelism": {"tp": 1, "dp": 1, "ep": 1, "eplb": false},
  "max_num_seqs": 1,
  "max_num_batched_tokens": 1024
}
```

Fill real values once multi-GPU runs exist.

---

## Resume one-liner (keep honest)

"Separated queueing vs decode with TTFT/TPOT under a `max_num_seqs` cap; MoE
expert skew is the next layer (EP/EPLB) once multi-GPU is available."
