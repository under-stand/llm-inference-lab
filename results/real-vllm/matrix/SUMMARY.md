# max_num_seqs matrix summary (curated)

Status: **closed** — full 12-cell grid executed 2026-10-21 (Asia/Shanghai).
Raw auto-table: `SUMMARY-20261021-222455.md` (RPS only; TTFT/TPOT were `None` due to nested JSON keys). Metrics below are filled from the per-cell JSON under this directory.

## Config

| Item | Value |
| --- | --- |
| Date (Asia/Shanghai) | 2026-10-21 22:24–22:32 |
| GPU | NVIDIA L20 |
| Model | Qwen3-VL-30B-A3B-Instruct AWQ 4-bit (served `qwen3-vl-awq`) |
| Image | `qwen3-l20-infer:20260717-v3-agent` |
| vLLM | 0.11.0 (same stack as EXPERIMENT.md) |
| Port | 18081 |
| Fixed server | `max_model_len=1024`, `gpu_memory_utilization=0.60`, `enforce_eager`, `max_num_batched_tokens=1024`, multimodal limits image/video = 0 |
| Client | fixed prompt, `max_tokens=32`, `seed=17`, warmup=2, measured=4 |
| Grid | `max_num_seqs` ∈ {1,2,4,8} × concurrency ∈ {1,2,4} |
| Runner | `scripts/run_full_max_num_seqs_sweep.sh` → `scripts/run_max_num_seqs_matrix.sh` |

No OOM / preemption observed in this grid (all cells succeeded).

## Matrix results

| max_num_seqs | concurrency | RPS | TTFT P95 ms | TPOT mean ms | unique_outputs | artifact |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | 0.927 | 51.6 | 33.13 | 1 | `mns1-c1-20261021-222729.json` |
| 1 | 2 | 0.939 | 1116.2 | 33.03 | 1 | `mns1-c2-20261021-222729.json` |
| 1 | 4 | 0.935 | 3094.8 | 33.03 | 1 | `mns1-c4-20261021-222729.json` |
| 2 | 1 | 0.923 | 51.9 | 33.26 | 1 | `mns2-c1-20261021-222850.json` |
| 2 | 2 | 1.721 | 91.4 | 34.90 | 2 | `mns2-c2-20261021-222850.json` |
| 2 | 4 | 1.731 | 1228.6 | 34.77 | 2 | `mns2-c4-20261021-222850.json` |
| 4 | 1 | 0.938 | 51.4 | 32.74 | 1 | `mns4-c1-20261021-223025.json` |
| 4 | 2 | 1.746 | 90.5 | 34.39 | 1 | `mns4-c2-20261021-223025.json` |
| 4 | 4 | 3.372 | 119.3 | 34.38 | 1 | `mns4-c4-20261021-223025.json` |
| 8 | 1 | 0.937 | 51.4 | 32.76 | 1 | `mns8-c1-20261021-223144.json` |
| 8 | 2 | 1.753 | 90.4 | 34.19 | 1 | `mns8-c2-20261021-223144.json` |
| 8 | 4 | 3.373 | 120.0 | 34.37 | 1 | `mns8-c4-20261021-223144.json` |

## Conclusion / recommendation

- **Confirmed schedule bottleneck:** with `max_num_seqs=1`, concurrency 2/4 keeps RPS ≈0.93 while TTFT P95 climbs to ~1.1 s / ~3.1 s; TPOT stays ~33 ms → queueing, not decode collapse.
- **Raising the cap works:** when `max_num_seqs ≥ concurrency`, TTFT P95 returns to ~50–120 ms and RPS scales (~0.94 → ~1.75 → ~3.37 for c1/c2/c4).
- **Recommendation for this workload (short text, max_tokens=32, gpu_mem=0.60, eager):** default **`max_num_seqs=4`**. At concurrency 4 it matches `max_num_seqs=8` (RPS 3.372 vs 3.373; TTFT P95 ~119–120 ms). Prefer 4 over 8 until a higher-concurrency or longer-context grid shows a new limit.
- Use **`max_num_seqs=8`** only if you expect sustained concurrency >4 or want headroom before re-tuning `max_num_batched_tokens` / CUDA graphs.

## Caveats

- Small measured N (4 requests/cell); treat as mechanism confirmation, not SLO certification.
- `enforce_eager=true` — CUDA-graph gains not measured.
- Short decode (`max_tokens=32`); longer generations may shift the bottleneck toward compute/KV.
- Multimodal disabled; VL image paths not covered.
- `unique_outputs=2` on two `max_num_seqs=2` cells — mild nondeterminism under that setting; MNS 4/8 stayed at 1.
- Auto SUMMARY left TTFT/TPOT blank (nested `ttft_ms.p95` / `tpot_ms.mean`); this curated file is the source of truth for the write-up.
- Weight host path omitted here (soft-desensitized); identify by model name + AWQ 4-bit.

## Related

- First-run evidence: `../EXPERIMENT.md`
- Prior plan (now completed): `../PLAN-max-num-seqs.md`
- Mechanisms map: `../../docs/MECHANISMS.md`
