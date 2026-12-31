# LLM Inference Lab

This project is a reproducible benchmark harness for OpenAI-compatible LLM
servers such as vLLM and SGLang. It measures first-token latency, per-token
latency, end-to-end latency, throughput, errors, and output consistency.

The client uses only the Python standard library. A local mock server is
included so the benchmark and report pipeline can be tested without a model or
extra packages.

## Docs

* `docs/MECHANISMS.md` — schedule cap, continuous batching / PagedAttention, EP / Wide-EP, EPLB (problem → knob → observable → boundary)
* `docs/V1_SOURCE_AUDIT.md` — line-accurate vLLM `0.11.0` V1 unified scheduler (`scheduler.py`), paged KV `block_table -> slot_mapping` translation, and L20 empirical reconciliation (`max_num_seqs` queueing vs `#64460` ISL over-admission preemption churn & `#63399` workspace-to-KV conservation)
* `docs/FRONTIER_KV_AND_SELECTIVE_ATTN.md` — executable first-principles models of **BraidKV** (`arXiv:2612.16196`, tool-aware suffix bandwidth-demand KV placement across HBM/DRAM/SSD) and **Ark** (`arXiv:2612.06276`, write-time packed selective softmax + linear recurrent shared normalizer avoiding the `1 - (1 - alpha)^32` SIMT warp-divergence trap)
* `docs/MATH_FOUNDATIONS_VERIFIED.md` — executable proofs for strictly proper scoring rules (`CE / KL / Spherical / RPS` -> `RLCD`), high-dimensional `<q, k> / sqrt(d)` entropy & Jacobian collapse, lossless speculative decoding (`1 - D_TV`, Pinsker bound, `E[X]`), and Störmer–Verlet symplectic heavy-ball momentum (`arXiv:2612.10227`)
* `docs/LOOPED_AND_HYBRID_MODELS.md` — analytical & simulation models for **Looped Transformer + Floodgates** parallel `[MASK]` multi-token drafting (`arXiv:2610.40325`, `arXiv:2611.33896`) and **Olmicro (`80% Gated DeltaNet + 20% Full Attention`) vs ModernBERT (`2/3 Local + 1/3 Global`)** context-length crossover
* `llmbench/wide_ep_and_hybrid_serving.py` — pure-stdlib executable models (`v0.2.0`) for **DeepSeek V4 / DeepInfer Wide-EP (`EP64..128`) All-to-All vs HBM Decode Roofline**, **Homogeneous EPLB**, **Topology-Aware Asymmetric-Fabric EPLB (`C12` live 3-node `Blackwell + Ada` calibration defeating the `2.66x` topology-blind trap)**, **Heterogeneous PD Disaggregation KV Wire Break-Even (`BF16` vs `FP8` vs `2KB-INT4`)**, **SWA-128 YOCO vs `3:1` Per-Column `FP8` `Gated-DeltaNet` (`12.38 MiB/seq`) Memory Footprint**, **DSpark Confidence-Scheduled Variable-Length MTP Goodput**, and **PivotRL Variance-Ranked Rollout Surgery + Critic/GRPO Crossover `N*` (`C13`)**
* `llmbench/mla_and_thin_matmul_roofline.py` — pure-stdlib executable models (`v0.3.0`) synced with `polymorphic-kernel-lab v1.4.0–v1.5.0`: **1M-context 4-architecture KV capacity** (`Dense GQA-8 BF16` vs `SWA-4096` vs `Pure Mamba-2 SSM` vs `3:1 GDN FP8 + Absorbed-MLA INT4+FP8 354 B/tok`, `~46x` reduction with exact global attention), **single-pass `#28` (`1.000x`) vs multi-pass `#27` (`4.8136x`) Absorbed-MLA + `96 MiB` L2 residency cliff (`142,179` tokens)**, and **Thin-MatMul Decode Roofline vs Bilinear FMM falsification** (`M <= 64` memory-bound slowdown vs `W4A16` win)
* `docs/LEARNING.md` — staged path from current L20 evidence to multi-GPU MoE A/B

## Current conclusions (L20 / vLLM 0.11.0)

- Warm concurrency 1: ~0.937 RPS, TTFT P95 ~51.4 ms, TPOT ~32.8 ms (`results/real-vllm/`).
- Warm concurrency 2 with `max_num_seqs=1`: TTFT P95 ~1.10 s while TPOT stays flat → **queueing under a schedule cap**, not decode collapse.
- KV cache was large enough on paper; effective concurrency was still capped by `max_num_seqs`.
- **`max_num_seqs` matrix completed 2026-10-21** (12 cells): raising the cap restores TTFT under concurrency and scales RPS (~3.37 at c4). **Recommend `max_num_seqs=4`** for this short-text AWQ setup (MNS 8 ≈ MNS 4 at concurrency ≤ 4). See `results/real-vllm/matrix/SUMMARY.md` and `PLAN-max-num-seqs.md`.
- **Two-sided `max_num_seqs` envelope verified against vLLM V1 source & L20 KV-saturated experiments**:
  - Too low (`MNS < concurrency`, `scheduler.py:337`): artificial waiting queue spikes TTFT (`51.6 ms -> 1116.2 ms`) with flat TPOT (`~33 ms`).
  - Too high (`MNS > floor(KV_pool_tokens / E[ISL + OSL])`, `scheduler.py:423,471` -> `271`): ISL-only admission over-commits a tight `3,392`-token (`212`-block) pool (`ISL=404, OSL=256`), causing **23 LIFO preemptions** (`num_computed_tokens = 0` recompute) at `MNS=16` vs **0 preemptions** at peak-fit `MNS=5`.
  - Startup workspace conservation (`#63399`): shrinking FlashInfer workspace `256 MiB -> 32 MiB` on `Qwen2.5-1.5B` BF16 (`448 KiB/block`) recovers **`+512` KV blocks** (`59,970 -> 60,482`), matching `224 MiB / 448 KiB = 512.0` exactly.


## Quick start

```bash
python3 -m llmbench.mock_server --port 18080 --token-delay-ms 4
python3 -m llmbench.benchmark \
  --base-url http://127.0.0.1:18080 \
  --model mock-model \
  --warmup-requests 2 \
  --requests 20 \
  --concurrency 4 \
  --max-tokens 24 \
  --output results/mock.json
```

Run the built-in tests and V1 scheduler / block-table mechanism simulator:

```bash
python3 -m unittest discover -s tests -v
python3 -m llmbench.v1_scheduler_sim
python3 -m llmbench.kv_bandwidth_sched
python3 -m llmbench.prob_and_sampling_math
python3 -m llmbench.looped_and_hybrid_models
python3 -m llmbench.mla_and_thin_matmul_roofline
```

## Real vLLM/SGLang endpoint

Both servers can expose the same endpoint shape. Start one server separately,
then point the harness at it:

```bash
MODEL=/models/Qwen2.5-7B-Instruct MAX_NUM_SEQS=4 bash scripts/start_vllm.sh
# or
MODEL=/models/Qwen2.5-7B-Instruct PORT=30000 bash scripts/start_sglang.sh
```

```bash
python3 -m llmbench.benchmark \
  --base-url http://127.0.0.1:8000 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --requests 100 \
  --warmup-requests 5 \
  --concurrency 8 \
  --max-tokens 128 \
  --seed 17 \
  --prompt "Explain KV cache paging in three sentences." \
  --output results/qwen-vllm-c8.json
```

Repeat the exact same request matrix against SGLang and compare TTFT, TPOT,
P95 latency, throughput, GPU memory, and `unique_outputs` under a fixed seed.
GPU memory should be collected separately with `nvidia-smi` or the serving
runtime metrics.

## Recommended experiment matrix

Keep the model, prompt set, sampling parameters, and warmup policy fixed. The
`--warmup-requests` calls are executed before timing and are excluded from the
reported measured summary. Vary
one factor at a time:

* vLLM versus SGLang
* concurrency 1, 4, 8, 16
* prefix-cache enabled versus disabled
* FP16/BF16 versus FP8/AWQ/GPTQ where supported
* short, medium, and long prompts

The output JSON is intentionally simple enough to commit as an experiment
artifact. A strong portfolio result includes the command line, hardware and
software versions, summary metrics, and a short explanation of regressions.

The first real L20 run is recorded in `results/real-vllm/EXPERIMENT.md`; it
includes the vLLM Marlin kernel, KV-cache capacity, warm/cold comparison, and
the two startup failures that were diagnosed and fixed.
