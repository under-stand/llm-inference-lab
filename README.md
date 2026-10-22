# LLM Inference Lab

This project is a reproducible benchmark harness for OpenAI-compatible LLM
servers such as vLLM and SGLang. It measures first-token latency, per-token
latency, end-to-end latency, throughput, errors, and output consistency.

The client uses only the Python standard library. A local mock server is
included so the benchmark and report pipeline can be tested without a model or
extra packages.

## Docs

* `docs/MECHANISMS.md` — schedule cap, continuous batching / PagedAttention, EP / Wide-EP, EPLB (problem → knob → observable → boundary)
* `docs/LEARNING.md` — staged path from current L20 evidence to multi-GPU MoE A/B

## Current conclusions (L20 / vLLM 0.11.0)

- Warm concurrency 1: ~0.937 RPS, TTFT P95 ~51.4 ms, TPOT ~32.8 ms (`results/real-vllm/`).
- Warm concurrency 2 with `max_num_seqs=1`: TTFT P95 ~1.10 s while TPOT stays flat → **queueing under a schedule cap**, not decode collapse.
- KV cache was large enough on paper; effective concurrency was still capped by `max_num_seqs`.
- **`max_num_seqs` matrix completed 2026-10-21** (12 cells): raising the cap restores TTFT under concurrency and scales RPS (~3.37 at c4). **Recommend `max_num_seqs=4`** for this short-text AWQ setup (MNS 8 ≈ MNS 4 at concurrency ≤ 4). See `results/real-vllm/matrix/SUMMARY.md` and `PLAN-max-num-seqs.md`.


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

Run the built-in tests:

```bash
python3 -m unittest discover -s tests -v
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
