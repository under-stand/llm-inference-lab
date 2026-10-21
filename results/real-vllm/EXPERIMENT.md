# Real vLLM Experiment

Date: 2026-09-24

## Environment

* GPU: NVIDIA L20, 46,068 MiB
* Model: Qwen3-VL-30B-A3B-Instruct AWQ 4-bit, compressed-tensors format
* vLLM: 0.11.0
* Runtime: CUDA 12.4 container, PyTorch 2.8.0
* Existing image services remained running and used about 13.8 GiB before the experiment.

Server configuration:

```text
max_model_len=1024
max_num_seqs=1
max_num_batched_tokens=1024
gpu_memory_utilization=0.60
enforce_eager=true
limit_mm_per_prompt={image:0,video:0}
```

vLLM loaded the model with `MarlinLinearKernel` / `CompressedTensorsWNA16MarlinMoEMethod`
and FlashAttention. Model weights used 17.13 GiB. The engine created a 9.46 GiB
KV cache with 103,328 tokens, reported as 100.91x concurrency for a 1,024-token
request.

## Benchmark

The harness sent the same prompt, `max_tokens=32`, `temperature=0`, and `seed=17`.
All requests succeeded and generated 256 tokens per run.

| Run | Requests | Concurrency | Throughput | Mean latency | P50 | P95 | TTFT P95 | TPOT mean | Unique outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cold c1 | 8 | 1 | 0.863 RPS | 1159.2 ms | 1075.6 ms | 1512.7 ms | 482.9 ms | 33.08 ms | 2 |
| c2 | 8 | 2 | 0.938 RPS | 2001.4 ms | 2126.6 ms | 2150.6 ms | 1120.6 ms | 33.20 ms | 1 |
| warm c1 | 8 | 1 | 0.931 RPS | 1073.4 ms | 1072.3 ms | 1077.8 ms | 52.7 ms | 32.98 ms | 1 |

The first cold c1 request produced a semantically equivalent alternate phrase;
after warmup, all measured c1 outputs were identical. This is why future runs
must separate warmup from measured requests and record `unique_outputs`.

## Failed attempts and fixes

1. The first launch failed during architecture inspection because the container's
   default UID had no passwd entry; PyTorch `getpass.getuser()` failed. Running
   as root with `HOME`, `XDG_CACHE_HOME`, and `TORCHINDUCTOR_CACHE_DIR` under
   `/tmp` fixed it.
2. A 0.40 GPU memory budget left `-3.30 GiB` for KV cache after loading the
   18.2 GiB model and runtime overhead. Increasing the budget to 0.60 and
   disabling multimodal inputs for this text-only run created a 9.46 GiB cache.

The server was stopped after the experiment. The host GPU returned to the
previous 13.8 GiB workload baseline.

## Warmup-aware rerun

After adding `--warmup-requests`, the same container and prompt were rerun
with two warmup calls excluded from the measured wall time. The vLLM process
was stopped after the run and the host returned to the same 13.8 GiB baseline.

| Run | Warmup | Measured | Concurrency | Throughput | Mean latency | P95 latency | TTFT P95 | TPOT mean | Unique outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| warmup c1 | 2 | 4 | 1 | 0.937 RPS | 1067.1 ms | 1072.7 ms | 51.4 ms | 32.78 ms | 1 |
| warmup c2 | 2 | 4 | 2 | 0.957 RPS | 1830.3 ms | 2102.0 ms | 1098.0 ms | 32.42 ms | 1 |

The artifacts are `vllm-c1-warmup.json` and `vllm-c2-warmup.json`. The warmup
field records its own success/error counts, while `summary` contains only
measured requests. The c2 result confirms that with `max_num_seqs=1`, adding a
second client raises queueing time rather than improving per-request latency.

## Reproducibility limits

The test container includes vLLM 0.11.0 and TensorRT Python bindings but no
SGLang package or `trtexec` executable. A same-model SGLang A/B run therefore
remains pending until a SGLang image is available; no SGLang numbers are
claimed here.
