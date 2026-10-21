from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Iterable, List, Optional

from .client import OpenAICompatClient, RequestResult


def percentile(values: Iterable[float], p: float) -> Optional[float]:
    ordered = sorted(values)
    if not ordered:
        return None
    if len(ordered) == 1:
        return ordered[0]
    index = (len(ordered) - 1) * p / 100.0
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _summary(results: List[RequestResult], wall_ms: float) -> Dict[str, Any]:
    successes = [item for item in results if item.ok]
    latencies = [item.latency_ms for item in successes]
    ttfts = [item.ttft_ms for item in successes if item.ttft_ms is not None]
    tpots = [item.tpot_ms for item in successes if item.tpot_ms is not None]
    tokens = sum(item.completion_tokens for item in successes)
    unique_outputs = len(set(item.text for item in successes))
    return {
        "requests": len(results),
        "successes": len(successes),
        "errors": len(results) - len(successes),
        "wall_time_ms": round(wall_ms, 3),
        "throughput_rps": round(len(successes) / (wall_ms / 1000.0), 3) if wall_ms else 0.0,
        "generated_tokens": tokens,
        "unique_outputs": unique_outputs,
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 3) if latencies else None,
            "p50": None if not latencies else round(percentile(latencies, 50.0), 3),
            "p95": None if not latencies else round(percentile(latencies, 95.0), 3),
        },
        "ttft_ms": {
            "p50": None if not ttfts else round(percentile(ttfts, 50.0), 3),
            "p95": None if not ttfts else round(percentile(ttfts, 95.0), 3),
        },
        "tpot_ms": {
            "mean": None if not tpots else round(statistics.mean(tpots), 3),
            "p95": None if not tpots else round(percentile(tpots, 95.0), 3),
        },
        "error_messages": [item.error for item in results if not item.ok and item.error],
    }


def _run_requests(
    client: OpenAICompatClient,
    model: str,
    prompt: str,
    requests: int,
    concurrency: int,
    max_tokens: int,
    stream: bool,
    seed: Optional[int],
) -> tuple[List[RequestResult], float]:
    started = time.perf_counter()
    results: List[RequestResult] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [
            pool.submit(client.complete, model, prompt, max_tokens, 0.0, stream, seed)
            for _ in range(max(0, requests))
        ]
        for future in as_completed(futures):
            results.append(future.result())
    return results, (time.perf_counter() - started) * 1000.0


def run_benchmark(
    client: OpenAICompatClient,
    model: str,
    prompt: str,
    requests: int,
    concurrency: int,
    max_tokens: int,
    stream: bool,
    seed: Optional[int],
    warmup_requests: int = 0,
) -> Dict[str, Any]:
    if warmup_requests < 0:
        raise ValueError("warmup_requests must be non-negative")
    warmup_results, warmup_wall_ms = _run_requests(
        client, model, prompt, warmup_requests, concurrency, max_tokens, stream, seed
    )
    results, wall_ms = _run_requests(
        client, model, prompt, requests, concurrency, max_tokens, stream, seed
    )
    return {
        "warmup": _summary(warmup_results, warmup_wall_ms),
        "summary": _summary(results, wall_ms),
        "results": [item.as_dict() for item in results],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark an OpenAI-compatible chat endpoint")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="Explain paged KV cache in three concise sentences.")
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--warmup-requests", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", default="results/benchmark.json")
    args = parser.parse_args(argv)
    if args.requests < 0 or args.warmup_requests < 0 or args.concurrency < 1 or args.max_tokens < 1:
        parser.error("requests and warmup-requests must be non-negative; concurrency and max-tokens must be positive")
    result = run_benchmark(
        OpenAICompatClient(args.base_url, args.timeout),
        args.model,
        args.prompt,
        args.requests,
        args.concurrency,
        args.max_tokens,
        not args.no_stream,
        args.seed,
        args.warmup_requests,
    )
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=True, indent=2)
    print(json.dumps(result["summary"], ensure_ascii=True, indent=2))
    return 0 if result["summary"]["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
