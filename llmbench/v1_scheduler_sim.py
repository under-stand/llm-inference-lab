"""Reference model of vLLM 0.11.0 V1 unified scheduler and paged KV block table.

Mirrors the exact control-flow invariants of:
  - vllm/v1/core/sched/scheduler.py (unified token_budget, max_num_running_reqs,
    ISL-only allocate_slots admission, LIFO running.pop() preemption with
    num_computed_tokens = 0, and `if not preempted_reqs:` waiting gate)
  - vllm/v1/worker/block_table.py (compute_slot_mapping standard & DCP interleaved)
  - Worker memory accounting (workspace buffer <-> KV block conservation)

Uses only the Python standard library so mechanisms and regressions can be tested
deterministically without a GPU.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
from typing import Deque, Dict, List, Optional, Sequence


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


@dataclass
class SimRequest:
    request_id: str
    prompt_tokens: int
    max_output_tokens: int
    arrival_step: int = 0
    num_computed_tokens: int = 0
    generated_tokens: int = 0
    status: str = "WAITING"
    first_token_step: Optional[int] = None
    finish_step: Optional[int] = None
    decode_token_steps: Optional[List[int]] = None
    preemption_count: int = 0
    recomputed_tokens: int = 0

    def __post_init__(self) -> None:
        if self.prompt_tokens <= 0:
            raise ValueError("prompt_tokens must be positive")
        if self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
        if self.decode_token_steps is None:
            self.decode_token_steps = []

    @property
    def num_tokens(self) -> int:
        """Matches vllm.v1.request.Request.num_tokens (prompt + generated so far)."""
        return self.prompt_tokens + self.generated_tokens

    @property
    def peak_tokens(self) -> int:
        return self.prompt_tokens + self.max_output_tokens

    @property
    def ttft_steps(self) -> Optional[int]:
        if self.first_token_step is None:
            return None
        return self.first_token_step - self.arrival_step

    @property
    def mean_tpot_steps(self) -> Optional[float]:
        if not self.decode_token_steps or len(self.decode_token_steps) < 2:
            return None
        spans = [
            self.decode_token_steps[i] - self.decode_token_steps[i - 1]
            for i in range(1, len(self.decode_token_steps))
        ]
        return sum(spans) / float(len(spans))


class PagedKVCachePool:
    """Block-level KV allocator mirroring KVCacheManager.allocate_slots / free."""

    def __init__(self, num_gpu_blocks: int, block_size: int = 16) -> None:
        if num_gpu_blocks <= 0 or block_size <= 0:
            raise ValueError("num_gpu_blocks and block_size must be positive")
        self.num_gpu_blocks = num_gpu_blocks
        self.block_size = block_size
        self.free_blocks: Deque[int] = deque(range(num_gpu_blocks))
        self.req_to_blocks: Dict[str, List[int]] = {}

    @property
    def capacity_tokens(self) -> int:
        return self.num_gpu_blocks * self.block_size

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def can_reserve_peak(
        self, candidate: SimRequest, active_requests: Sequence[SimRequest]
    ) -> bool:
        """Remaining-block ledger check (prompt + max_output_tokens) for #64460."""
        reserved = sum(cdiv(r.peak_tokens, self.block_size) for r in active_requests)
        reserved += cdiv(candidate.peak_tokens, self.block_size)
        return reserved <= self.num_gpu_blocks

    def allocate_slots(
        self, request: SimRequest, num_new_tokens: int
    ) -> Optional[List[int]]:
        if num_new_tokens < 0:
            raise ValueError("num_new_tokens must be non-negative")
        target_tokens = request.num_computed_tokens + num_new_tokens
        target_blocks = cdiv(target_tokens, self.block_size)
        existing = self.req_to_blocks.get(request.request_id, [])
        needed_new = max(0, target_blocks - len(existing))
        if needed_new > len(self.free_blocks):
            return None
        new_blocks = [self.free_blocks.popleft() for _ in range(needed_new)]
        if request.request_id not in self.req_to_blocks:
            self.req_to_blocks[request.request_id] = []
        self.req_to_blocks[request.request_id].extend(new_blocks)
        return new_blocks

    def free(self, request: SimRequest) -> None:
        blocks = self.req_to_blocks.pop(request.request_id, [])
        for b in blocks:
            self.free_blocks.append(b)


def compute_slot_mapping(
    block_table: Sequence[Sequence[int]],
    req_indices: Sequence[int],
    positions: Sequence[int],
    block_size: int,
    dcp_world_size: int = 1,
    dcp_rank: int = 0,
) -> List[int]:
    """Exact translation of vllm/v1/worker/block_table.py:compute_slot_mapping."""
    if len(req_indices) != len(positions):
        raise ValueError("req_indices and positions must have equal length")
    if block_size <= 0 or dcp_world_size <= 0:
        raise ValueError("block_size and dcp_world_size must be positive")
    if not (0 <= dcp_rank < dcp_world_size):
        raise ValueError("dcp_rank out of range")

    slots: List[int] = []
    if dcp_world_size > 1:
        virtual_block_size = block_size * dcp_world_size
        for req_idx, pos in zip(req_indices, positions):
            block_number = block_table[req_idx][pos // virtual_block_size]
            virtual_offset = pos % virtual_block_size
            if virtual_offset % dcp_world_size == dcp_rank:
                block_offset = virtual_offset // dcp_world_size
                slots.append(block_number * block_size + block_offset)
            else:
                slots.append(-1)
    else:
        for req_idx, pos in zip(req_indices, positions):
            block_number = block_table[req_idx][pos // block_size]
            block_offset = pos % block_size
            slots.append(block_number * block_size + block_offset)
    return slots


def kv_block_bytes(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int = 16,
    dtype_bytes: int = 2,
) -> int:
    """Bytes per paged KV block across all layers: 2 (K,V) * L * H_kv * d * B * bytes."""
    return 2 * num_layers * num_kv_heads * head_dim * block_size * dtype_bytes


def estimate_workspace_kv_block_delta(
    old_workspace_mib: float,
    new_workspace_mib: float,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int = 16,
    dtype_bytes: int = 2,
) -> Dict[str, float]:
    """Conservation law for vLLM #63399 / PR #65089 workspace-vs-KV tradeoff."""
    saved_bytes = (old_workspace_mib - new_workspace_mib) * 1024.0 * 1024.0
    per_block = kv_block_bytes(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        block_size=block_size,
        dtype_bytes=dtype_bytes,
    )
    delta_blocks = saved_bytes / float(per_block)
    return {
        "saved_mib": old_workspace_mib - new_workspace_mib,
        "block_bytes": per_block,
        "block_kib": per_block / 1024.0,
        "expected_delta_blocks": delta_blocks,
        "expected_delta_tokens": math.floor(delta_blocks) * block_size,
    }


@dataclass
class SimulationSummary:
    total_steps: int
    completed_requests: int
    total_preemptions: int
    useful_tokens_computed: int
    total_tokens_scheduled: int
    recomputed_tokens: int
    goodput_efficiency: float
    ttft_steps_p50: float
    ttft_steps_p95: float
    tpot_steps_mean: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "total_steps": self.total_steps,
            "completed_requests": self.completed_requests,
            "total_preemptions": self.total_preemptions,
            "useful_tokens_computed": self.useful_tokens_computed,
            "total_tokens_scheduled": self.total_tokens_scheduled,
            "recomputed_tokens": self.recomputed_tokens,
            "goodput_efficiency": round(self.goodput_efficiency, 4),
            "ttft_steps_p50": round(self.ttft_steps_p50, 2),
            "ttft_steps_p95": round(self.ttft_steps_p95, 2),
            "tpot_steps_mean": round(self.tpot_steps_mean, 4),
        }


def _pct(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo))


class V1UnifiedScheduler:
    """Faithful discrete-step simulation of vllm/v1/core/sched/scheduler.py."""

    def __init__(
        self,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        num_gpu_blocks: int,
        block_size: int = 16,
        chunked_prefill_enabled: bool = True,
        peak_fit_admission: bool = False,
    ) -> None:
        if max_num_seqs <= 0 or max_num_batched_tokens <= 0:
            raise ValueError("max_num_seqs and max_num_batched_tokens must be positive")
        self.max_num_running_reqs = max_num_seqs
        self.max_num_scheduled_tokens = max_num_batched_tokens
        self.chunked_prefill_enabled = chunked_prefill_enabled
        self.peak_fit_admission = peak_fit_admission
        self.kv_cache_manager = PagedKVCachePool(
            num_gpu_blocks=num_gpu_blocks, block_size=block_size
        )
        self.waiting: Deque[SimRequest] = deque()
        self.running: List[SimRequest] = []
        self.finished: List[SimRequest] = []
        self.step_index = 0
        self.total_preemptions = 0
        self.total_tokens_scheduled = 0

    def add_request(self, request: SimRequest) -> None:
        self.waiting.append(request)

    def has_requests(self) -> bool:
        return bool(self.waiting or self.running)

    def _tokens_needed_this_step(self, request: SimRequest) -> int:
        # In V1, before prefill finishes: catch up to prompt_tokens.
        # Once prefill has emitted >=1 output token, num_tokens == prompt + generated,
        # and each decode step advances 1 token position (the newly sampled token)
        # to produce the next token.
        if request.num_computed_tokens < request.prompt_tokens:
            return request.prompt_tokens - request.num_computed_tokens
        return 1

    def step(self) -> Dict[str, int]:
        """Run one EngineCore.step(): schedule() -> execute_model -> update_from_output."""
        self.step_index += 1
        token_budget = self.max_num_scheduled_tokens
        scheduled: Dict[str, int] = {}
        scheduled_reqs: List[SimRequest] = []
        preempted_reqs: List[SimRequest] = []

        # Phase 1: schedule RUNNING requests (scheduler.py:209-301)
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]
            needed = self._tokens_needed_this_step(request)
            num_new_tokens = min(needed, token_budget)
            if num_new_tokens == 0:
                req_index += 1
                continue

            can_schedule = True
            while True:
                new_blocks = self.kv_cache_manager.allocate_slots(
                    request, num_new_tokens
                )
                if new_blocks is None:
                    # FCFS LIFO preemption (scheduler.py:271-286)
                    preempted_req = self.running.pop()
                    if preempted_req in scheduled_reqs:
                        scheduled_reqs.remove(preempted_req)
                        freed_budget = scheduled.pop(preempted_req.request_id, 0)
                        token_budget += freed_budget
                    self.kv_cache_manager.free(preempted_req)
                    preempted_req.recomputed_tokens += preempted_req.num_computed_tokens
                    preempted_req.status = "PREEMPTED"
                    preempted_req.num_computed_tokens = 0
                    preempted_req.preemption_count += 1
                    self.total_preemptions += 1
                    self.waiting.appendleft(preempted_req)
                    preempted_reqs.append(preempted_req)
                    if preempted_req is request:
                        can_schedule = False
                        break
                else:
                    break

            if not can_schedule:
                break

            scheduled_reqs.append(request)
            scheduled[request.request_id] = num_new_tokens
            token_budget -= num_new_tokens
            req_index += 1

        # Phase 2: schedule WAITING requests only if no preemption occurred
        # (scheduler.py:335-520)
        if not preempted_reqs:
            while self.waiting and token_budget > 0:
                if len(self.running) == self.max_num_running_reqs:
                    break
                request = self.waiting[0]
                if request.arrival_step > self.step_index - 1:
                    break

                if self.peak_fit_admission and not self.kv_cache_manager.can_reserve_peak(
                    request, self.running
                ):
                    break

                needed = self._tokens_needed_this_step(request)
                if not self.chunked_prefill_enabled and needed > token_budget:
                    break
                num_new_tokens = min(needed, token_budget)
                if num_new_tokens <= 0:
                    break

                new_blocks = self.kv_cache_manager.allocate_slots(
                    request, num_new_tokens
                )
                if new_blocks is None:
                    break

                self.waiting.popleft()
                request.status = "RUNNING"
                self.running.append(request)
                scheduled_reqs.append(request)
                scheduled[request.request_id] = num_new_tokens
                token_budget -= num_new_tokens

        # Execute & update_from_output (core.py:284-289)
        still_running: List[SimRequest] = []
        scheduled_ids = set(scheduled.keys())
        for request in self.running:
            if request.request_id in scheduled_ids:
                delta = scheduled[request.request_id]
                self.total_tokens_scheduled += delta
                was_prefill = request.num_computed_tokens < request.prompt_tokens
                request.num_computed_tokens += delta

                if was_prefill:
                    # Prefill finishes once prompt + any prior generated tokens are rebuilt
                    target_rebuild = request.prompt_tokens + max(
                        0, request.generated_tokens - 1
                    )
                    if request.generated_tokens == 0 and (
                        request.num_computed_tokens >= request.prompt_tokens
                    ):
                        request.generated_tokens = 1
                        request.first_token_step = self.step_index
                        request.decode_token_steps.append(self.step_index)
                    elif request.generated_tokens > 0 and (
                        request.num_computed_tokens > target_rebuild
                    ):
                        # Recompute after preemption caught up and emitted next token
                        request.generated_tokens += 1
                        request.decode_token_steps.append(self.step_index)
                else:
                    request.generated_tokens += 1
                    request.decode_token_steps.append(self.step_index)

                if request.generated_tokens >= request.max_output_tokens:
                    request.status = "FINISHED"
                    request.finish_step = self.step_index
                    self.kv_cache_manager.free(request)
                    self.finished.append(request)
                    continue
            still_running.append(request)
        self.running = still_running
        return scheduled

    def run_until_complete(self, max_steps: int = 100000) -> SimulationSummary:
        while self.has_requests():
            if self.step_index >= max_steps:
                raise RuntimeError(
                    f"Simulation exceeded max_steps={max_steps} (possible livelock)"
                )
            progressed = self.step()
            if not progressed and self.running:
                raise RuntimeError(
                    "Scheduler stalled with active running requests (KV pool smaller than single request)"
                )

        useful = sum(
            r.prompt_tokens + max(0, r.max_output_tokens - 1) for r in self.finished
        )
        recomputed = sum(r.recomputed_tokens for r in self.finished)
        ttfts = [float(r.ttft_steps) for r in self.finished if r.ttft_steps is not None]
        tpots = [
            float(r.mean_tpot_steps)
            for r in self.finished
            if r.mean_tpot_steps is not None
        ]
        eff = (
            float(useful) / float(self.total_tokens_scheduled)
            if self.total_tokens_scheduled > 0
            else 1.0
        )
        return SimulationSummary(
            total_steps=self.step_index,
            completed_requests=len(self.finished),
            total_preemptions=self.total_preemptions,
            useful_tokens_computed=useful,
            total_tokens_scheduled=self.total_tokens_scheduled,
            recomputed_tokens=recomputed,
            goodput_efficiency=eff,
            ttft_steps_p50=_pct(ttfts, 50.0),
            ttft_steps_p95=_pct(ttfts, 95.0),
            tpot_steps_mean=(sum(tpots) / float(len(tpots)) if tpots else 0.0),
        )


def run_canonical_scenarios() -> Dict[str, object]:
    """Reproduce the three L20 empirical mechanisms in pure stdlib Python."""
    # 1. Schedule cap (Oct 2026 L20 matrix): ample KV, concurrency=4, MNS=1 vs MNS=4
    sched_cap = {}
    for mns in (1, 2, 4):
        sim = V1UnifiedScheduler(
            max_num_seqs=mns,
            max_num_batched_tokens=1024,
            num_gpu_blocks=2048,
            block_size=16,
        )
        for i in range(4):
            sim.add_request(
                SimRequest(f"req-{i}", prompt_tokens=64, max_output_tokens=32)
            )
        sched_cap[f"mns_{mns}"] = sim.run_until_complete().to_dict()

    # 2. KV-saturated ISL over-admission (Nov 9, 2026 L20 #64460 repro):
    # 212 blocks = 3392 tokens, prompt=404, max_tokens=256, 48 requests
    over_admit = {}
    for label, mns, peak_fit in (
        ("high_mns16_isl_only", 16, False),
        ("capped_mns5_manual_peak_fit", 5, False),
        ("high_mns16_peak_fit_ledger", 16, True),
    ):
        sim = V1UnifiedScheduler(
            max_num_seqs=mns,
            max_num_batched_tokens=2048,
            num_gpu_blocks=212,
            block_size=16,
            peak_fit_admission=peak_fit,
        )
        for i in range(48):
            sim.add_request(
                SimRequest(f"r-{i}", prompt_tokens=404, max_output_tokens=256)
            )
        over_admit[label] = sim.run_until_complete().to_dict()

    # 3. FlashInfer workspace -> KV block conservation (Nov 4, 2026 L20 #63399 repro):
    # Qwen2.5-1.5B BF16: 28 layers, 2 KV heads, head_dim=128, block_size=16
    workspace_delta = estimate_workspace_kv_block_delta(
        old_workspace_mib=256.0,
        new_workspace_mib=32.0,
        num_layers=28,
        num_kv_heads=2,
        head_dim=128,
        block_size=16,
        dtype_bytes=2,
    )

    return {
        "schedule_cap_c4": sched_cap,
        "kv_saturated_admission_64460": over_admit,
        "flashinfer_workspace_63399": workspace_delta,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run vLLM 0.11 V1 scheduler & KV block-table mechanism scenarios"
    )
    parser.add_argument("--output", help="Optional JSON path to write scenario summary")
    args = parser.parse_args()
    report = run_canonical_scenarios()
    payload = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(payload + "\n")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
