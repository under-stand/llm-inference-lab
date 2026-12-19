# vLLM 0.11.0 V1 Scheduler & Paged KV Source Audit

This document reconciles the exact control-flow invariants of **vLLM `0.11.0` V1** (`VLLM_USE_V1=1`) with three sets of empirical NVIDIA L20 experiments, and maps them to the zero-dependency reference simulator in `llmbench/v1_scheduler_sim.py`.

---

## 1. Line-Accurate Control Flow (`EngineCore.step` -> `Scheduler.schedule` -> `BlockTable`)

### 1.1 Engine Core Loop (`vllm/v1/engine/core.py:272-291`)
Each iteration executes a strict three-stage transaction:
1. `scheduler_output = self.scheduler.schedule()`
2. `model_output = self.execute_model_with_error_logging(self.model_executor.execute_model, scheduler_output)`
3. `engine_core_outputs = self.scheduler.update_from_output(scheduler_output, model_output)`

### 1.2 Unified Token-Budget Scheduler (`vllm/v1/core/sched/scheduler.py:179-520`)
Unlike V0, **V1 has no separate "prefill phase" or "decode phase"**:
- Every request tracks `num_computed_tokens` and `num_tokens_with_spec = len(prompt) + len(output) + len(spec)` (`lines 182-189`).
- Every step initializes `token_budget = self.max_num_scheduled_tokens` (`--max-num-batched-tokens`, `line 198`) and enforces `self.max_num_running_reqs = self.scheduler_config.max_num_seqs` (`line 73`).

Each `schedule()` call runs two strictly ordered loops:

1. **Phase 1 — `RUNNING` loop (`lines 209-301`)**:
   - Computes `num_new_tokens = min(needed, long_prefill_token_threshold, token_budget, max_model_len - 1 - num_computed_tokens)`.
   - Calls `kv_cache_manager.allocate_slots(request, num_new_tokens, ...)`.
   - **Preemption boundary (`lines 259-286`)**: When `new_blocks is None` (free KV blocks cannot cover decode growth):
     - Under default FCFS policy, `preempted_req = self.running.pop()` (**LIFO eviction** of the tail running request).
     - Frees all KV blocks (`kv_cache_manager.free`), sets `status = PREEMPTED` and **`preempted_req.num_computed_tokens = 0`** (`line 276`), and prepends it back to `self.waiting`.
     - If `preempted_req == request`, sets `can_schedule = False` and breaks.
2. **Phase 2 — `WAITING` loop (`lines 334-520`)**:
   - **Preemption gate (`line 335`)**: `if not preempted_reqs:` — zero new admissions occur on any step that experienced preemption.
   - **Concurrency hard cap (`line 337`)**: `if len(self.running) == self.max_num_running_reqs: break`.
   - **ISL-only admission check (`lines 423, 471-483`)**: For a new request, `request.num_tokens == len(prompt_token_ids)` (Input Sequence Length, ISL). `allocate_slots` only checks if free KV blocks cover the scheduled prompt tokens (`num_new_tokens`), **not** `ISL + max_tokens` (peak KV demand).

### 1.3 Virtual-to-Physical Address Translation (`vllm/v1/worker/block_table.py:76-114`)
`BlockTable` maintains CPU/GPU mirrored buffers (`block_table` of shape `[max_num_reqs, max_num_blocks_per_req]` in `int32`, and `slot_mapping` of shape `[max_num_batched_tokens]` in `int64`):
- **Standard (`dcp_world_size == 1`, `lines 107-113`)**:
  ```python
  block_table_indices = req_indices * max_num_blocks_per_req + positions // block_size
  block_numbers = block_table.ravel()[block_table_indices]
  block_offsets = positions % block_size
  slot_mapping = block_numbers * block_size + block_offsets
  ```
- **Decode Context Parallel (`dcp_world_size > 1`, `lines 84-105`)**:
  Uses interleaved token ownership (`pos % dcp_world_size == dcp_rank`) over `virtual_block_size = block_size * dcp_world_size`, writing `-1` for non-local slots.

---

## 2. Three L20 Empirical Loops Explained by the Exact Source Lines

| Empirical L20 Loop | Observed Metrics | Governing Source Invariant |
| --- | --- | --- |
| **1. Under-admission Queueing** (`Qwen3-VL-30B-A3B AWQ`, vLLM `0.11.0`, `results/real-vllm/matrix/SUMMARY.md`) | `MNS=1, c=2`: TTFT P95 jumps `51.6 ms -> 1116.2 ms` while TPOT stays `33.03 ms`; `MNS=4, c=4` restores `119.3 ms` TTFT and `3.37 RPS`. | `scheduler.py:337` (`len(running) == max_num_running_reqs`) blocks waiting requests despite >20 GiB of free KV blocks. |
| **2. Over-admission Preemption Churn** (L20 reproduction of vLLM `#64460`, `Qwen2.5-1.5B`, `212` blocks = `3,392` tokens, `ISL=404, OSL=256`, 48 reqs) | Sustainable peak-fit is `floor(3392 / 660) = 5.1`, while ISL-only fits `3392 / 404 = 8.4`. `MNS=16` causes **23 LIFO preemptions** (`num_computed_tokens = 0` recompute); `MNS=5` causes **0 preemptions**. | `scheduler.py:423,471` admits on current `ISL` alone; decode growth later hits `new_blocks is None` (`line 259`), triggering LIFO `running.pop()` (`line 271`). |
| **3. Startup Workspace vs KV Capacity** (L20 reproduction of vLLM `#63399` / PR `#65089`, `Qwen2.5-1.5B` BF16, `util=0.65`, `max_model_len=16512`) | Shrinking FlashInfer workspace `256 MiB -> 32 MiB` (`-224 MiB`) raises GPU KV blocks `59,970 -> 60,482` (**exact `+512` blocks / `+0.22 GiB`**). | `2 * 28 layers * 2 kv_heads * 128 dim * 16 block * 2 B = 448 KiB/block`; `224 MiB / 448 KiB = 512.000` blocks recovered during `determine_available_memory()`. |

### Optimal `max_num_seqs` Operating Envelope
Combining the two failure boundaries yields the practical sizing rule:
1. **Lower bound**: `max_num_seqs >= target_concurrency` (avoid artificial `scheduler.py:337` TTFT queueing).
2. **Upper bound (until peak-fit ledger admission lands)**: `max_num_seqs <= floor(KV_pool_tokens / E[ISL + OSL])` (avoid `scheduler.py:271` LIFO preemption & recompute waste that degrades Goodput).

Run the executable verification:
```bash
python3 -m llmbench.v1_scheduler_sim
python3 -m unittest discover -s tests -v
```
