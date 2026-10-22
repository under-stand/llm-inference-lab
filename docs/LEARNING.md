# Learning path (Inference Lab)

Stepwise path aligned with this repo’s closed-loop style:
**phenomenon → knob → metric → boundary → next experiment**.

Prefer writing into `results/.../EXPERIMENT.md` the same day over chat notes.

---

## Stage 0 — Own what you already measured (this week)

- [ ] Re-read Mechanism interpretation in `results/real-vllm/EXPERIMENT.md`
- [ ] Draw a 5-box mental model: client → queue → scheduler (`max_num_seqs`) → decode → KV
- [ ] Oral drill (90s): why warm c2 TTFT jumped while TPOT stayed flat
- [x] Run `scripts/run_full_max_num_seqs_sweep.sh` (2026-10-21); results in `results/real-vllm/matrix/SUMMARY.md`

Exit criteria: you can explain c1/c2 without opening the JSON.

---

## Stage 1 — vLLM scheduler literacy (1–2 weeks)

Read with a **testable prediction** per concept (write it in EXPERIMENT before changing knobs):

- PagedAttention / KV blocks
- Continuous batching and admission
- `max_num_seqs` vs `max_num_batched_tokens` vs `gpu_memory_utilization`
- Warmup vs measured (already enforced in the harness)

Suggested external anchors (verify against your vLLM 0.11.0 docs):

- Official vLLM serving / scheduler documentation for your installed version
- Inference-engineering style walkthroughs of how vLLM schedules work

Exit criteria: for each of the three knobs above, you have one predicted
TTFT/TPOT/throughput movement and either a confirming run or a documented skip.

---

## Stage 2 — MoE serving concepts (study now, measure when multi-GPU)

- Expert Parallel vs Tensor Parallel vs Data Parallel (`EP ≈ TP × DP` as a map, not a slogan)
- Why routing skew appears under real traffic
- What EPLB rebalances (logical→physical expert map) and what it costs (redundant experts / VRAM)
- DeepInfer / Wide-EP posts: treat as **hypothesis sources**, not numbers to copy

Lab actions while still on one GPU:

- Keep `docs/MECHANISMS.md` §3–4 updated
- Keep `start_vllm.sh` EP/EPLB flags commented
- Put `parallelism` stubs in new JSON meta

Exit criteria: you can say what experiment would *disprove* “EPLB helped” on your future cluster.

---

## Stage 3 — Multi-GPU A/B (when ≥2–8 GPUs exist)

- Same MoE weights, prompt set, seed, warmup policy
- EP on; EPLB off vs on
- Report: TTFT, TPOT, tokens/s/GPU, balancedness, VRAM
- Explicitly refuse cross-blog percentage comparisons with different units/hardware

---

## Stage 4 — Production-shaped topics (later)

Prefill/decode disaggregation, DeepEP high-throughput vs low-latency paths,
cross-node EP. Keep only protocol placeholders in this lab until you have the
cluster. Do not dilute the schedule / EP story with agent-orchestration notes
(those belong in Phone Control / other repos).

---

## Writing habit

For every new mechanism section:

1. Problem
2. Knob
3. Observable
4. Boundary

If you cannot fill (4), you do not understand the claim yet.
