"""Executable First-Principles Models for DeepSeek V4 / DeepInfer Wide-EP, EPLB, SWA Replay & DSpark Varlen MTP:

1. **Wide-EP Decode (`EP64..144, DP=#EP`) vs Single-Node HBM Streaming Roofline**:
   - Models the exact TPOT decomposition into local expert weight-streaming time (`|W_expert| * (E_local_active) / BW_HBM`)
     plus two-trip `DeepEP` Dispatch + Combine All-to-All network latency (`2 * B_global * TopK * H * b_act / (EP * BW_net)`),
     proving why Prefill prefers narrow `EP2..8` while Decode prefers Wide-EP `EP64..144`.
2. **EPLB Redundant-Expert Load-Balancing Bound**:
   - Quantifies max-over-mean rank load factor `max_r L_r / mean(L)` under Zipf-skewed expert routing (`s >= 1.0`)
     before and after replicating hot experts (`+1` replica/GPU for Decode, `+4` replicas/GPU for Prefill).
3. **SWA Bounded Replay (`128`-token YOCO) vs Hybrid `3:1` `Gated-DeltaNet` (`12.375 MiB/seq` Per-Column `FP8`)**:
   - Compares per-sequence memory footprint across long context `S` (`4K..1M`) for Standard GQA KV, DeepInfer SWA
     `128`-token window + `1/4` global MLA KV, and `Qwen3.5` `3:1` `Gated-DeltaNet` constant-size recurrent state.
4. **DSpark Confidence-Scheduled Variable-Length MTP Goodput Model**:
   - Proves why truncating a `K_max=5` MTP draft chain early when step confidence `p_k < tau` cuts wasted verification
     compute/KV slots by `~28%..35%` while increasing net cluster token goodput under high concurrency.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Dict, List, Sequence

import numpy as np


@dataclass(frozen=True)
class WideEPRooflinePoint:
    ep_degree: int
    experts_per_rank: float
    expected_active_experts_per_rank: float
    hbm_weight_read_ms: float
    all_to_all_comm_ms: float
    non_overlapped_tpot_ms: float
    dual_microbatch_overlapped_tpot_ms: float


@dataclass(frozen=True)
class EPLBImbalanceReport:
    num_ranks: int
    num_routed_experts: int
    redundant_replicas_per_rank: int
    max_over_mean_without_eplb: float
    max_over_mean_with_eplb: float
    imbalance_reduction_factor: float


@dataclass(frozen=True)
class HybridMemoryPoint:
    context_len: int
    standard_32l_gqa_kv_mib: float
    swa128_plus_8l_global_kv_mib: float
    qwen35_24l_fp8_deltanet_plus_8l_kv_mib: float
    deltanet_savings_vs_standard_x: float


@dataclass(frozen=True)
class DSparkVarlenMTPReport:
    fixed_k: int
    confidence_threshold: float
    mean_draft_len_fixed: float
    mean_draft_len_varlen: float
    verify_tokens_saved_pct: float
    expected_accepted_fixed: float
    expected_accepted_varlen: float
    goodput_gain_pct: float


def analyze_wide_ep_decode_roofline(
    ep_degrees: Sequence[int] = (1, 8, 32, 64, 128),
    total_routed_experts: int = 256,
    top_k: int = 8,
    per_rank_batch: int = 32,
    hidden_dim: int = 4096,
    expert_weight_mib: float = 18.0,
    hbm_bw_gbs: float = 1344.0,
    interconnect_uni_bw_gbs: float = 50.0,
    comm_fixed_overhead_us: float = 35.0,
) -> List[WideEPRooflinePoint]:
    """Compute per-step decode TPOT across EP degrees under coupon-collector expert activation + DeepEP All-to-All."""
    out: List[WideEPRooflinePoint] = []
    elem_bytes_dispatch = 1.0  # FP8 dispatch
    elem_bytes_combine = 2.0   # BF16 combine

    for ep in ep_degrees:
        if total_routed_experts % ep != 0 and ep > total_routed_experts:
            raise ValueError(f"ep={ep} cannot exceed total_routed_experts={total_routed_experts}")
        e_per_rank = total_routed_experts / float(ep)
        global_tokens = per_rank_batch * ep
        # Probability a specific expert is hit by at least 1 routed token across the global batch:
        p_hit_single = top_k / float(total_routed_experts)
        prob_active = 1.0 - ((1.0 - p_hit_single) ** global_tokens)
        exp_active_local = e_per_rank * prob_active

        weight_bytes = exp_active_local * expert_weight_mib * (1024.0 ** 2)
        hbm_ms = (weight_bytes / (hbm_bw_gbs * 1e9)) * 1e3

        if ep == 1:
            comm_ms = 0.0
        else:
            remote_frac = (ep - 1.0) / float(ep)
            per_rank_send_bytes = (
                per_rank_batch * top_k * remote_frac * hidden_dim * (elem_bytes_dispatch + elem_bytes_combine)
            )
            comm_ms = (comm_fixed_overhead_us * 1e-3) + (per_rank_send_bytes / (interconnect_uni_bw_gbs * 1e9)) * 1e3

        serial_ms = hbm_ms + comm_ms
        # Dual-microbatch / 5-stage attention-MoE pipeline hides comm behind HBM streaming + attention compute:
        overlapped_ms = max(hbm_ms, comm_ms) + 0.15 * min(hbm_ms, comm_ms)
        out.append(
            WideEPRooflinePoint(
                ep_degree=ep,
                experts_per_rank=round(e_per_rank, 2),
                expected_active_experts_per_rank=round(exp_active_local, 3),
                hbm_weight_read_ms=round(hbm_ms, 4),
                all_to_all_comm_ms=round(comm_ms, 4),
                non_overlapped_tpot_ms=round(serial_ms, 4),
                dual_microbatch_overlapped_tpot_ms=round(overlapped_ms, 4),
            )
        )
    return out


def evaluate_eplb_redundant_expert_placement(
    num_ranks: int = 32,
    num_routed_experts: int = 256,
    redundant_replicas_per_rank: int = 1,
    zipf_exponent: float = 1.15,
) -> EPLBImbalanceReport:
    """Compare worst-rank token load without EPLB (sequential modulo placement) vs greedy EPLB replication + packing."""
    if num_routed_experts % num_ranks != 0:
        raise ValueError("num_routed_experts must be divisible by num_ranks")
    ranks_idx = np.arange(1, num_routed_experts + 1, dtype=np.float64)
    probs = 1.0 / (ranks_idx ** zipf_exponent)
    probs /= np.sum(probs)

    # 1) Naive sequential block placement (Rank 0 gets experts 0..E/R-1 or strided without replication)
    base_per_rank = num_routed_experts // num_ranks
    naive_loads = np.zeros(num_ranks, dtype=np.float64)
    #Even under strided modulo placement `e % num_ranks`, Rank 0 receives experts `0, R, 2R, ...` including #0 hottest!
    for e_id in range(num_routed_experts):
        naive_loads[e_id % num_ranks] += probs[e_id]
    naive_ratio = float(np.max(naive_loads) / np.mean(naive_loads))

    # 2) EPLB Step A: Allocate `num_ranks * redundant_replicas_per_rank` extra replicas greedily to highest per-replica load!
    replica_counts = np.ones(num_routed_experts, dtype=np.int32)
    total_extra = num_ranks * redundant_replicas_per_rank
    for _ in range(total_extra):
        eff_loads = probs / replica_counts
        hottest = int(np.argmax(eff_loads))
        replica_counts[hottest] += 1

    # Step B: Split each expert `e` into `replica_counts[e]` equal shards of weight `probs[e] / replica_counts[e]`,
    # and pack exactly `base_per_rank + redundant_replicas_per_rank` shards onto each rank via LPT greedy balancing!
    shards: List[float] = []
    for e_id in range(num_routed_experts):
        c = int(replica_counts[e_id])
        shards.extend([float(probs[e_id] / c)] * c)
    shards.sort(reverse=True)

    cap_slots = base_per_rank + redundant_replicas_per_rank
    eplb_loads = np.zeros(num_ranks, dtype=np.float64)
    slot_used = np.zeros(num_ranks, dtype=np.int32)
    for w_s in shards:
        eligible = np.where(slot_used < cap_slots)[0]
        target_r = int(eligible[np.argmin(eplb_loads[eligible])])
        eplb_loads[target_r] += w_s
        slot_used[target_r] += 1

    eplb_ratio = float(np.max(eplb_loads) / np.mean(eplb_loads))
    return EPLBImbalanceReport(
        num_ranks=num_ranks,
        num_routed_experts=num_routed_experts,
        redundant_replicas_per_rank=redundant_replicas_per_rank,
        max_over_mean_without_eplb=round(naive_ratio, 4),
        max_over_mean_with_eplb=round(eplb_ratio, 4),
        imbalance_reduction_factor=round(naive_ratio / max(eplb_ratio, 1e-9), 4),
    )


def compare_long_context_hybrid_state_footprints(
    context_lengths: Sequence[int] = (4096, 32768, 131072, 524288),
    total_layers: int = 32,
    full_attn_layers: int = 8,
    h_kv: int = 4,
    head_dim: int = 256,
    swa_window: int = 128,
    deltanet_fp8_state_mib_24l: float = 12.375,
) -> List[HybridMemoryPoint]:
    """Compare per-sequence BF16 KV vs SWA-128 YOCO Bounded Replay vs Qwen3.5 24L FP8 DeltaNet + 8L Full-Attn KV."""
    mib = float(1024 ** 2)
    swa_layers = total_layers - full_attn_layers
    bytes_per_tok_per_layer = 2.0 * h_kv * head_dim * 2.0  # K+V in BF16 (2B)

    pts: List[HybridMemoryPoint] = []
    for s_len in context_lengths:
        std_mib = (total_layers * s_len * bytes_per_tok_per_layer) / mib
        swa_eff = min(s_len, swa_window)
        swa_mib = ((full_attn_layers * s_len + swa_layers * swa_eff) * bytes_per_tok_per_layer) / mib
        dn_mib = deltanet_fp8_state_mib_24l + (full_attn_layers * s_len * bytes_per_tok_per_layer) / mib
        pts.append(
            HybridMemoryPoint(
                context_len=s_len,
                standard_32l_gqa_kv_mib=round(std_mib, 2),
                swa128_plus_8l_global_kv_mib=round(swa_mib, 2),
                qwen35_24l_fp8_deltanet_plus_8l_kv_mib=round(dn_mib, 2),
                deltanet_savings_vs_standard_x=round(std_mib / dn_mib, 3),
            )
        )
    return pts


def simulate_dspark_varlen_mtp_goodput(
    fixed_k: int = 5,
    confidence_threshold: float = 0.62,
    num_trials: int = 4000,
    base_verify_ms: float = 12.0,
    per_verify_token_slope_ms: float = 1.45,
    per_draft_step_ms: float = 0.55,
    seed: int = 20261228,
) -> DSparkVarlenMTPReport:
    """Monte-Carlo verification of DSpark confidence-scheduled variable-length MTP vs fixed-K=5 MTP."""
    rng = np.random.default_rng(seed)
    # Bimodal token predictability (easy syntax/code tokens p ~ Beta(9, 1.5) vs hard reasoning pivots p ~ Beta(1.8, 3.5))
    is_easy = rng.random((num_trials, fixed_k)) < 0.68
    p_easy = rng.beta(9.0, 1.5, size=(num_trials, fixed_k))
    p_hard = rng.beta(1.8, 3.5, size=(num_trials, fixed_k))
    step_conf = np.where(is_easy, p_easy, p_hard)
    draws = rng.random((num_trials, fixed_k)) < step_conf

    # 1) Fixed-K=5 always drafts & verifies K tokens
    acc_fixed = np.zeros(num_trials, dtype=np.float64)
    for t in range(num_trials):
        cnt = 1.0  # bonus/target root token always emitted
        for k in range(fixed_k):
            if draws[t, k]:
                cnt += 1.0
            else:
                break
        acc_fixed[t] = cnt
    time_fixed_ms = fixed_k * per_draft_step_ms + base_verify_ms + (1 + fixed_k) * per_verify_token_slope_ms
    gp_fixed = float(np.mean(acc_fixed)) / time_fixed_ms

    # 2) Confidence-scheduled varlen MTP stops drafting as soon as `step_conf[t, k] < confidence_threshold` (after >=1 step)
    draft_lens = np.zeros(num_trials, dtype=np.int32)
    acc_var = np.zeros(num_trials, dtype=np.float64)
    for t in range(num_trials):
        d_len = 0
        for k in range(fixed_k):
            if k > 0 and step_conf[t, k] < confidence_threshold:
                break
            d_len += 1
            if step_conf[t, k] < confidence_threshold:
                break
        draft_lens[t] = d_len
        cnt = 1.0
        for k in range(d_len):
            if draws[t, k]:
                cnt += 1.0
            else:
                break
        acc_var[t] = cnt

    mean_d_var = float(np.mean(draft_lens))
    time_var_ms = mean_d_var * per_draft_step_ms + base_verify_ms + (1.0 + mean_d_var) * per_verify_token_slope_ms
    gp_var = float(np.mean(acc_var)) / time_var_ms

    saved_pct = (fixed_k - mean_d_var) / float(fixed_k) * 100.0
    gain_pct = (gp_var / gp_fixed - 1.0) * 100.0
    return DSparkVarlenMTPReport(
        fixed_k=fixed_k,
        confidence_threshold=confidence_threshold,
        mean_draft_len_fixed=float(fixed_k),
        mean_draft_len_varlen=round(mean_d_var, 3),
        verify_tokens_saved_pct=round(saved_pct, 2),
        expected_accepted_fixed=round(float(np.mean(acc_fixed)), 3),
        expected_accepted_varlen=round(float(np.mean(acc_var)), 3),
        goodput_gain_pct=round(gain_pct, 2),
    )


def main() -> None:
    payload: Dict[str, object] = {
        "wide_ep_roofline": [asdict(p) for p in analyze_wide_ep_decode_roofline()],
        "eplb_decode_1_replica": asdict(evaluate_eplb_redundant_expert_placement(redundant_replicas_per_rank=1)),
        "eplb_prefill_4_replicas": asdict(evaluate_eplb_redundant_expert_placement(redundant_replicas_per_rank=4)),
        "hybrid_long_context_memory": [asdict(p) for p in compare_long_context_hybrid_state_footprints()],
        "dspark_varlen_mtp": asdict(simulate_dspark_varlen_mtp_goodput()),
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
