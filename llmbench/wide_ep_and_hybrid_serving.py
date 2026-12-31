"""Executable First-Principles Models for Wide-EP, Heterogeneous EPLB, PD Wire, Hybrid Memory, DSpark & PivotRL:

Pure Python stdlib (zero third-party dependencies) so CI and local environments run out of the box.

1. **Wide-EP Decode (`EP64..144, DP=#EP`) vs Single-Node HBM Streaming Roofline**
2. **EPLB Redundant-Expert Load-Balancing Bound** (Homogeneous Zipf replication + LPT packing)
3. **Topology-Aware Asymmetric-Fabric EPLB (`C12` Live 3-Node Calibration)**
   - Proves why topology-blind homogeneous EPLB catastrophically backfires when one rank sits
     on a slower interconnect (`2.66x` slowdown on live `Blackwell PRO 5000 + Ada 5880 + Ada L20`),
     whereas makespan-aware LPT scheduling eliminates the straggler bubble.
4. **Heterogeneous PD Disaggregation KV Wire Break-Even (`C9/C12`)**
   - Compares `BF16` vs `FP8` vs `2KB-INT4` cross-node KV wire latency and net TTFT delta.
5. **SWA Bounded Replay (`128`-token YOCO) vs Hybrid `3:1` `Gated-DeltaNet` (`12.375 MiB/seq` FP8)**
6. **DSpark Confidence-Scheduled Variable-Length MTP Goodput Model**
7. **PivotRL Variance-Ranked Rollout Surgery, APC Prefix-Cache Savings & Critic/GRPO Crossover `N*` (`C13`)**
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple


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
class AsymmetricEPLBComparisonReport:
    num_ranks: int
    unreplicated_makespan_us: float
    blind_homogeneous_eplb_makespan_us: float
    topology_aware_eplb_makespan_us: float
    blind_eplb_slowdown_vs_unreplicated_x: float
    topo_aware_speedup_vs_blind_x: float
    blind_rank_tokens: List[float]
    topo_aware_rank_tokens: List[float]
    topo_aware_rank_finish_us: List[float]


@dataclass(frozen=True)
class PDWireBreakEvenReport:
    seq_len: int
    wire_bw_mb_s: float
    bf16_wire_ms: float
    fp8_wire_ms: float
    latent_2kb_int4_wire_ms: float
    wire_reduction_2kb_vs_bf16_x: float
    net_ttft_delta_bf16_ms: float
    net_ttft_delta_2kb_ms: float
    min_compression_for_win_x: float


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


@dataclass(frozen=True)
class PivotRLRolloutEfficiencyReport:
    total_turns: int
    selected_pivots: List[int]
    full_rollout_tokens: int
    pivot_rollout_tokens: int
    rollout_savings_pct: float
    apc_prefill_tokens_saved: int
    critic_grpo_crossover_n_star: float


def _sample_beta(rng: random.Random, alpha: float, beta: float) -> float:
    x = rng.gammavariate(alpha, 1.0)
    y = rng.gammavariate(beta, 1.0)
    return x / (x + y)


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
    """Compare worst-rank token load without EPLB (strided modulo) vs greedy EPLB replication + LPT packing."""
    if num_routed_experts % num_ranks != 0:
        raise ValueError("num_routed_experts must be divisible by num_ranks")
    raw_probs = [1.0 / ((i + 1) ** zipf_exponent) for i in range(num_routed_experts)]
    total_p = sum(raw_probs)
    probs = [p / total_p for p in raw_probs]

    base_per_rank = num_routed_experts // num_ranks
    naive_loads = [0.0] * num_ranks
    for e_id in range(num_routed_experts):
        naive_loads[e_id % num_ranks] += probs[e_id]
    naive_ratio = max(naive_loads) / (sum(naive_loads) / float(num_ranks))

    replica_counts = [1] * num_routed_experts
    total_extra = num_ranks * redundant_replicas_per_rank
    for _ in range(total_extra):
        hottest = max(range(num_routed_experts), key=lambda e: probs[e] / float(replica_counts[e]))
        replica_counts[hottest] += 1

    shards: List[float] = []
    for e_id in range(num_routed_experts):
        c = replica_counts[e_id]
        shards.extend([probs[e_id] / float(c)] * c)
    shards.sort(reverse=True)

    cap_slots = base_per_rank + redundant_replicas_per_rank
    eplb_loads = [0.0] * num_ranks
    slot_used = [0] * num_ranks
    for w_s in shards:
        target_r = min((r for r in range(num_ranks) if slot_used[r] < cap_slots), key=lambda r: eplb_loads[r])
        eplb_loads[target_r] += w_s
        slot_used[target_r] += 1

    eplb_ratio = max(eplb_loads) / (sum(eplb_loads) / float(num_ranks))
    return EPLBImbalanceReport(
        num_ranks=num_ranks,
        num_routed_experts=num_routed_experts,
        redundant_replicas_per_rank=redundant_replicas_per_rank,
        max_over_mean_without_eplb=round(naive_ratio, 4),
        max_over_mean_with_eplb=round(eplb_ratio, 4),
        imbalance_reduction_factor=round(naive_ratio / max(eplb_ratio, 1e-9), 4),
    )


def evaluate_topology_aware_asymmetric_eplb(
    expert_counts: Optional[Sequence[float]] = None,
    num_ranks: int = 3,
    num_redundant: int = 3,
    rank_gemm_us_per_tok: Sequence[float] = (0.608, 0.813, 0.834),
    rank_remote_comm_us_per_tok: Sequence[float] = (0.35, 0.45, 7.80),
) -> AsymmetricEPLBComparisonReport:
    """Compare unreplicated block, topology-blind homogeneous EPLB, and topology-aware LPT EPLB.

    Defaults reflect the live 3-node heterogeneous cluster (Blackwell PRO 5000 + Ada RTX 5880 + Ada L20)
    where Rank 2 has the slowest cross-fabric link.
    """
    if expert_counts is None:
        raw = [1.0 / ((i + 1) ** 1.15) for i in range(24)]
        norm = 6144.0 / sum(raw)
        counts = [v * norm for v in raw]
    else:
        counts = [float(v) for v in expert_counts]
    num_experts = len(counts)
    if num_experts % num_ranks != 0 or num_redundant % num_ranks != 0:
        raise ValueError("num_experts and num_redundant must be divisible by num_ranks")

    local_share = 1.0 / float(num_ranks)
    per_tok_cost = [
        float(rank_gemm_us_per_tok[r]) + (1.0 - local_share) * float(rank_remote_comm_us_per_tok[r])
        for r in range(num_ranks)
    ]

    # 1) Unreplicated placement: hottest experts happen to sit on Rank 0 (fastest wire/GPU)
    base_per_rank = num_experts // num_ranks
    unrep_toks = [0.0] * num_ranks
    for e_id, w in enumerate(counts):
        unrep_toks[e_id // base_per_rank] += w
    unrep_makespan = max(unrep_toks[r] * per_tok_cost[r] for r in range(num_ranks))

    # Build replicated shards via greedy hottest-replica splitting
    rep_cnt = [1] * num_experts
    for _ in range(num_redundant):
        hottest = max(range(num_experts), key=lambda e: counts[e] / float(rep_cnt[e]))
        rep_cnt[hottest] += 1
    shards: List[Tuple[float, int]] = []
    for e_id in range(num_experts):
        w = counts[e_id] / float(rep_cnt[e_id])
        for _ in range(rep_cnt[e_id]):
            shards.append((w, e_id))
    shards.sort(key=lambda pair: pair[0], reverse=True)
    cap_slots = (num_experts + num_redundant) // num_ranks

    # 2) Topology-blind homogeneous EPLB (balances raw tokens, ignores per_tok_cost!)
    blind_toks = [0.0] * num_ranks
    blind_slots = [0] * num_ranks
    for tok_w, _ in shards:
        best_r = min((r for r in range(num_ranks) if blind_slots[r] < cap_slots), key=lambda r: blind_toks[r])
        blind_toks[best_r] += tok_w
        blind_slots[best_r] += 1
    blind_finish = [blind_toks[r] * per_tok_cost[r] for r in range(num_ranks)]
    blind_makespan = max(blind_finish)

    # 3) Topology-aware asymmetric LPT EPLB (minimizes makespan finish time directly!)
    topo_toks = [0.0] * num_ranks
    topo_finish = [0.0] * num_ranks
    topo_slots = [0] * num_ranks
    e2r: List[List[int]] = [[] for _ in range(num_experts)]
    for tok_w, eid in shards:
        elig = [r for r in range(num_ranks) if topo_slots[r] < cap_slots]
        cands = [r for r in elig if r not in e2r[eid]] or elig
        best_r = min(cands, key=lambda r: topo_finish[r] + tok_w * per_tok_cost[r])
        topo_toks[best_r] += tok_w
        topo_finish[best_r] += tok_w * per_tok_cost[best_r]
        topo_slots[best_r] += 1
        e2r[eid].append(best_r)
    topo_makespan = max(topo_finish)

    return AsymmetricEPLBComparisonReport(
        num_ranks=num_ranks,
        unreplicated_makespan_us=round(unrep_makespan, 2),
        blind_homogeneous_eplb_makespan_us=round(blind_makespan, 2),
        topology_aware_eplb_makespan_us=round(topo_makespan, 2),
        blind_eplb_slowdown_vs_unreplicated_x=round(blind_makespan / max(unrep_makespan, 1e-9), 3),
        topo_aware_speedup_vs_blind_x=round(blind_makespan / max(topo_makespan, 1e-9), 3),
        blind_rank_tokens=[round(v, 1) for v in blind_toks],
        topo_aware_rank_tokens=[round(v, 1) for v in topo_toks],
        topo_aware_rank_finish_us=[round(v, 2) for v in topo_finish],
    )


def analyze_heterogeneous_pd_kv_wire_break_even(
    seq_len: int = 16384,
    raw_bf16_bytes_per_tok: float = 28672.0,
    fp8_bytes_per_tok: float = 14784.0,
    latent_2kb_int4_bytes_per_tok: float = 2304.0,
    wire_bw_mb_s: float = 516.0,
    prefill_compute_saved_ms: float = 400.0,
) -> PDWireBreakEvenReport:
    """Compute cross-node KV wire latency & net TTFT break-even for heterogeneous PD Disaggregation."""
    bw_bytes_per_ms = max(float(wire_bw_mb_s), 1e-6) * 1000.0
    bf16_ms = (seq_len * raw_bf16_bytes_per_tok) / bw_bytes_per_ms
    fp8_ms = (seq_len * fp8_bytes_per_tok) / bw_bytes_per_ms
    lat_ms = (seq_len * latent_2kb_int4_bytes_per_tok) / bw_bytes_per_ms
    return PDWireBreakEvenReport(
        seq_len=int(seq_len),
        wire_bw_mb_s=round(float(wire_bw_mb_s), 2),
        bf16_wire_ms=round(bf16_ms, 2),
        fp8_wire_ms=round(fp8_ms, 2),
        latent_2kb_int4_wire_ms=round(lat_ms, 2),
        wire_reduction_2kb_vs_bf16_x=round(bf16_ms / max(lat_ms, 1e-9), 2),
        net_ttft_delta_bf16_ms=round(bf16_ms - prefill_compute_saved_ms, 2),
        net_ttft_delta_2kb_ms=round(lat_ms - prefill_compute_saved_ms, 2),
        min_compression_for_win_x=round(bf16_ms / max(prefill_compute_saved_ms, 1e-9), 3),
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
    bytes_per_tok_per_layer = 2.0 * h_kv * head_dim * 2.0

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
    rng = random.Random(seed)
    acc_fixed_total = 0.0
    acc_var_total = 0.0
    draft_len_var_total = 0.0

    for _ in range(num_trials):
        step_conf: List[float] = []
        draws: List[bool] = []
        for _ in range(fixed_k):
            if rng.random() < 0.68:
                p = _sample_beta(rng, 9.0, 1.5)
            else:
                p = _sample_beta(rng, 1.8, 3.5)
            step_conf.append(p)
            draws.append(rng.random() < p)

        cnt_f = 1.0
        for k in range(fixed_k):
            if draws[k]:
                cnt_f += 1.0
            else:
                break
        acc_fixed_total += cnt_f

        d_len = 0
        for k in range(fixed_k):
            if k > 0 and step_conf[k] < confidence_threshold:
                break
            d_len += 1
            if step_conf[k] < confidence_threshold:
                break
        draft_len_var_total += d_len
        cnt_v = 1.0
        for k in range(d_len):
            if draws[k]:
                cnt_v += 1.0
            else:
                break
        acc_var_total += cnt_v

    mean_acc_fixed = acc_fixed_total / float(num_trials)
    mean_acc_var = acc_var_total / float(num_trials)
    mean_d_var = draft_len_var_total / float(num_trials)
    time_fixed_ms = fixed_k * per_draft_step_ms + base_verify_ms + (1.0 + fixed_k) * per_verify_token_slope_ms
    time_var_ms = mean_d_var * per_draft_step_ms + base_verify_ms + (1.0 + mean_d_var) * per_verify_token_slope_ms
    gp_fixed = mean_acc_fixed / time_fixed_ms
    gp_var = mean_acc_var / time_var_ms

    return DSparkVarlenMTPReport(
        fixed_k=fixed_k,
        confidence_threshold=confidence_threshold,
        mean_draft_len_fixed=float(fixed_k),
        mean_draft_len_varlen=round(mean_d_var, 3),
        verify_tokens_saved_pct=round((fixed_k - mean_d_var) / float(fixed_k) * 100.0, 2),
        expected_accepted_fixed=round(mean_acc_fixed, 3),
        expected_accepted_varlen=round(mean_acc_var, 3),
        goodput_gain_pct=round((gp_var / gp_fixed - 1.0) * 100.0, 2),
    )


def analyze_pivotrl_prefix_cache_rollout_efficiency(
    turn_success_probs: Sequence[float] = (0.98, 0.94, 0.52, 0.91, 0.48, 0.04, 0.89, 0.97),
    top_k_pivots: int = 2,
    group_rollouts: int = 8,
    turn_tokens: int = 256,
    mc_variance: float = 0.25,
    critic_bias: float = 0.125,
) -> PivotRLRolloutEfficiencyReport:
    """Compute PivotRL variance-ranked rollout surgery savings, APC prefix savings, and Critic N*."""
    t_total = len(turn_success_probs)
    k = max(1, min(top_k_pivots, t_total))
    variances = [p * (1.0 - p) for p in turn_success_probs]
    pivots = sorted(sorted(range(t_total), key=lambda i: (-variances[i], i))[:k])
    full_tok = group_rollouts * t_total * turn_tokens
    piv_tok = group_rollouts * k * turn_tokens
    apc_saved = sum((group_rollouts - 1) * p * turn_tokens for p in pivots)
    n_star = max(0.0, mc_variance) / max(critic_bias * critic_bias, 1e-18)
    return PivotRLRolloutEfficiencyReport(
        total_turns=t_total,
        selected_pivots=pivots,
        full_rollout_tokens=full_tok,
        pivot_rollout_tokens=piv_tok,
        rollout_savings_pct=round((1.0 - piv_tok / max(full_tok, 1)) * 100.0, 2),
        apc_prefill_tokens_saved=apc_saved,
        critic_grpo_crossover_n_star=round(n_star, 3),
    )


def main() -> None:
    payload: Dict[str, object] = {
        "wide_ep_roofline": [asdict(p) for p in analyze_wide_ep_decode_roofline()],
        "eplb_decode_1_replica": asdict(evaluate_eplb_redundant_expert_placement(redundant_replicas_per_rank=1)),
        "eplb_prefill_4_replicas": asdict(evaluate_eplb_redundant_expert_placement(redundant_replicas_per_rank=4)),
        "topology_aware_asymmetric_eplb": asdict(evaluate_topology_aware_asymmetric_eplb()),
        "heterogeneous_pd_kv_wire_break_even": asdict(analyze_heterogeneous_pd_kv_wire_break_even()),
        "hybrid_long_context_memory": [asdict(p) for p in compare_long_context_hybrid_state_footprints()],
        "dspark_varlen_mtp": asdict(simulate_dspark_varlen_mtp_goodput()),
        "pivotrl_rollout_efficiency": asdict(analyze_pivotrl_prefix_cache_rollout_efficiency()),
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
