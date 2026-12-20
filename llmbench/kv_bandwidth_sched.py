"""Frontier KV Bandwidth Scheduling (BraidKV) & Write-Time Selective Softmax (Ark).

Pure Python standard-library reference models for two December 2026 systems mechanisms:
  1. BraidKV (arXiv:2612.16196): Bandwidth-demand-aware KV cache placement across
     HBM / Host-DRAM / NVMe-SSD for multi-turn Agentic LLM serving. Models tool-conditioned
     uncached suffix length distributions D_tool = {(s_i, w_i)}, confidence-bounded
     layerwise prefill hiding budgets C*, and lower-tier-first braided placement versus
     hit-rate/recency-only LRU.
  2. Ark (arXiv:2612.06276, goombalab/ark): Write-time token routing into a contiguous
     packed exponential KV cache R(t) plus a fixed-size linear recurrent state (S, z)
     read simultaneously under a numerically stable log-space shared normalizer, avoiding
     the SIMT warp-divergence and cache-line amplification trap `1 - (1 - alpha)^32` of
     uncompacted read-time sparsity.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class AgentSessionKV:
    session_id: str
    prefix_tokens: int
    last_tool_type: str
    last_access_tick: int
    actual_next_suffix_tokens: int


# Empirical tool-response suffix distributions D_tool = [(suffix_tokens, probability)]
DEFAULT_TOOL_HISTOGRAMS: Dict[str, List[Tuple[int, float]]] = {
    "shell_status_ack": [(12, 0.35), (20, 0.45), (32, 0.15), (64, 0.05)],
    "web_api_json": [(256, 0.25), (384, 0.50), (512, 0.25)],
    "repo_grep_dump": [(1280, 0.20), (1600, 0.50), (2048, 0.30)],
}


def estimate_pipelined_prefill_window_ms(
    prefix_tokens: int,
    suffix_tokens: int,
    num_layers: int = 32,
    hidden_dim: int = 4096,
    effective_tflops: float = 110.0,
    per_layer_launch_ms: float = 0.035,
) -> float:
    """Compute hideable layerwise prefill time M_C(p, s) across (L - 1) overlapped layers."""
    if num_layers <= 1:
        return 0.0
    d = float(hidden_dim)
    s = float(suffix_tokens)
    p = float(prefix_tokens)
    # Approximate FLOPs per layer for suffix s attending to (p + s/2):
    # projections + FFN (~24 * s * d^2) + causal attention (~4 * s * (p + 0.5*s) * d)
    flops_per_layer = 24.0 * s * d * d + 4.0 * s * (p + 0.5 * s) * d
    compute_ms_per_layer = (flops_per_layer / (effective_tflops * 1e12)) * 1e3
    return float(num_layers - 1) * (compute_ms_per_layer + per_layer_launch_ms)


def compute_loading_time_budget_ms(
    prefix_tokens: int,
    suffix_histogram: Sequence[Tuple[int, float]],
    confidence_rho: float = 0.95,
    num_layers: int = 32,
    hidden_dim: int = 4096,
    effective_tflops: float = 110.0,
) -> float:
    """Derive BraidKV C* such that P_{s ~ D_tool}(M_C(p, s) >= C*) >= rho."""
    if not (0.0 < confidence_rho <= 1.0):
        raise ValueError("confidence_rho must be in (0, 1]")
    candidates = sorted(
        (
            estimate_pipelined_prefill_window_ms(
                prefix_tokens=prefix_tokens,
                suffix_tokens=s_val,
                num_layers=num_layers,
                hidden_dim=hidden_dim,
                effective_tflops=effective_tflops,
            ),
            weight,
        )
        for s_val, weight in suffix_histogram
    )
    total_w = sum(w for _, w in candidates)
    if total_w <= 0.0:
        raise ValueError("histogram weights must sum to a positive number")

    # Walk from largest candidate budget downward until cumulative mass >= rho
    cum_mass = 0.0
    for c_val, w in reversed(candidates):
        cum_mass += w / total_w
        if cum_mass + 1e-12 >= confidence_rho:
            return c_val
    return candidates[0][0]


def kv_volume_mib(
    tokens: int,
    num_layers: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    dtype_bytes: int = 2,
) -> float:
    total_bytes = 2 * num_layers * num_kv_heads * head_dim * tokens * dtype_bytes
    return float(total_bytes) / (1024.0 * 1024.0)


def transfer_time_ms(
    dram_mib: float,
    ssd_mib: float,
    dram_bw_gibs: float = 24.0,
    ssd_bw_gibs: float = 5.0,
) -> float:
    """Concurrent tiered fetch time when DRAM PCIe and NVMe->DRAM->GPU overlap."""
    t_dram = (dram_mib / 1024.0) / dram_bw_gibs * 1e3 if dram_mib > 0 else 0.0
    t_ssd = (ssd_mib / 1024.0) / ssd_bw_gibs * 1e3 if ssd_mib > 0 else 0.0
    # Concurrent braided fetch across independent PCIe/NVMe + Host-DRAM channels
    return max(t_dram, t_ssd)


def evaluate_lru_vs_braidkv(
    sessions: Sequence[AgentSessionKV],
    hbm_capacity_mib: float,
    dram_capacity_mib: float,
    tool_histograms: Optional[Dict[str, List[Tuple[int, float]]]] = None,
    confidence_rho: float = 0.95,
    dram_bw_gibs: float = 24.0,
    ssd_bw_gibs: float = 5.0,
) -> Dict[str, object]:
    """Compare LRU (recency-greedy HBM fill) vs BraidKV (lower-tier-first budget C*)."""
    hist_map = tool_histograms or DEFAULT_TOOL_HISTOGRAMS

    # --- Baseline: LRU fills HBM greedily by most recent access_tick, then DRAM, then SSD ---
    lru_order = sorted(sessions, key=lambda s: s.last_access_tick, reverse=True)
    rem_hbm = hbm_capacity_mib
    rem_dram = dram_capacity_mib
    lru_alloc: Dict[str, Tuple[float, float, float]] = {}
    for sess in lru_order:
        vol = kv_volume_mib(sess.prefix_tokens)
        in_hbm = min(vol, rem_hbm)
        rem_hbm -= in_hbm
        rem = vol - in_hbm
        in_dram = min(rem, rem_dram)
        rem_dram -= in_dram
        in_ssd = rem - in_dram
        lru_alloc[sess.session_id] = (in_hbm, in_dram, in_ssd)

    # --- BraidKV: Two-phase lower-tier-first placement using tool-aware C* ---
    # Phase 1: determine how much each session CAN place in SSD + DRAM within C* with 0 stall!
    rem_hbm_b = hbm_capacity_mib
    rem_dram_b = dram_capacity_mib
    braid_needs: List[Tuple[float, AgentSessionKV, float, float, float]] = []
    for sess in sessions:
        vol = kv_volume_mib(sess.prefix_tokens)
        c_star = compute_loading_time_budget_ms(
            prefix_tokens=sess.prefix_tokens,
            suffix_histogram=hist_map[sess.last_tool_type],
            confidence_rho=confidence_rho,
        )
        # Max MiB loadable within C* from SSD and DRAM concurrently
        max_ssd_zero_stall = min(vol, (c_star / 1e3) * ssd_bw_gibs * 1024.0)
        max_dram_zero_stall = min(
            vol - max_ssd_zero_stall, (c_star / 1e3) * dram_bw_gibs * 1024.0
        )
        min_hbm_needed = max(0.0, vol - max_ssd_zero_stall - max_dram_zero_stall)
        # Priority for scarce HBM: marginal stall avoided per MiB of HBM (1 / ssd_bw when C* is tiny)
        stall_urgency = min_hbm_needed / max(c_star, 0.05)
        braid_needs.append(
            (stall_urgency, sess, vol, max_dram_zero_stall, max_ssd_zero_stall)
        )

    # Allocate scarce HBM first to highest stall-urgency (tightest C*, e.g. short-output tools!)
    braid_needs.sort(key=lambda item: item[0], reverse=True)
    braid_alloc: Dict[str, Tuple[float, float, float]] = {}
    for _, sess, vol, dram_cap_ok, ssd_cap_ok in braid_needs:
        min_hbm = max(0.0, vol - dram_cap_ok - ssd_cap_ok)
        in_hbm = min(min_hbm, rem_hbm_b)
        rem_hbm_b -= in_hbm
        rem = vol - in_hbm
        # Place up to dram_cap_ok (plus any unallocated HBM spillover) in DRAM before SSD
        desired_dram = min(rem, max(dram_cap_ok, rem - ssd_cap_ok))
        in_dram = min(desired_dram, rem_dram_b)
        rem_dram_b -= in_dram
        in_ssd = rem - in_dram
        braid_alloc[sess.session_id] = (in_hbm, in_dram, in_ssd)

    # Phase 2: if spare HBM remains, promote SSD -> HBM then DRAM -> HBM
    if rem_hbm_b > 1e-6:
        for _, sess, _, _, _ in braid_needs:
            if rem_hbm_b <= 1e-6:
                break
            in_hbm, in_dram, in_ssd = braid_alloc[sess.session_id]
            take_ssd = min(in_ssd, rem_hbm_b)
            in_ssd -= take_ssd
            in_hbm += take_ssd
            rem_hbm_b -= take_ssd
            take_dram = min(in_dram, rem_hbm_b)
            in_dram -= take_dram
            in_hbm += take_dram
            rem_hbm_b -= take_dram
            braid_alloc[sess.session_id] = (in_hbm, in_dram, in_ssd)

    def _score_policy(alloc: Dict[str, Tuple[float, float, float]]) -> Dict[str, float]:
        total_stall = 0.0
        total_ttft = 0.0
        stalled_sessions = 0
        for sess in sessions:
            _, in_dram, in_ssd = alloc[sess.session_id]
            m_load = transfer_time_ms(
                in_dram, in_ssd, dram_bw_gibs=dram_bw_gibs, ssd_bw_gibs=ssd_bw_gibs
            )
            m_comp = estimate_pipelined_prefill_window_ms(
                prefix_tokens=sess.prefix_tokens,
                suffix_tokens=sess.actual_next_suffix_tokens,
            )
            # Final layer compute (~m_comp / 31) + overlapped pipeline + stall bubble
            full_compute = m_comp * (32.0 / 31.0)
            stall = max(0.0, m_load - m_comp)
            if stall > 1e-6:
                stalled_sessions += 1
            total_stall += stall
            total_ttft += full_compute + stall
        n = max(1, len(sessions))
        return {
            "total_stall_ms": round(total_stall, 2),
            "mean_stall_ms": round(total_stall / n, 2),
            "mean_ttft_ms": round(total_ttft / n, 2),
            "stalled_sessions": stalled_sessions,
        }

    lru_metrics = _score_policy(lru_alloc)
    braid_metrics = _score_policy(braid_alloc)
    stall_reduction = (
        1.0 - (braid_metrics["total_stall_ms"] / lru_metrics["total_stall_ms"])
        if lru_metrics["total_stall_ms"] > 0
        else 0.0
    )
    ttft_speedup = (
        lru_metrics["mean_ttft_ms"] / braid_metrics["mean_ttft_ms"]
        if braid_metrics["mean_ttft_ms"] > 0
        else 1.0
    )
    return {
        "lru": lru_metrics,
        "braidkv": braid_metrics,
        "stall_reduction_ratio": round(stall_reduction, 4),
        "mean_ttft_speedup_x": round(ttft_speedup, 3),
    }


def ark_shared_normalizer_read(
    query: Sequence[float],
    packed_keys: Sequence[Sequence[float]],
    packed_values: Sequence[Sequence[float]],
    packed_positions: Sequence[int],
    current_pos: int,
    cum_log_forget: Sequence[float],
    recurrent_state: Sequence[Sequence[float]],
    recurrent_norm_z: Sequence[float],
) -> Tuple[List[float], Dict[str, float]]:
    """Numerically stable log-space Ark dual-memory read (arXiv:2612.06276).

    Computes:
      o_t = (sum_{j in R(t)} exp(q^T k_j + L(t) - L(p_j)) v_j + S^T phi(q))
            / (sum_{j in R(t)} exp(q^T k_j + L(t) - L(p_j)) + phi(q)^T z)
    using a common max-shift `m` across both exponential logits and `log(phi(q)^T z)`.
    Uses non-negative feature map `phi(q)_i = max(0, q_i) + 1e-4`.
    """
    d_k = len(query)
    d_v = len(recurrent_state[0]) if recurrent_state else 0
    phi_q = [max(0.0, float(x)) + 1e-4 for x in query]

    # Causal packed exponential logits
    exp_logits: List[float] = []
    valid_indices: List[int] = []
    for idx, p_j in enumerate(packed_positions):
        if p_j <= current_pos:
            dot = sum(float(query[c]) * float(packed_keys[idx][c]) for c in range(d_k))
            decay = float(cum_log_forget[current_pos]) - float(cum_log_forget[p_j])
            exp_logits.append(dot + decay)
            valid_indices.append(idx)

    lin_denom = sum(phi_q[c] * float(recurrent_norm_z[c]) for c in range(d_k))
    lin_denom = max(lin_denom, 1e-30)
    log_lin_denom = math.log(lin_denom)

    m_shift = max([log_lin_denom] + exp_logits)
    exp_weights = [math.exp(l_val - m_shift) for l_val in exp_logits]
    scaled_exp_denom = sum(exp_weights)
    scaled_lin_denom = math.exp(log_lin_denom - m_shift)
    total_scaled_denom = scaled_exp_denom + scaled_lin_denom

    # Linear numerator S^T phi(q), scaled by exp(-m_shift) via log-domain factor
    lin_num = [
        sum(float(recurrent_state[c][v_i]) * phi_q[c] for c in range(d_k))
        for v_i in range(d_v)
    ]
    lin_scale = scaled_lin_denom / lin_denom  # == exp(-m_shift) without underflow crash

    out: List[float] = []
    for v_i in range(d_v):
        exp_part = sum(
            w * float(packed_values[idx][v_i])
            for w, idx in zip(exp_weights, valid_indices)
        )
        combined = (exp_part + lin_scale * lin_num[v_i]) / total_scaled_denom
        out.append(combined)

    exp_mass_share = scaled_exp_denom / total_scaled_denom
    return out, {
        "exponential_mass_share": round(exp_mass_share, 6),
        "linear_mass_share": round(1.0 - exp_mass_share, 6),
        "packed_active_keys": len(valid_indices),
    }


def analyze_ark_packing_vs_warp_divergence(
    context_len: int = 65536,
    retain_ratio: float = 0.10,
    warp_size: int = 32,
    num_layers: int = 24,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    dtype_bytes: int = 2,
) -> Dict[str, float]:
    """Quantify why write-time stream compaction beats uncompacted read-time masking."""
    if not (0.0 <= retain_ratio <= 1.0):
        raise ValueError("retain_ratio must be in [0, 1]")
    # Uncompacted read-time sparse mask: warp must execute if >=1 of 32 threads is active!
    uncompacted_active_warp_frac = 1.0 - ((1.0 - retain_ratio) ** warp_size)

    full_kv_Bytes = float(2 * num_layers * num_kv_heads * head_dim * context_len * dtype_bytes)
    packed_kv_Bytes = full_kv_Bytes * retain_ratio
    # Fixed recurrent state per layer & KV head: S [d, d] + z [d] in FP32 (4 bytes)
    recurrent_state_Bytes = float(
        num_layers * num_kv_heads * (head_dim * head_dim + head_dim) * 4
    )
    ark_total_Bytes = packed_kv_Bytes + recurrent_state_Bytes

    return {
        "context_len": context_len,
        "retain_ratio": retain_ratio,
        "uncompacted_active_warp_fraction": round(uncompacted_active_warp_frac, 4),
        "packed_active_warp_fraction": round(retain_ratio, 4),
        "full_transformer_kv_mib": round(full_kv_Bytes / (1024.0 * 1024.0), 2),
        "ark_total_memory_mib": round(ark_total_Bytes / (1024.0 * 1024.0), 2),
        "memory_reduction_ratio": round(1.0 - (ark_total_Bytes / full_kv_Bytes), 4),
        "decode_kv_bandwidth_speedup_x": round(full_kv_Bytes / max(ark_total_Bytes, 1.0), 2),
    }


def run_frontier_scenarios() -> Dict[str, object]:
    # 12 multi-turn Agentic sessions:
    # 6 recently touched `repo_grep_dump` sessions (16K prefix, long ~1600 suffix -> huge C*)
    # 6 slightly older `shell_status_ack` sessions (16K prefix, tiny ~16 suffix -> tiny C*)
    sessions: List[AgentSessionKV] = []
    for i in range(6):
        sessions.append(
            AgentSessionKV(
                session_id=f"grep-{i}",
                prefix_tokens=16384,
                last_tool_type="repo_grep_dump",
                last_access_tick=100 + i,  # More recent -> LRU greedily pins these in HBM!
                actual_next_suffix_tokens=1600,
            )
        )
    for i in range(6):
        sessions.append(
            AgentSessionKV(
                session_id=f"ack-{i}",
                prefix_tokens=16384,
                last_tool_type="shell_status_ack",
                last_access_tick=50 + i,  # Older -> LRU wrongly evicts these to DRAM/SSD!
                actual_next_suffix_tokens=16,
            )
        )

    # Each 16K prefix is 2048 MiB (2 GiB); HBM holds 6 sessions (12,288 MiB), DRAM holds 3 (6,144 MiB)
    braid_eval = evaluate_lru_vs_braidkv(
        sessions=sessions,
        hbm_capacity_mib=12288.0,
        dram_capacity_mib=6144.0,
    )
    ark_eval = analyze_ark_packing_vs_warp_divergence(
        context_len=65536, retain_ratio=0.10
    )
    return {
        "braidkv_agentic_placement": braid_eval,
        "ark_64k_packed_selective_softmax": ark_eval,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run BraidKV bandwidth-demand placement and Ark packed-softmax evaluations"
    )
    parser.add_argument("--output", help="Optional JSON output file")
    args = parser.parse_args()
    payload = json.dumps(run_frontier_scenarios(), indent=2, sort_keys=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(payload + "\n")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
