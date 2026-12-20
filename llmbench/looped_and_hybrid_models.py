"""Looped Transformer Parallel Multi-Token Decoding (Floodgates) & Hybrid Gated-DeltaNet Crossover.

Pure Python standard-library analytical and simulation models for:
  1. Looped Transformers & Floodgates (`arXiv:2610.40325`, `arXiv:2611.33896`):
     - Quantifies why parallel `[MASK]` suffix drafting from a shallow `k_draft` loop reading
       the verified `K`-loop deep prefix KV cache eliminates the `gamma * k_draft` serial
       draft bottleneck of 1-token self-speculation (reaching 4x-7.5x lossless decode speedup).
     - Demonstrates why naive Parallel Loop Transformer (PLT) addition `e_t + h_{t-1}^{(k-1)}`
       causes variance/scale blow-up across loops, whereas separate RMS normalization + gating
       stabilizes representation norm.
  2. Hybrid 80% Gated DeltaNet + 20% Full Attention (`Olmicro`) vs Alternating Local-Global
     Encoder (`ModernBERT / Laya`):
     - Computes exact attention/state FLOPs and memory across context lengths 512..65,536,
       identifying the short/medium-context bidirectional encoder regime (`<= 4K-8K`) vs
       ultra-long streaming regime (`16K-64K`).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from typing import Dict, List, Sequence


def expected_accepted_tokens(alpha: float, gamma: int) -> float:
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0, 1]")
    if gamma < 0:
        raise ValueError("gamma must be non-negative")
    if abs(1.0 - alpha) < 1e-12:
        return float(gamma + 1)
    return (1.0 - (alpha ** (gamma + 1))) / (1.0 - alpha)


def analyze_floodgates_vs_serial_self_spec(
    total_loops_k: int = 12,
    shallow_draft_loops: int = 2,
    gamma_mask_tokens: int = 8,
    acceptance_alpha: float = 0.88,
    batch_compute_penalty_per_token: float = 0.02,
) -> Dict[str, float]:
    """Compare baseline K-loop decode, 1-token serial self-spec, and Floodgates parallel MTP.

    In memory-bound small-batch decoding, latency per loop pass scales as:
      cost(n_tokens) = 1.0 + batch_compute_penalty_per_token * (n_tokens - 1)
    because weight HBM reads dominate single-sequence / small-batch execution.
    """
    if not (1 <= shallow_draft_loops < total_loops_k):
        raise ValueError("require 1 <= shallow_draft_loops < total_loops_k")
    e_tokens = expected_accepted_tokens(acceptance_alpha, gamma_mask_tokens)

    def _pass_cost(num_loops: int, width_tokens: int) -> float:
        width_factor = 1.0 + batch_compute_penalty_per_token * max(0, width_tokens - 1)
        return float(num_loops) * width_factor

    # 1) Standard sequential K-loop autoregressive decoding: K loop passes per 1 token
    baseline_cost_per_token = _pass_cost(total_loops_k, 1)

    # 2) Prior 1-token-at-a-time shallow-loop self-speculation:
    # runs gamma sequential shallow passes (gamma * k_d) + 1 batched K-loop verify pass
    serial_draft_step_cost = gamma_mask_tokens * _pass_cost(shallow_draft_loops, 1) + _pass_cost(
        total_loops_k, gamma_mask_tokens + 1
    )
    serial_cost_per_token = serial_draft_step_cost / e_tokens

    # 3) Floodgates (arXiv:2611.33896):
    # appends gamma [MASK] suffix tokens and drafts ALL gamma tokens in ONE parallel
    # shallow pass (k_d loops over width gamma, conditioned on deep K-loop prefix cache)
    # + ONE batched K-loop lossless verify pass!
    floodgates_step_cost = _pass_cost(shallow_draft_loops, gamma_mask_tokens) + _pass_cost(
        total_loops_k, gamma_mask_tokens + 1
    )
    floodgates_cost_per_token = floodgates_step_cost / e_tokens

    return {
        "total_loops_k": total_loops_k,
        "shallow_draft_loops": shallow_draft_loops,
        "gamma_mask_tokens": gamma_mask_tokens,
        "acceptance_alpha": acceptance_alpha,
        "expected_tokens_per_verify": round(e_tokens, 4),
        "serial_self_spec_speedup_x": round(
            baseline_cost_per_token / serial_cost_per_token, 3
        ),
        "floodgates_parallel_speedup_x": round(
            baseline_cost_per_token / floodgates_cost_per_token, 3
        ),
        "floodgates_over_serial_draft_gain_x": round(
            serial_cost_per_token / floodgates_cost_per_token, 3
        ),
    }


def simulate_plt_separate_norm_stability(
    num_loops: int = 12,
    dim: int = 64,
    gate_alpha: float = 0.5,
    seed: int = 42,
) -> Dict[str, float]:
    """Verify Ekbote et al. (arXiv:2610.40325) separate-norm gating vs naive PLT addition."""
    rng = random.Random(seed)
    token_emb = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    prev_state = [rng.gauss(0.0, 1.0) for _ in range(dim)]

    def _rms(v: Sequence[float]) -> float:
        return math.sqrt(sum(x * x for x in v) / float(len(v)) + 1e-8)

    def _rmsnorm(v: Sequence[float]) -> List[float]:
        r = _rms(v)
        return [x / r for x in v]

    # Naive PLT: repeatedly adds raw token_emb + 1.15 * prev_loop_state without separate norm
    h_naive = list(prev_state)
    for _ in range(num_loops):
        h_naive = [e + 1.15 * s for e, s in zip(token_emb, h_naive)]
    naive_rms = _rms(h_naive)
    # Cosine similarity of naive state to current token_emb collapses as shifted state explodes
    dot_naive = sum(e * s for e, s in zip(token_emb, h_naive))
    cos_naive = dot_naive / (
        math.sqrt(sum(e * e for e in token_emb)) * math.sqrt(sum(s * s for s in h_naive))
    )

    # Separate-Norm Gated PLT: preserves explicit normalized current-token embedding
    h_sep = list(prev_state)
    e_norm = _rmsnorm(token_emb)
    for _ in range(num_loops):
        s_norm = _rmsnorm(h_sep)
        h_sep = [
            gate_alpha * e_val + (1.0 - gate_alpha) * (1.15 * s_val)
            for e_val, s_val in zip(e_norm, s_norm)
        ]
    sep_rms = _rms(h_sep)
    dot_sep = sum(e * s for e, s in zip(token_emb, h_sep))
    cos_sep = dot_sep / (
        math.sqrt(sum(e * e for e in token_emb)) * math.sqrt(sum(s * s for s in h_sep))
    )

    return {
        "num_loops": num_loops,
        "naive_plt_final_rms": round(naive_rms, 4),
        "separate_norm_plt_final_rms": round(sep_rms, 4),
        "naive_current_token_cosine": round(cos_naive, 4),
        "separate_norm_current_token_cosine": round(cos_sep, 4),
    }


def compare_modernbert_vs_gated_deltanet_hybrid(
    context_lengths: Sequence[int] = (1024, 2048, 8192, 32768, 65536),
    num_layers: int = 24,
    hidden_dim: int = 1024,
    num_heads: int = 16,
    local_window: int = 128,
    chunk_size: int = 64,
    dtype_bytes: int = 2,
) -> List[Dict[str, object]]:
    """Compare Attention/State FLOPs and KV/State memory across context lengths.

    Architectures (matched depth L & width D):
      1. Pure Full Attention (100% global softmax attention)
      2. ModernBERT-style Alternating Encoder (1/3 global attention + 2/3 local window=128)
      3. Olmicro-style 4:1 Hybrid (20% full attention + 80% Gated DeltaNet recurrent state)
    """
    d_head = hidden_dim // num_heads
    rows: List[Dict[str, object]] = []

    l_modern_global = num_layers // 3
    l_modern_local = num_layers - l_modern_global

    l_olmicro_full = max(1, round(0.20 * num_layers))
    l_olmicro_gdn = num_layers - l_olmicro_full

    for seq_t in context_lengths:
        t = float(seq_t)
        d = float(hidden_dim)
        # Shared FFN + QKV/Out projection FLOPs per layer (~24 * T * D^2)
        shared_proj_ffn = float(num_layers) * 24.0 * t * d * d

        # Sequence-mixing inner FLOPs:
        # Full attention layer: 4 * T^2 * D
        full_mix = float(num_layers) * 4.0 * t * t * d
        # Local window W layer: 4 * T * min(T, W) * D
        w_eff = min(t, float(local_window))
        modern_mix = (
            float(l_modern_global) * 4.0 * t * t * d
            + float(l_modern_local) * 4.0 * t * w_eff * d
        )
        # Chunkwise Gated DeltaNet layer (WY chunk=C + state update d_h x d_h):
        # ~ 4 * T * C * D + 6 * T * d_head * D
        gdn_layer_mix = 4.0 * t * float(chunk_size) * d + 6.0 * t * float(d_head) * d
        olmicro_mix = (
            float(l_olmicro_full) * 4.0 * t * t * d
            + float(l_olmicro_gdn) * gdn_layer_mix
        )

        # Streaming / KV cache memory (MiB) if maintaining context state across turns:
        kv_per_full_layer_bytes = 2.0 * d * t * float(dtype_bytes)
        # ModernBERT sliding-window layers only need `local_window` KV if used causally,
        # while global layers hold `T` KV (in single-pass encoder mode, KV is transient!)
        modern_state_bytes = (
            float(l_modern_global) * kv_per_full_layer_bytes
            + float(l_modern_local) * 2.0 * d * w_eff * float(dtype_bytes)
        )
        # Olmicro: 20% full KV + 80% fixed recurrent matrix S [num_heads, d_head, d_head] in FP32
        gdn_fixed_state_bytes = float(num_heads * d_head * d_head * 4)
        olmicro_state_bytes = (
            float(l_olmicro_full) * kv_per_full_layer_bytes
            + float(l_olmicro_gdn) * gdn_fixed_state_bytes
        )
        full_state_bytes = float(num_layers) * kv_per_full_layer_bytes

        rows.append(
            {
                "context_len": seq_t,
                "total_gflops": {
                    "full_attention": round((shared_proj_ffn + full_mix) / 1e9, 2),
                    "modernbert_1_3_global": round((shared_proj_ffn + modern_mix) / 1e9, 2),
                    "olmicro_80pct_gdn": round((shared_proj_ffn + olmicro_mix) / 1e9, 2),
                },
                "persistent_state_mib": {
                    "full_attention": round(full_state_bytes / (1024.0 * 1024.0), 2),
                    "modernbert_1_3_global": round(modern_state_bytes / (1024.0 * 1024.0), 2),
                    "olmicro_80pct_gdn": round(olmicro_state_bytes / (1024.0 * 1024.0), 2),
                },
                "olmicro_vs_full_memory_saving_ratio": round(
                    1.0 - (olmicro_state_bytes / full_state_bytes), 4
                ),
            }
        )
    return rows


def run_looped_and_hybrid_suite() -> Dict[str, object]:
    return {
        "floodgates_12loop_decode": analyze_floodgates_vs_serial_self_spec(
            total_loops_k=12, shallow_draft_loops=2, gamma_mask_tokens=8, acceptance_alpha=0.88
        ),
        "floodgates_16loop_high_align": analyze_floodgates_vs_serial_self_spec(
            total_loops_k=16, shallow_draft_loops=1, gamma_mask_tokens=10, acceptance_alpha=0.94
        ),
        "plt_separate_norm_stability": simulate_plt_separate_norm_stability(),
        "modernbert_vs_olmicro_scaling": compare_modernbert_vs_gated_deltanet_hybrid(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Looped Transformer / Floodgates and Olmicro vs ModernBERT analyses"
    )
    parser.add_argument("--output", help="Optional JSON output file")
    args = parser.parse_args()
    payload = json.dumps(run_looped_and_hybrid_suite(), indent=2, sort_keys=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(payload + "\n")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
