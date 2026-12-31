"""Executable First-Principles Models for 1M Hybrid KV, Single-Pass Absorbed-MLA (#28) & Thin-MatMul FMM Falsification.

Pure Python standard library (zero third-party dependencies), aligned with
``polymorphic-kernel-lab v1.4.0–v1.5.0`` dual-silicon measurements (Blackwell ``sm_120`` & Ada ``sm_89``).

1. **Long-Context (1M) 4-Architecture KV Footprint Comparison**
   - ``Dense_GQA8_BF16`` (4,096 B/tok/layer)
   - ``SWA_4096_BF16`` (bounded 4,096-token sliding window per layer)
   - ``Pure_Mamba2_SSM`` (constant recurrent state; zero linear KV growth)
   - ``Hybrid_3to1_GDN_FP8_plus_MLA_INT4_FP8`` (75% constant FP8 Gated-DeltaNet + 25% 354 B/tok/layer MLA)
     achieving ~46x reduction at 1M tokens while preserving exact global needle retrieval.
2. **Single-Pass Absorbed-MLA (#28) vs Multi-Pass (#27) & L2 Residency Cliff**
   - ``#27`` splits ``d_v=512`` into ``pid_vd=4`` CTAs and re-reads ``c_KV + k_R`` + scale per CTA
     (``4.8136x`` amplification: 1,704 B/tok vs 354 B/tok).
   - ``#28`` accumulates all four ``128``-dim value slices in registers in a single pass (``1.000x`` traffic:
     354 B/tok) vs ``FlashMLA_BF16`` (1,152 B/tok) and ``GQA4_BF16`` (2,048 B/tok).
   - Computes exact ``L_crit`` tokens where the active KV working set crosses the L2 cache capacity
     (e.g. ``96 MiB`` on Blackwell RTX PRO 5000).
3. **Decode Thin-MatMul Roofline vs Bilinear Fast Matrix Multiplication (FMM)**
   - Compares weight-bit compression (``W4A16`` / ``MXFP4`` 4.25 bits/weight) against bilinear FMM
     schemes (e.g. Strassen ``2x2x2_7``, AlphaTensor/``4x4x4_49``) that cut FLOPs but add dynamic
     activation combination & workspace read/write traffic — proving why FMM slows down memory-bound
     LLM decode (``M <= 64``, speedup < 1.0) while quantization wins (> 1.0x).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Dict, List


MIB = 1024 * 1024

# Exact per-token-per-layer KV byte footprints.
BYTES_GQA8_BF16 = 4096.0          # 2 * 8 KV heads * 128 head_dim * 2 B
BYTES_GQA4_BF16 = 2048.0          # 2 * 4 KV heads * 128 head_dim * 2 B
BYTES_FLASH_MLA_BF16 = 1152.0     # (512 c_KV + 64 k_R) * 2 B
BYTES_MLA_INT4_FP8 = 354.0        # 288 B INT4 c_KV + 64 B FP8 k_R + 2 B BF16 scale
BYTES_MLA_V27_MULTIPASS = 1704.0  # pid_vd=4 re-read amplification (1704 / 354 = 4.8136x)
GDN_FP8_STATE_MIB_PER_LAYER = 12.375 / 24.0  # Qwen3.5-style 24 GDN layers = 12.375 MiB total
MAMBA2_STATE_MIB_PER_LAYER = 0.25            # Representative constant SSM state per layer

FMM_SCHEMES: Dict[str, Dict[str, float]] = {
    "2x2x2_7": {"flop_ratio": 7.0 / 8.0, "ws_overhead_factor": 2.5},
    "4x4x4_49": {"flop_ratio": 49.0 / 64.0, "ws_overhead_factor": 4.0},
    "4x4x4_47": {"flop_ratio": 47.0 / 64.0, "ws_overhead_factor": 4.5},
}


@dataclass(frozen=True)
class LongContextKVRow:
    architecture: str
    seq_len: int
    num_layers: int
    kv_bytes: float
    kv_mib: float
    reduction_vs_dense_gqa8_x: float
    preserves_exact_global_attention: bool


@dataclass(frozen=True)
class AbsorbedMLARooflineReport:
    seq_len: int
    num_q_heads: int
    l2_bytes: int
    l2_critical_tokens_single_pass_354b: int
    l2_critical_tokens_flash_mla_bf16: int
    l2_critical_tokens_gqa4_bf16: int
    v27_read_amplification_x: float
    single_pass_354b_mib: float
    v27_effective_read_mib: float
    flash_mla_bf16_mib: float
    gqa4_bf16_mib: float
    single_pass_tier: str
    flash_mla_tier: str
    est_time_v28_us: float
    est_time_v27_us: float
    est_time_flash_mla_bf16_us: float
    est_time_gqa4_bf16_us: float
    speedup_v28_vs_v27_x: float
    speedup_v28_vs_flash_mla_bf16_x: float
    speedup_v28_vs_gqa4_bf16_x: float


@dataclass(frozen=True)
class ThinMatMulFMMReport:
    batch_m: int
    k_dim: int
    n_dim: int
    fmm_scheme: str
    weight_bits: float
    baseline_ai_flops_per_byte: float
    hardware_ridge_flops_per_byte: float
    is_memory_bound: bool
    baseline_time_us: float
    fmm_bf16_time_us: float
    w4a16_time_us: float
    fmm_speedup_vs_bf16_x: float
    w4a16_speedup_vs_bf16_x: float


def compare_long_context_kv_architectures(
    seq_len: int = 1_048_576,
    num_layers: int = 28,
    swa_window: int = 4096,
) -> List[LongContextKVRow]:
    """Compare total KV/state footprint across four long-context serving architectures."""
    if seq_len <= 0 or num_layers <= 0 or swa_window <= 0:
        raise ValueError("seq_len, num_layers, and swa_window must be > 0")

    dense_bytes = seq_len * num_layers * BYTES_GQA8_BF16
    swa_bytes = min(seq_len, swa_window) * num_layers * BYTES_GQA8_BF16
    mamba_bytes = num_layers * MAMBA2_STATE_MIB_PER_LAYER * MIB

    num_full_attn = max(1, round(num_layers * 0.25))
    num_gdn = num_layers - num_full_attn
    hybrid_bytes = (
        num_full_attn * seq_len * BYTES_MLA_INT4_FP8
        + num_gdn * GDN_FP8_STATE_MIB_PER_LAYER * MIB
    )

    specs = [
        ("Dense_GQA8_BF16", dense_bytes, True),
        ("SWA_4096_BF16", swa_bytes, False),
        ("Pure_Mamba2_SSM", mamba_bytes, False),
        ("Hybrid_3to1_GDN_FP8_plus_MLA_INT4_FP8", hybrid_bytes, True),
    ]
    return [
        LongContextKVRow(
            architecture=name,
            seq_len=seq_len,
            num_layers=num_layers,
            kv_bytes=round(b, 1),
            kv_mib=round(b / MIB, 3),
            reduction_vs_dense_gqa8_x=round(dense_bytes / b, 2),
            preserves_exact_global_attention=global_ok,
        )
        for name, b, global_ok in specs
    ]


def analyze_absorbed_mla_single_vs_multipass(
    seq_len: int,
    num_q_heads: int = 16,
    l2_bytes: int = 96 * MIB,
    hbm_bw_gbps: float = 1344.0,
    l2_bw_gbps: float = 4200.0,
    launch_overhead_us: float = 12.0,
    l2_cutoff_head_multiplier: int = 2,
) -> AbsorbedMLARooflineReport:
    """Model Kernel #28 (single-pass 354 B/tok) vs #27 (pid_vd=4 4.81x amplification) and L2 cliff.

    Note: ``l2_cutoff_head_multiplier`` captures multi-stage/prefetch residency pressure when
    modeling the effective L2 token cliff; with ``l2_bytes=96 MiB`` and ``l2_cutoff_head_multiplier=2``,
    ``floor(96 MiB / (2 * 354 B)) = 142,179`` tokens for single-pass Absorbed-MLA INT4+FP8.
    """
    if seq_len <= 0 or num_q_heads <= 0 or l2_bytes <= 0:
        raise ValueError("seq_len, num_q_heads, and l2_bytes must be > 0")
    if hbm_bw_gbps <= 0 or l2_bw_gbps <= 0:
        raise ValueError("bandwidth values must be > 0")

    def _l2_crit(bytes_per_tok: float) -> int:
        return int(math.floor(l2_bytes / (l2_cutoff_head_multiplier * bytes_per_tok)))

    def _tier_and_time_us(footprint_bytes: float, effective_read_bytes: float) -> tuple[str, float]:
        # Working set fits in L2 -> L2 bandwidth dominates; otherwise spills to HBM.
        in_l2 = footprint_bytes <= l2_bytes
        bw_bps = (l2_bw_gbps if in_l2 else hbm_bw_gbps) * 1e9
        tier = "L2" if in_l2 else "HBM"
        return tier, launch_overhead_us + (effective_read_bytes / bw_bps) * 1e6

    # Per-layer absorbed MLA working set is shared across all query heads (MQA-style latent).
    v28_fp = seq_len * BYTES_MLA_INT4_FP8
    v27_read = seq_len * BYTES_MLA_V27_MULTIPASS
    flash_mla_fp = seq_len * BYTES_FLASH_MLA_BF16
    gqa4_fp = seq_len * BYTES_GQA4_BF16

    # Decode attention reads scale gently with head-group wave repetition when H_q > 16.
    wave_factor = max(1.0, num_q_heads / 32.0)
    v28_tier, t_v28 = _tier_and_time_us(v28_fp, v28_fp * wave_factor)
    _, t_v27 = _tier_and_time_us(v28_fp, v27_read * wave_factor)
    mla_tier, t_mla = _tier_and_time_us(flash_mla_fp, flash_mla_fp * wave_factor)
    _, t_gqa4 = _tier_and_time_us(gqa4_fp, gqa4_fp * wave_factor)

    return AbsorbedMLARooflineReport(
        seq_len=seq_len,
        num_q_heads=num_q_heads,
        l2_bytes=l2_bytes,
        l2_critical_tokens_single_pass_354b=_l2_crit(BYTES_MLA_INT4_FP8),
        l2_critical_tokens_flash_mla_bf16=_l2_crit(BYTES_FLASH_MLA_BF16),
        l2_critical_tokens_gqa4_bf16=_l2_crit(BYTES_GQA4_BF16),
        v27_read_amplification_x=round(BYTES_MLA_V27_MULTIPASS / BYTES_MLA_INT4_FP8, 4),
        single_pass_354b_mib=round(v28_fp / MIB, 3),
        v27_effective_read_mib=round(v27_read / MIB, 3),
        flash_mla_bf16_mib=round(flash_mla_fp / MIB, 3),
        gqa4_bf16_mib=round(gqa4_fp / MIB, 3),
        single_pass_tier=v28_tier,
        flash_mla_tier=mla_tier,
        est_time_v28_us=round(t_v28, 3),
        est_time_v27_us=round(t_v27, 3),
        est_time_flash_mla_bf16_us=round(t_mla, 3),
        est_time_gqa4_bf16_us=round(t_gqa4, 3),
        speedup_v28_vs_v27_x=round(t_v27 / t_v28, 3),
        speedup_v28_vs_flash_mla_bf16_x=round(t_mla / t_v28, 3),
        speedup_v28_vs_gqa4_bf16_x=round(t_gqa4 / t_v28, 3),
    )


def evaluate_thin_matmul_vs_bilinear_fmm(
    batch_m: int,
    k_dim: int,
    n_dim: int,
    weight_bits: float = 4.25,
    fmm_scheme: str = "4x4x4_49",
    hbm_bw_gbps: float = 1344.0,
    tc_tflops: float = 200.0,
) -> ThinMatMulFMMReport:
    """Compare bilinear FMM FLOP reduction vs W4A16 weight-bit compression in thin LLM decode."""
    if batch_m <= 0 or k_dim <= 0 or n_dim <= 0:
        raise ValueError("batch_m, k_dim, and n_dim must be > 0")
    if weight_bits <= 0 or hbm_bw_gbps <= 0 or tc_tflops <= 0:
        raise ValueError("weight_bits, hbm_bw_gbps, and tc_tflops must be > 0")
    if fmm_scheme not in FMM_SCHEMES:
        raise ValueError(f"Unknown fmm_scheme {fmm_scheme!r}; expected one of {sorted(FMM_SCHEMES)}")

    scheme = FMM_SCHEMES[fmm_scheme]
    bw_bps = hbm_bw_gbps * 1e9
    flops_ps = tc_tflops * 1e12
    ridge = flops_ps / bw_bps

    flops = 2.0 * batch_m * k_dim * n_dim
    act_bytes = 2.0 * (batch_m * k_dim + batch_m * n_dim)  # BF16 activations + outputs
    w_bf16_bytes = 2.0 * k_dim * n_dim
    w_quant_bytes = (weight_bits / 8.0) * k_dim * n_dim

    base_bytes = w_bf16_bytes + act_bytes
    base_ai = flops / base_bytes
    base_time_s = max(base_bytes / bw_bps, flops / flops_ps)

    # Bilinear FMM cuts matmul FLOPs but adds dynamic linear-combination reads/writes over
    # BF16 weight tiles and activations plus intermediate workspace round-trips.
    fmm_flops = flops * scheme["flop_ratio"]
    fmm_extra_bytes = scheme["ws_overhead_factor"] * (w_bf16_bytes * 0.25 + act_bytes)
    fmm_bytes = base_bytes + fmm_extra_bytes
    fmm_time_s = max(fmm_bytes / bw_bps, fmm_flops / flops_ps)

    # W4A16/MXFP4 cuts weight HBM traffic directly, paying modest dequant compute overhead.
    w4_bytes = w_quant_bytes + act_bytes
    w4_flops = flops * 1.05
    w4_time_s = max(w4_bytes / bw_bps, w4_flops / flops_ps)

    return ThinMatMulFMMReport(
        batch_m=batch_m,
        k_dim=k_dim,
        n_dim=n_dim,
        fmm_scheme=fmm_scheme,
        weight_bits=weight_bits,
        baseline_ai_flops_per_byte=round(base_ai, 3),
        hardware_ridge_flops_per_byte=round(ridge, 3),
        is_memory_bound=base_ai < ridge,
        baseline_time_us=round(base_time_s * 1e6, 3),
        fmm_bf16_time_us=round(fmm_time_s * 1e6, 3),
        w4a16_time_us=round(w4_time_s * 1e6, 3),
        fmm_speedup_vs_bf16_x=round(base_time_s / fmm_time_s, 3),
        w4a16_speedup_vs_bf16_x=round(base_time_s / w4_time_s, 3),
    )


def main() -> None:
    kv = [asdict(r) for r in compare_long_context_kv_architectures()]
    mla = [
        asdict(analyze_absorbed_mla_single_vs_multipass(seq_len=s))
        for s in (32_768, 131_072, 262_144)
    ]
    fmm = [
        asdict(evaluate_thin_matmul_vs_bilinear_fmm(batch_m=m, k_dim=4096, n_dim=4096))
        for m in (1, 16, 64, 512)
    ]
    print(json.dumps({"long_context_1m_kv": kv, "absorbed_mla": mla, "thin_matmul_fmm": fmm}, indent=2))


if __name__ == "__main__":
    main()
