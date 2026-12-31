from __future__ import annotations

import unittest

from llmbench.mla_and_thin_matmul_roofline import (
    analyze_absorbed_mla_single_vs_multipass,
    compare_long_context_kv_architectures,
    evaluate_thin_matmul_vs_bilinear_fmm,
)


class MLAAndThinMatMulRooflineTests(unittest.TestCase):
    def test_1m_hybrid_kv_achieves_46x_range_and_preserves_global_attention(self) -> None:
        rows = {r.architecture: r for r in compare_long_context_kv_architectures(seq_len=1_048_576, num_layers=28)}
        hyb = rows["Hybrid_3to1_GDN_FP8_plus_MLA_INT4_FP8"]
        self.assertTrue(hyb.preserves_exact_global_attention)
        self.assertGreater(hyb.reduction_vs_dense_gqa8_x, 45.0)
        self.assertLess(hyb.reduction_vs_dense_gqa8_x, 48.0)

    def test_swa_and_mamba_trade_exact_global_attention_for_constant_state(self) -> None:
        rows = {r.architecture: r for r in compare_long_context_kv_architectures(seq_len=1_048_576, num_layers=28)}
        self.assertFalse(rows["SWA_4096_BF16"].preserves_exact_global_attention)
        self.assertFalse(rows["Pure_Mamba2_SSM"].preserves_exact_global_attention)
        self.assertTrue(rows["Dense_GQA8_BF16"].preserves_exact_global_attention)
        self.assertGreater(rows["Pure_Mamba2_SSM"].reduction_vs_dense_gqa8_x, 1000.0)

    def test_l2_residency_cliff_matches_142179_tokens_for_354b(self) -> None:
        rep = analyze_absorbed_mla_single_vs_multipass(seq_len=131_072)
        self.assertEqual(rep.l2_critical_tokens_single_pass_354b, 142_179)
        self.assertGreater(
            rep.l2_critical_tokens_single_pass_354b,
            rep.l2_critical_tokens_flash_mla_bf16 * 3,
        )
        self.assertGreater(
            rep.l2_critical_tokens_single_pass_354b,
            rep.l2_critical_tokens_gqa4_bf16 * 5,
        )

    def test_single_pass_v28_eliminates_v27_4_81x_read_amplification(self) -> None:
        rep = analyze_absorbed_mla_single_vs_multipass(seq_len=131_072, num_q_heads=16)
        self.assertAlmostEqual(rep.v27_read_amplification_x, 4.8136, places=4)
        self.assertEqual(rep.single_pass_tier, "L2")
        self.assertEqual(rep.flash_mla_tier, "HBM")
        self.assertGreater(rep.speedup_v28_vs_v27_x, 2.5)
        self.assertGreater(rep.speedup_v28_vs_flash_mla_bf16_x, 5.0)

    def test_thin_matmul_fmm_loses_in_decode_while_w4a16_wins(self) -> None:
        for m in (1, 16, 64):
            rep = evaluate_thin_matmul_vs_bilinear_fmm(batch_m=m, k_dim=4096, n_dim=4096)
            self.assertTrue(rep.is_memory_bound)
            self.assertLess(rep.fmm_speedup_vs_bf16_x, 1.0)
            self.assertGreater(rep.w4a16_speedup_vs_bf16_x, 2.0)

    def test_large_batch_gemm_crosses_into_compute_bound_where_fmm_helps(self) -> None:
        rep = evaluate_thin_matmul_vs_bilinear_fmm(batch_m=512, k_dim=4096, n_dim=4096, fmm_scheme="4x4x4_49")
        self.assertFalse(rep.is_memory_bound)
        self.assertGreater(rep.fmm_speedup_vs_bf16_x, 1.0)

    def test_input_validation_rejects_bad_parameters(self) -> None:
        with self.assertRaises(ValueError):
            compare_long_context_kv_architectures(seq_len=0)
        with self.assertRaises(ValueError):
            analyze_absorbed_mla_single_vs_multipass(seq_len=-1)
        with self.assertRaises(ValueError):
            evaluate_thin_matmul_vs_bilinear_fmm(batch_m=1, k_dim=64, n_dim=64, fmm_scheme="invalid")

    def test_module_is_strictly_stdlib_only(self) -> None:
        import llmbench.mla_and_thin_matmul_roofline as mod

        self.assertNotIn("numpy", mod.__dict__)
        self.assertNotIn("torch", mod.__dict__)


if __name__ == "__main__":
    unittest.main()
