from __future__ import annotations

import unittest

from llmbench.wide_ep_and_hybrid_serving import (
    analyze_heterogeneous_pd_kv_wire_break_even,
    analyze_pivotrl_prefix_cache_rollout_efficiency,
    analyze_wide_ep_decode_roofline,
    compare_long_context_hybrid_state_footprints,
    evaluate_eplb_redundant_expert_placement,
    evaluate_topology_aware_asymmetric_eplb,
    simulate_dspark_varlen_mtp_goodput,
)


class WideEPAndHybridServingTests(unittest.TestCase):
    def test_wide_ep_slashes_hbm_streaming_tpot_under_comm_overlap(self) -> None:
        pts = {p.ep_degree: p for p in analyze_wide_ep_decode_roofline()}
        self.assertGreater(pts[1].hbm_weight_read_ms, pts[64].hbm_weight_read_ms * 8.0)
        self.assertLess(pts[64].dual_microbatch_overlapped_tpot_ms, pts[8].dual_microbatch_overlapped_tpot_ms)

    def test_eplb_redundant_replicas_collapse_zipf_rank_imbalance(self) -> None:
        rep1 = evaluate_eplb_redundant_expert_placement(redundant_replicas_per_rank=1)
        rep4 = evaluate_eplb_redundant_expert_placement(redundant_replicas_per_rank=4)
        self.assertGreater(rep1.max_over_mean_without_eplb, 2.0)
        self.assertLess(rep1.max_over_mean_with_eplb, 1.25)
        self.assertLessEqual(rep4.max_over_mean_with_eplb, rep1.max_over_mean_with_eplb)

    def test_topology_blind_eplb_backfires_and_topo_aware_wins(self) -> None:
        rep = evaluate_topology_aware_asymmetric_eplb()
        self.assertGreater(rep.blind_eplb_slowdown_vs_unreplicated_x, 2.0)
        self.assertGreater(rep.topo_aware_speedup_vs_blind_x, 1.7)
        # Slow Rank 2 must receive strictly fewer tokens than fast Rank 0
        self.assertLess(rep.topo_aware_rank_tokens[2], rep.topo_aware_rank_tokens[0])

    def test_heterogeneous_pd_kv_wire_2kb_flips_ttft_positive_to_negative(self) -> None:
        rep = analyze_heterogeneous_pd_kv_wire_break_even(wire_bw_mb_s=516.0, prefill_compute_saved_ms=400.0)
        self.assertGreater(rep.wire_reduction_2kb_vs_bf16_x, 12.0)
        self.assertGreater(rep.net_ttft_delta_bf16_ms, 0.0)
        self.assertLess(rep.net_ttft_delta_2kb_ms, 0.0)

    def test_hybrid_deltanet_and_swa_save_nearly_4x_kv_at_long_context(self) -> None:
        pts = {p.context_len: p for p in compare_long_context_hybrid_state_footprints()}
        p128k = pts[131072]
        self.assertGreater(p128k.deltanet_savings_vs_standard_x, 3.8)
        self.assertLess(p128k.qwen35_24l_fp8_deltanet_plus_8l_kv_mib, p128k.standard_32l_gqa_kv_mib * 0.27)

    def test_dspark_varlen_mtp_saves_verify_budget_and_improves_goodput(self) -> None:
        rep = simulate_dspark_varlen_mtp_goodput()
        self.assertGreater(rep.verify_tokens_saved_pct, 25.0)
        self.assertGreater(rep.goodput_gain_pct, 4.0)

    def test_pivotrl_rollout_efficiency_and_critic_crossover(self) -> None:
        rep = analyze_pivotrl_prefix_cache_rollout_efficiency()
        self.assertEqual(rep.selected_pivots, [2, 4])
        self.assertEqual(rep.rollout_savings_pct, 75.0)
        self.assertAlmostEqual(rep.critic_grpo_crossover_n_star, 16.0, places=3)

    def test_wide_ep_module_is_strictly_stdlib_only(self) -> None:
        import sys
        import llmbench.wide_ep_and_hybrid_serving as mod

        self.assertNotIn("numpy", mod.__dict__)
        self.assertIn("math", sys.modules)


if __name__ == "__main__":
    unittest.main()
