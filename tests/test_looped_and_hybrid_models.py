import unittest

from llmbench.looped_and_hybrid_models import (
    analyze_floodgates_vs_serial_self_spec,
    compare_modernbert_vs_gated_deltanet_hybrid,
    simulate_plt_separate_norm_stability,
)


class LoopedAndHybridModelsTest(unittest.TestCase):
    def test_floodgates_parallel_mask_draft_significantly_beats_serial_self_spec(self):
        res_12 = analyze_floodgates_vs_serial_self_spec(
            total_loops_k=12, shallow_draft_loops=2, gamma_mask_tokens=8, acceptance_alpha=0.88
        )
        self.assertGreater(res_12["floodgates_parallel_speedup_x"], 4.0)
        self.assertGreater(res_12["floodgates_over_serial_draft_gain_x"], 1.7)

        res_16 = analyze_floodgates_vs_serial_self_spec(
            total_loops_k=16, shallow_draft_loops=1, gamma_mask_tokens=10, acceptance_alpha=0.94
        )
        # Reaches ~6.46x-7.5x lossless decode acceleration regime reported by Floodgates
        self.assertGreater(res_16["floodgates_parallel_speedup_x"], 6.4)

    def test_separate_norm_plt_prevents_loop_scale_explosion_and_preserves_token_signal(self):
        stab = simulate_plt_separate_norm_stability(num_loops=12)
        self.assertGreater(stab["naive_plt_final_rms"], 4.0 * stab["separate_norm_plt_final_rms"])
        self.assertLessEqual(stab["separate_norm_plt_final_rms"], 1.5)
        self.assertGreater(
            stab["separate_norm_current_token_cosine"],
            stab["naive_current_token_cosine"],
        )

    def test_modernbert_vs_olmicro_short_and_64k_crossover(self):
        table = compare_modernbert_vs_gated_deltanet_hybrid(
            context_lengths=(1024, 2048, 65536)
        )
        short_1k = table[0]
        long_64k = table[-1]

        # At 1K tokens, ModernBERT 1/3 global and Olmicro 80% GDN are within <2% total FLOPs
        # (so ModernBERT wins single-pass classification via bidirectionality + fused TRT FMHA)
        rel_diff_1k = abs(
            short_1k["total_gflops"]["modernbert_1_3_global"]
            - short_1k["total_gflops"]["olmicro_80pct_gdn"]
        ) / short_1k["total_gflops"]["olmicro_80pct_gdn"]
        self.assertLess(rel_diff_1k, 0.02)
        # At 64K tokens, Olmicro (80% GDN + 20% Full) saves ~79%+ state memory vs Full Attention
        # and uses fewer FLOPs than 1/3-global ModernBERT!
        self.assertGreater(long_64k["olmicro_vs_full_memory_saving_ratio"], 0.78)
        self.assertLess(
            long_64k["total_gflops"]["olmicro_80pct_gdn"],
            long_64k["total_gflops"]["modernbert_1_3_global"],
        )


if __name__ == "__main__":
    unittest.main()
