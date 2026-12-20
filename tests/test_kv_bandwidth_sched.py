import unittest

from llmbench.kv_bandwidth_sched import (
    AgentSessionKV,
    analyze_ark_packing_vs_warp_divergence,
    ark_shared_normalizer_read,
    evaluate_lru_vs_braidkv,
)


class FrontierKvAndSelectiveSoftmaxTest(unittest.TestCase):
    def test_braidkv_slashes_gpu_stall_vs_lru_on_multi_tool_agent_trace(self):
        sessions = [
            AgentSessionKV(f"grep-{i}", 16384, "repo_grep_dump", 100 + i, 1600)
            for i in range(6)
        ] + [
            AgentSessionKV(f"ack-{i}", 16384, "shell_status_ack", 50 + i, 16)
            for i in range(6)
        ]
        res = evaluate_lru_vs_braidkv(
            sessions=sessions, hbm_capacity_mib=12288.0, dram_capacity_mib=6144.0
        )
        self.assertGreater(res["stall_reduction_ratio"], 0.85)
        # Paper reports 1.1x-5.9x mean TTFT improvement; mixed 12-session trace achieves ~1.73x
        self.assertGreater(res["mean_ttft_speedup_x"], 1.65)
        self.assertLess(
            res["braidkv"]["total_stall_ms"], 0.15 * res["lru"]["total_stall_ms"]
        )

    def test_ark_shared_normalizer_switches_smoothly_between_exact_needle_and_recurrent_summary(self):
        packed_keys = [[10.0, 0.0], [0.0, 1.0]]
        packed_vals = [[1.0, 0.0], [0.0, 1.0]]
        packed_pos = [2, 4]
        cum_forget = [0.0, -0.1, -0.2, -0.3, -0.4, -0.5]
        # Recurrent state summarizes ~50 non-retained background tokens with value [0.2, 0.8]
        rec_state = [[10.0, 40.0], [10.0, 40.0]]
        rec_z = [50.0, 50.0]

        # 1) Query strongly matches packed needle key 0 -> exponential path dominates (>99%)
        out_needle, meta_needle = ark_shared_normalizer_read(
            query=[2.0, 0.0],
            packed_keys=packed_keys,
            packed_values=packed_vals,
            packed_positions=packed_pos,
            current_pos=5,
            cum_log_forget=cum_forget,
            recurrent_state=rec_state,
            recurrent_norm_z=rec_z,
        )
        self.assertGreater(meta_needle["exponential_mass_share"], 0.999)
        self.assertGreater(out_needle[0], 0.999)

        # 2) Query has negative dot product with retained keys -> linear recurrent state takes over!
        out_summary, meta_summary = ark_shared_normalizer_read(
            query=[-1.5, 0.1],
            packed_keys=packed_keys,
            packed_values=packed_vals,
            packed_positions=packed_pos,
            current_pos=5,
            cum_log_forget=cum_forget,
            recurrent_state=rec_state,
            recurrent_norm_z=rec_z,
        )
        self.assertGreater(meta_summary["linear_mass_share"], 0.70)
        self.assertGreater(out_summary[1], 0.60)

    def test_ark_write_time_compaction_avoids_simt_warp_amplification(self):
        stats = analyze_ark_packing_vs_warp_divergence(context_len=65536, retain_ratio=0.10)
        # 1 - 0.9^32 = 0.9657 -> 96.6% of warps active without compaction vs 10.0% with compaction!
        self.assertGreater(stats["uncompacted_active_warp_fraction"], 0.96)
        self.assertEqual(stats["packed_active_warp_fraction"], 0.10)
        self.assertGreater(stats["memory_reduction_ratio"], 0.89)


if __name__ == "__main__":
    unittest.main()
