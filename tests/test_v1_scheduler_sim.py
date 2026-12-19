import unittest

from llmbench.v1_scheduler_sim import (
    SimRequest,
    V1UnifiedScheduler,
    compute_slot_mapping,
    estimate_workspace_kv_block_delta,
)


class V1SchedulerAndBlockTableTest(unittest.TestCase):
    def test_schedule_cap_spikes_ttft_while_tpot_stays_flat(self):
        # Mirrors Oct 2026 L20 MNS=1 vs MNS=4 at concurrency=4 with ample KV blocks
        sim_mns1 = V1UnifiedScheduler(
            max_num_seqs=1, max_num_batched_tokens=1024, num_gpu_blocks=1024
        )
        sim_mns4 = V1UnifiedScheduler(
            max_num_seqs=4, max_num_batched_tokens=1024, num_gpu_blocks=1024
        )
        for i in range(4):
            sim_mns1.add_request(SimRequest(f"q-{i}", prompt_tokens=64, max_output_tokens=32))
            sim_mns4.add_request(SimRequest(f"q-{i}", prompt_tokens=64, max_output_tokens=32))

        s1 = sim_mns1.run_until_complete()
        s4 = sim_mns4.run_until_complete()

        # Under MNS=1, req 3 waits for 3 full requests (3 * 32 = 96 steps) -> TTFT=97,
        # while active decode step spacing remains strictly 1.0 step/token.
        self.assertGreater(s1.ttft_steps_p95, 90.0)
        self.assertEqual(s4.ttft_steps_p95, 1.0)
        self.assertEqual(s1.tpot_steps_mean, 1.0)
        self.assertEqual(s4.tpot_steps_mean, 1.0)
        self.assertEqual(s1.total_preemptions, 0)
        self.assertEqual(s4.total_preemptions, 0)

    def test_isl_over_admission_causes_lifo_preemption_churn_and_peak_fit_eliminates_it(self):
        # Mirrors Nov 9, 2026 L20 vLLM #64460 repro:
        # 212 blocks * 16 = 3392 tokens; prompt=404, max_output=256 (peak=660 -> 42 blocks).
        # Sustainable peak-fit = floor(212 / 42) = 5 seqs, whereas ISL-only admits 8 seqs!
        sim_high = V1UnifiedScheduler(
            max_num_seqs=16, max_num_batched_tokens=2048, num_gpu_blocks=212, block_size=16
        )
        sim_capped = V1UnifiedScheduler(
            max_num_seqs=5, max_num_batched_tokens=2048, num_gpu_blocks=212, block_size=16
        )
        sim_ledger = V1UnifiedScheduler(
            max_num_seqs=16,
            max_num_batched_tokens=2048,
            num_gpu_blocks=212,
            block_size=16,
            peak_fit_admission=True,
        )
        for i in range(48):
            sim_high.add_request(SimRequest(f"r-{i}", prompt_tokens=404, max_output_tokens=256))
            sim_capped.add_request(SimRequest(f"r-{i}", prompt_tokens=404, max_output_tokens=256))
            sim_ledger.add_request(SimRequest(f"r-{i}", prompt_tokens=404, max_output_tokens=256))

        res_high = sim_high.run_until_complete()
        res_capped = sim_capped.run_until_complete()
        res_ledger = sim_ledger.run_until_complete()

        self.assertGreaterEqual(res_high.total_preemptions, 20)
        self.assertGreater(res_high.recomputed_tokens, 0)
        self.assertLess(res_high.goodput_efficiency, 0.90)

        self.assertEqual(res_capped.total_preemptions, 0)
        self.assertEqual(res_capped.recomputed_tokens, 0)
        self.assertAlmostEqual(res_capped.goodput_efficiency, 1.0, places=6)

        self.assertEqual(res_ledger.total_preemptions, 0)
        self.assertEqual(res_ledger.recomputed_tokens, 0)
        self.assertAlmostEqual(res_ledger.goodput_efficiency, 1.0, places=6)

    def test_block_table_to_slot_mapping_standard_and_dcp(self):
        # block_size = 4; req 0 owns blocks [7, 3], req 1 owns blocks [10]
        block_table = [
            [7, 3, 0],
            [10, 0, 0],
        ]
        req_indices = [0, 0, 0, 1]
        positions = [0, 3, 5, 2]
        slots = compute_slot_mapping(block_table, req_indices, positions, block_size=4)
        # req 0 pos 0 -> 7*4 + 0 = 28
        # req 0 pos 3 -> 7*4 + 3 = 31
        # req 0 pos 5 -> 3*4 + 1 = 13
        # req 1 pos 2 -> 10*4 + 2 = 42
        self.assertEqual(slots, [28, 31, 13, 42])

        # DCP interleaved (dcp_world_size=2, block_size=4 -> virtual_block_size=8)
        dcp_rank0 = compute_slot_mapping(
            block_table,
            req_indices=[0, 0, 0, 0],
            positions=[0, 1, 2, 3],
            block_size=4,
            dcp_world_size=2,
            dcp_rank=0,
        )
        dcp_rank1 = compute_slot_mapping(
            block_table,
            req_indices=[0, 0, 0, 0],
            positions=[0, 1, 2, 3],
            block_size=4,
            dcp_world_size=2,
            dcp_rank=1,
        )
        self.assertEqual(dcp_rank0, [28, -1, 29, -1])
        self.assertEqual(dcp_rank1, [-1, 28, -1, 29])

    def test_flashinfer_workspace_to_kv_blocks_exact_conservation(self):
        # Mirrors Nov 4, 2026 L20 vLLM #63399 repro on Qwen2.5-1.5B BF16:
        # 256 MiB -> 32 MiB saves 224 MiB; 448 KiB/block -> exact +512 blocks!
        delta = estimate_workspace_kv_block_delta(
            old_workspace_mib=256.0,
            new_workspace_mib=32.0,
            num_layers=28,
            num_kv_heads=2,
            head_dim=128,
            block_size=16,
            dtype_bytes=2,
        )
        self.assertEqual(delta["block_kib"], 448.0)
        self.assertEqual(delta["expected_delta_blocks"], 512.0)


if __name__ == "__main__":
    unittest.main()
