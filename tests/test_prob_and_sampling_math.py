import unittest

from llmbench.prob_and_sampling_math import (
    analyze_sqrt_d_concentration_and_collapse,
    rlcd_proper_reward,
    simulate_verlet_heavy_ball_beyond_quadratics,
    speculative_decoding_exact_metrics,
)


class ProbAndSamplingMathTest(unittest.TestCase):
    def test_rlcd_strictly_proper_scoring_uniquely_maximizes_at_true_belief(self):
        p_true = [0.50, 0.30, 0.15, 0.05]
        best = rlcd_proper_reward(p_true, p_true, w_spherical=0.75, w_rps=1.0)
        for wrong in (
            [0.80, 0.10, 0.05, 0.05],
            [0.25, 0.25, 0.25, 0.25],
            [0.05, 0.15, 0.30, 0.50],
        ):
            self.assertGreater(
                best, rlcd_proper_reward(p_true, wrong, w_spherical=0.75, w_rps=1.0)
            )
        # Ordinal RPS penalizes distant rank flip [0.05, 0.15, 0.30, 0.50] more than adjacent shift
        distant = rlcd_proper_reward(p_true, [0.05, 0.15, 0.30, 0.50], w_spherical=0.0, w_rps=1.0)
        adjacent = rlcd_proper_reward(p_true, [0.30, 0.50, 0.15, 0.05], w_spherical=0.0, w_rps=1.0)
        self.assertGreater(adjacent, distant)

    def test_sqrt_d_scaling_prevents_entropy_and_jacobian_collapse(self):
        stats = analyze_sqrt_d_concentration_and_collapse(head_dim=128, seq_len=64, trials=150)
        self.assertGreater(stats["unscaled_dot_variance"], 90.0)
        self.assertAlmostEqual(stats["scaled_dot_variance"], 1.0, delta=0.15)
        self.assertLess(stats["unscaled_mean_entropy"], 0.25 * stats["scaled_mean_entropy"])
        self.assertLess(
            stats["unscaled_mean_jacobian_trace"], 0.25 * stats["scaled_mean_jacobian_trace"]
        )
        self.assertGreater(stats["unscaled_mean_top1_prob"], 0.85)

    def test_speculative_decoding_preserves_exact_target_marginal_and_pinsker_bound(self):
        p = [0.55, 0.25, 0.12, 0.08]
        q = [0.40, 0.35, 0.15, 0.10]
        res = speculative_decoding_exact_metrics(p, q, gamma=5)
        self.assertAlmostEqual(res["acceptance_rate_alpha"], res["one_minus_tv"], places=12)
        self.assertTrue(res["pinsker_bound_holds"])
        self.assertLessEqual(res["max_marginal_error_vs_target"], 1e-15)
        self.assertGreater(res["expected_tokens_per_verify_step"], 2.5)

    def test_verlet_heavy_ball_accelerates_beyond_quadratics_with_lyapunov_decay(self):
        sim = simulate_verlet_heavy_ball_beyond_quadratics(
            mu=1.0, l_quad=100.0, quartic_c=0.5, steps=80
        )
        # Verlet Heavy-Ball outperforms safe Gradient Descent by orders of magnitude on kappa=100 + quartic
        self.assertGreater(sim["acceleration_loss_ratio_gd_over_hb"], 50.0)
        self.assertEqual(sim["verlet_energy_monotone_violations"], 0)


if __name__ == "__main__":
    unittest.main()
