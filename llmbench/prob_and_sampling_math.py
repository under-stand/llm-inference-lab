"""Executable Mathematical Foundations: Information Theory, Concentration, Speculative Sampling & Verlet Momentum.

Closes W5-W10 first-principles verification in pure Python standard library:
  1. W5-W6 Information Theory & Strictly Proper Scoring Rules (CE, KL, Spherical, RPS -> RLCD)
     plus why over-sharpened 4-way distributions (`max_p -> 1.0`) collapse marginal soft decoding.
  2. W7-W8 High-Dimensional Probability: dot-product variance `Var(<q,k>) = d` vs `1/sqrt(d)`
     scaling, Gibbs entropy crystallization `H(p) -> 0`, and Softmax Jacobian norm collapse
     `||diag(p) - p p^T||_F -> 0`.
  3. W9-W10 Speculative Decoding & Symplectic Verlet Heavy-Ball (`arXiv:2612.10227`):
     exact marginal distribution identity `p_out(x) == p(x)`, acceptance rate
     `alpha = 1 - D_TV(p, q) >= 1 - sqrt(0.5 * D_KL(p || q))`, expected step length
     `E[X] = (1 - alpha^(gamma+1)) / (1 - alpha)`, and Störmer-Verlet modified energy
     dissipation on anharmonic (non-quadratic) strongly convex potentials.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from typing import Dict, List, Sequence, Tuple


def softmax(logits: Sequence[float], temperature: float = 1.0) -> List[float]:
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    scaled = [float(x) / temperature for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    z = sum(exps)
    return [e / z for e in exps]


def shannon_entropy(p: Sequence[float]) -> float:
    return -sum(pi * math.log(pi) for pi in p if pi > 0.0)


def kl_divergence(p: Sequence[float], q: Sequence[float], eps: float = 1e-15) -> float:
    return sum(
        pi * math.log(pi / max(qi, eps))
        for pi, qi in zip(p, q)
        if pi > 0.0
    )


def total_variation(p: Sequence[float], q: Sequence[float]) -> float:
    return 0.5 * sum(abs(pi - qi) for pi, qi in zip(p, q))


def rlcd_proper_reward(
    target_p: Sequence[float],
    pred_q: Sequence[float],
    w_spherical: float = 0.75,
    w_rps: float = 0.0,
    log_floor: float = -9.21034,
) -> float:
    """Expected strictly proper reward used in Laya RLCD (`log_score + w_sph * spherical - w_rps * rps`)."""
    log_score = sum(
        t * max(math.log(max(q, 1e-30)), log_floor)
        for t, q in zip(target_p, pred_q)
    )
    norm_q = math.sqrt(sum(q * q for q in pred_q))
    spherical = sum(t * q for t, q in zip(target_p, pred_q)) / max(norm_q, 1e-30)
    reward = log_score + w_spherical * spherical

    if w_rps > 0.0 and len(target_p) > 1:
        cum_t = 0.0
        cum_q = 0.0
        rps_sum = 0.0
        for idx in range(len(target_p) - 1):
            cum_t += target_p[idx]
            cum_q += pred_q[idx]
            rps_sum += (cum_q - cum_t) ** 2
        reward -= w_rps * (rps_sum / float(len(target_p) - 1))
    return reward


def softmax_jacobian_trace(p: Sequence[float]) -> float:
    """Exact trace of Softmax Jacobian: Tr(diag(p) - p p^T) = 1 - ||p||_2^2."""
    return 1.0 - sum(pi * pi for pi in p)


def analyze_sqrt_d_concentration_and_collapse(
    head_dim: int = 128,
    seq_len: int = 64,
    trials: int = 200,
    seed: int = 2026,
) -> Dict[str, float]:
    """Compare unscaled `<q, k>` vs `<q, k> / sqrt(d)` across high-dimensional trials."""
    rng = random.Random(seed)
    unscaled_dots: List[float] = []
    scaled_dots: List[float] = []
    unscaled_entropies: List[float] = []
    scaled_entropies: List[float] = []
    unscaled_jac_traces: List[float] = []
    scaled_jac_traces: List[float] = []
    unscaled_top1: List[float] = []
    scaled_top1: List[float] = []

    inv_sqrt_d = 1.0 / math.sqrt(float(head_dim))
    for _ in range(trials):
        q = [rng.gauss(0.0, 1.0) for _ in range(head_dim)]
        raw_logits: List[float] = []
        norm_logits: List[float] = []
        for _ in range(seq_len):
            k = [rng.gauss(0.0, 1.0) for _ in range(head_dim)]
            dot = sum(qi * ki for qi, ki in zip(q, k))
            raw_logits.append(dot)
            norm_logits.append(dot * inv_sqrt_d)
        unscaled_dots.extend(raw_logits)
        scaled_dots.extend(norm_logits)

        p_raw = softmax(raw_logits)
        p_scaled = softmax(norm_logits)
        unscaled_entropies.append(shannon_entropy(p_raw))
        scaled_entropies.append(shannon_entropy(p_scaled))
        unscaled_jac_traces.append(softmax_jacobian_trace(p_raw))
        scaled_jac_traces.append(softmax_jacobian_trace(p_scaled))
        unscaled_top1.append(max(p_raw))
        scaled_top1.append(max(p_scaled))

    def _var(xs: Sequence[float]) -> float:
        mean = sum(xs) / float(len(xs))
        return sum((x - mean) ** 2 for x in xs) / float(len(xs))

    return {
        "head_dim": head_dim,
        "seq_len": seq_len,
        "max_uniform_entropy": round(math.log(float(seq_len)), 4),
        "unscaled_dot_variance": round(_var(unscaled_dots), 3),
        "scaled_dot_variance": round(_var(scaled_dots), 4),
        "unscaled_mean_top1_prob": round(sum(unscaled_top1) / len(unscaled_top1), 4),
        "scaled_mean_top1_prob": round(sum(scaled_top1) / len(scaled_top1), 4),
        "unscaled_mean_entropy": round(sum(unscaled_entropies) / len(unscaled_entropies), 4),
        "scaled_mean_entropy": round(sum(scaled_entropies) / len(scaled_entropies), 4),
        "unscaled_mean_jacobian_trace": round(sum(unscaled_jac_traces) / len(unscaled_jac_traces), 5),
        "scaled_mean_jacobian_trace": round(sum(scaled_jac_traces) / len(scaled_jac_traces), 5),
    }


def speculative_decoding_exact_metrics(
    target_p: Sequence[float],
    draft_q: Sequence[float],
    gamma: int = 4,
) -> Dict[str, object]:
    """Verify exact speculative decoding marginal distribution, TV/Pinsker bound, and E[X]."""
    if len(target_p) != len(draft_q):
        raise ValueError("target_p and draft_q must have same vocabulary size")
    tv = total_variation(target_p, draft_q)
    alpha = sum(min(pi, qi) for pi, qi in zip(target_p, draft_q))
    kl_pq = kl_divergence(target_p, draft_q)
    pinsker_lower_bound = max(0.0, 1.0 - math.sqrt(0.5 * kl_pq))

    # Exact marginal output probability of modified rejection sampling:
    # P_out(x) = q(x) * min(1, p(x)/q(x)) + (1 - alpha) * max(0, p(x) - q(x)) / (1 - alpha)
    residual_mass = 1.0 - alpha
    marginal_out: List[float] = []
    for pi, qi in zip(target_p, draft_q):
        accepted_part = min(pi, qi)
        if residual_mass > 1e-15:
            residual_prob = max(0.0, pi - qi) / residual_mass
            rejected_resample_part = residual_mass * residual_prob
        else:
            rejected_resample_part = 0.0
        marginal_out.append(accepted_part + rejected_resample_part)

    max_marginal_err = max(abs(po - pi) for po, pi in zip(marginal_out, target_p))
    if abs(1.0 - alpha) < 1e-12:
        expected_tokens = float(gamma + 1)
    else:
        expected_tokens = (1.0 - (alpha ** (gamma + 1))) / (1.0 - alpha)

    return {
        "gamma": gamma,
        "acceptance_rate_alpha": round(alpha, 6),
        "one_minus_tv": round(1.0 - tv, 6),
        "kl_p_given_q": round(kl_pq, 6),
        "pinsker_alpha_lower_bound": round(pinsker_lower_bound, 6),
        "pinsker_bound_holds": bool(alpha + 1e-12 >= pinsker_lower_bound),
        "max_marginal_error_vs_target": max_marginal_err,
        "expected_tokens_per_verify_step": round(expected_tokens, 4),
    }


def simulate_verlet_heavy_ball_beyond_quadratics(
    mu: float = 1.0,
    l_quad: float = 100.0,
    quartic_c: float = 0.5,
    steps: int = 80,
) -> Dict[str, object]:
    """Compare Gradient Descent vs damped Störmer-Verlet Heavy-Ball on an anharmonic objective.

    Objective (strongly convex non-quadratic / anharmonic oscillator potential):
      f(x_1, x_2) = 0.5 * (mu * x_1^2 + L * x_2^2) + (quartic_c / 4) * (x_1^2 + x_2^2)^2
    Tracks the discrete Verlet modified energy (Orvieto, arXiv:2612.10227):
      E_verlet(x_k, v_k) = f(x_k) + 0.5 * ||v_k||^2 - (h^2 / 8) * ||grad f(x_k)||^2
    under damped leapfrog / Velocity-Verlet momentum updates.
    """
    def f_val(x: Tuple[float, float]) -> float:
        r2 = x[0] * x[0] + x[1] * x[1]
        return 0.5 * (mu * x[0] * x[0] + l_quad * x[1] * x[1]) + 0.25 * quartic_c * (r2 * r2)

    def f_grad(x: Tuple[float, float]) -> Tuple[float, float]:
        r2 = x[0] * x[0] + x[1] * x[1]
        g0 = mu * x[0] + quartic_c * r2 * x[0]
        g1 = l_quad * x[1] + quartic_c * r2 * x[1]
        return (g0, g1)

    x0 = (2.0, 1.0)
    # Effective local Lipschitz near x0: L_eff ~ l_quad + 3 * quartic_c * ||x0||^2 = 107.5
    l_eff = l_quad + 3.0 * quartic_c * (x0[0] ** 2 + x0[1] ** 2)

    # 1) Standard Gradient Descent with safe step 1 / L_eff
    eta_gd = 1.0 / l_eff
    x_gd = x0
    for _ in range(steps):
        g = f_grad(x_gd)
        x_gd = (x_gd[0] - eta_gd * g[0], x_gd[1] - eta_gd * g[1])

    # 2) Damped Velocity-Verlet / Heavy-Ball discretization:
    #Symplectic step h <= 1 / sqrt(L_eff), critical damping gamma = 2 * sqrt(mu)
    h = 0.85 / math.sqrt(l_eff)
    damping = math.exp(-2.0 * math.sqrt(mu) * h)
    x_hb = x0
    v_hb = (0.0, 0.0)
    energies: List[float] = []

    for _ in range(steps):
        g = f_grad(x_hb)
        # Half-step velocity kick + damping
        v_half = (
            damping * v_hb[0] - 0.5 * h * g[0],
            damping * v_hb[1] - 0.5 * h * g[1],
        )
        # Full-step position drift
        x_next = (x_hb[0] + h * v_half[0], x_hb[1] + h * v_half[1])
        g_next = f_grad(x_next)
        # Second half-step velocity kick
        v_next = (v_half[0] - 0.5 * h * g_next[0], v_half[1] - 0.5 * h * g_next[1])
        x_hb, v_hb = x_next, v_next

        v_norm2 = v_hb[0] ** 2 + v_hb[1] ** 2
        g_norm2 = g_next[0] ** 2 + g_next[1] ** 2
        e_verlet = f_val(x_hb) + 0.5 * v_norm2 - 0.125 * (h * h) * g_norm2
        energies.append(e_verlet)

    monotone_violations = sum(
        1 for i in range(1, len(energies)) if energies[i] > energies[i - 1] + 1e-10
    )
    return {
        "condition_number_quad": round(l_quad / mu, 2),
        "steps": steps,
        "gd_final_loss": f_val(x_gd),
        "verlet_hb_final_loss": f_val(x_hb),
        "acceleration_loss_ratio_gd_over_hb": round(
            f_val(x_gd) / max(f_val(x_hb), 1e-30), 2
        ),
        "verlet_energy_initial": round(energies[0], 6),
        "verlet_energy_final": round(energies[-1], 10),
        "verlet_energy_monotone_violations": monotone_violations,
    }


def run_math_foundations_suite() -> Dict[str, object]:
    p_true = [0.60, 0.25, 0.10, 0.05]
    q_miscal = [0.85, 0.10, 0.03, 0.02]
    q_sharp = softmax([12.0, -4.0, -5.0, -6.0])
    return {
        "w5_w6_proper_scoring_and_sharp_collapse": {
            "rlcd_true_belief_reward": round(rlcd_proper_reward(p_true, p_true, w_rps=1.0), 6),
            "rlcd_miscalibrated_reward": round(rlcd_proper_reward(p_true, q_miscal, w_rps=1.0), 6),
            "true_strictly_beats_miscalibrated": rlcd_proper_reward(p_true, p_true, w_rps=1.0)
            > rlcd_proper_reward(p_true, q_miscal, w_rps=1.0),
            "over_sharpened_max_prob": round(max(q_sharp), 8),
            "over_sharpened_entropy": round(shannon_entropy(q_sharp), 8),
        },
        "w7_w8_sqrt_d_concentration": analyze_sqrt_d_concentration_and_collapse(),
        "w9_w10_speculative_sampling": speculative_decoding_exact_metrics(
            target_p=p_true, draft_q=q_miscal, gamma=4
        ),
        "w9_w10_verlet_heavy_ball": simulate_verlet_heavy_ball_beyond_quadratics(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run W5-W10 mathematical foundation verifications (RLCD, sqrt(d), SpecDecode, Verlet HB)"
    )
    parser.add_argument("--output", help="Optional JSON output path")
    args = parser.parse_args()
    payload = json.dumps(run_math_foundations_suite(), indent=2, sort_keys=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(payload + "\n")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
