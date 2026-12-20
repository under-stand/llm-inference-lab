# Verified Mathematical Foundations (W5–W10: Information Theory, Concentration, Speculative Sampling & Verlet Momentum)

This document links `llmbench/prob_and_sampling_math.py` to four production and serving mechanisms:

1. **Strictly Proper Scoring Rules (`W5–W6`)**:
   - Unifies standard training Cross-Entropy ($H(p^\star) + D_{\text{KL}}(p^\star \| q)$), teacher distillation soft labels, speculative draft-target mismatch, and **Laya RLCD** (`log_score + w_sph * spherical - w_rps * RPS`).
   - Explains why over-sharpened distributions ($\max_i q_i \to 1, H(q) \to 0$) make marginal soft-decoding degenerate identically to hard boolean rules ($\Delta\text{F1} = 0$).
2. **High-Dimensional Dot-Product Concentration & $\sqrt{d}$ Scaling (`W7–W8`)**:
   - For isotropic unit-variance $q, k \in \mathbb{R}^d$, $\text{Var}(\langle q, k \rangle) = d$. Without $1/\sqrt{d}$, inverse Gibbs temperature $\beta_{\text{eff}} = \sqrt{d}$ drives Shannon entropy $H(p) \to 0$ and Softmax Jacobian norm $\|J(p)\|_F = \|\text{diag}(p) - p p^\top\|_F \to 0$.
3. **Lossless Speculative Decoding (`W9–W10`)**:
   - Modified rejection sampling satisfies exact marginal preservation $P_{\text{out}}(x) \equiv p(x)$, step acceptance $\alpha = 1 - D_{\text{TV}}(p, q) \ge 1 - \sqrt{\frac{1}{2} D_{\text{KL}}(p \| q)}$ (Pinsker), and expected tokens per verification pass $\mathbb{E}[X] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$.
4. **Symplectic Störmer–Verlet Heavy-Ball Beyond Quadratics (`W9–W10`, `arXiv:2612.10227`)**:
   - Demonstrates monotone Lyapunov dissipation of the discrete modified Verlet Hamiltonian $\mathcal{E}_{\text{Verlet}}(x_k, v_k) = f(x_k) + \frac{1}{2}\|v_k\|^2 - \frac{h^2}{8}\|\nabla f(x_k)\|^2$ and $>50\times$ loss acceleration over Gradient Descent on anharmonic ($\kappa = 100$ quadratic + quartic) potentials.

Run locally:
```bash
python3 -m llmbench.prob_and_sampling_math
python3 -m unittest discover -s tests -v
```
