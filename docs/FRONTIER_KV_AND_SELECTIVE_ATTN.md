# Frontier KV & Selective Attention Mechanisms (Ark & BraidKV)

This note formalizes the executable models in `llmbench/kv_bandwidth_sched.py`, connecting two December 2026 frontier serving designs to SIMT warp execution and PCIe/NVMe pipelined roofline bounds.

---

## 1. Ark (`arXiv:2612.06276`, `goombalab/ark`): Why Write-Time Packing Avoids Warp Divergence

### 1.1 The Uncompacted Read-Time Sparse Trap
In query-dependent sparse attention (`top-k` or unstructured `10%` read-time masking), retention depends on $(q_t, k_j)$. If active keys are scattered with probability $\alpha = 0.10$ across a 32-thread SIMT warp, the probability that a warp has **at least one active thread** (and therefore cannot be skipped, executing with intra-warp branch/gather divergence) is:

$$P(\text{warp active}) = 1 - (1 - \alpha)^{32} = 1 - 0.9^{32} \approx 96.57\%$$

### 1.2 Ark's Write-Time Routing + Contiguous Stream Compaction
Ark moves routing to **write time**: each incoming token $u$ is routed **once** (`router(x_u)`):
1. **Packed Exponential Branch (`~10%` retained tokens $\mathcal{R}(t)$)**: compacted contiguously into a dense buffer storing $(k_j, v_j, p_j)$, reducing active tiles/warps and HBM reads from `96.57%` to **exact `10.0%`** with **100% intra-warp utilization**.
2. **Linear Recurrent Branch (`~90%` tokens)**: folded via chunkwise FLA Triton kernels into a fixed-size state $S_{t-1} \in \mathbb{R}^{d_k \times d_v}$ and normalizer $z_{t-1} \in \mathbb{R}^{d_k}$.
3. **Log-Space Shared Normalizer Read**:
   $$o_t = \frac{\sum_{j \in \mathcal{R}(t)} \exp(q_t^\top k_j + L(t) - L(p_j)) v_j + S_{t-1}^\top \phi(q_t)}{\sum_{j \in \mathcal{R}(t)} \exp(q_t^\top k_j + L(t) - L(p_j)) + \phi(q_t)^\top z_{t-1}}$$
   Using common shift $m = \max\bigl(\max_{j \in \mathcal{R}(t)} \ell_j,\; \log(\phi(q_t)^\top z_{t-1})\bigr)$ merges both dense kernel outputs in a branchless vector epilogue without `exp` overflow.

---

## 2. BraidKV (`arXiv:2612.16196`): Bandwidth-Demand-Aware Tiered KV Placement

### 2.1 Hit-Rate vs Pipeline-Stall Mismatch
In multi-turn Agentic serving, layer $\ell+1$'s cached prefix KV ($p$ tokens) is prefetched from Host DRAM / NVMe SSD **concurrently** with layer $\ell$'s prefill over the uncached tool-response suffix ($s$ tokens). GPU stall occurs **only** when transfer time $M_L$ exceeds overlapped prefill compute $M_C(p, s)$:

$$T_{\text{stall}} = \max\bigl(0,\; M_L(p, \text{tier}) - M_C(p, s)\bigr)$$

### 2.2 Tool-Conditioned Loading Budget $C^\star$
Given historical suffix histogram $D_{\text{tool}} = \{(s_i, w_i)\}$ for the active tool call, BraidKV finds the largest loading budget $C^\star$ satisfying:

$$\sum_{i:\, M_C(p, s_i) \ge C^\star} w_i \ge \rho \quad (\rho = 0.95)$$

- **Long-response tools** (`repo_grep_dump`, $s \sim 1600$): large $M_C(p, s) \implies$ generous $C^\star$, so prefix KV can be braided into **DRAM + SSD with 0 ms stall**, freeing HBM!
- **Short-response tools** (`shell_status_ack`, $s \sim 16$): tiny $M_C(p, s) \implies$ tight $C^\star$, so BraidKV prioritizes **HBM** residency even when recency-only LRU would evict them behind recent `repo_grep_dump` turns!

Run the executable verification:
```bash
python3 -m llmbench.kv_bandwidth_sched
python3 -m unittest discover -s tests -v
```
