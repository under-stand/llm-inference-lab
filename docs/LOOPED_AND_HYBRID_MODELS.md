# Looped Transformer Parallel Decoding (`Floodgates`) & Hybrid `Gated DeltaNet` vs `ModernBERT`

This note documents the analytical models in `llmbench/looped_and_hybrid_models.py`, resolving two practical architecture-to-serving questions:

## 1. Looped Models + Floodgates (`arXiv:2610.40325` & `arXiv:2611.33896`)

1. **Positional Encoding & Loop Specialization (`arXiv:2610.40325`)**:
   - Sequence RoPE applies strictly along token index $t$ inside each loop's Q/K projection (never advancing token position across loop depth $k$).
   - Loop depth $k \in \{1, \dots, K\}$ is specialized via lightweight **per-loop LoRA adapters (`+1%–4%` params)**.
   - In **Parallel Loop Transformers (PLT)**, mixing shifted previous-token loop states $h_{t-1}^{(k-1)}$ with current-token embeddings $e_t$ requires **separate RMSNorm + gating** (`alpha * RMSNorm(e_t) + (1 - alpha) * RMSNorm(h_{t-1}^{(k-1)})`) to prevent multi-loop variance blow-up.
2. **Floodgates Parallel `[MASK]` Multi-Token Drafting (`arXiv:2611.33896`)**:
   - Appends $\gamma$ `[MASK]` tokens and runs **one** parallel shallow-loop ($k_d \ll K$) pass with an MTP LoRA adapter attending to the **verified $K$-loop deep prefix KV cache**, reducing draft loop passes from $\gamma \cdot k_d$ to $k_d$ before a single batched $K$-loop lossless verification pass.
   - **vLLM V1 / TRT-LLM landing requirement**: requires only (a) storing verified deep-loop KV blocks in `KVCacheManager` for cross-loop draft reads, and (b) switching active LoRA ID between shallow-draft ($k_d$) and full-verify ($K$) passes inside V1's existing `num_tokens_with_spec` unified scheduler.

## 2. `Olmicro` (80% Gated DeltaNet + 20% Full Attention) vs `Laya / ModernBERT` (2/3 Local + 1/3 Global)

- **`T <= 4K` single-pass classification / calibrated System-1 decisions**: `ModernBERT / Laya` wins — slightly lower total FLOPs at `1K–2K`, **full bidirectional context** (critical for document-level `LWAN` pooling without doubling scan direction), and `100%` native TensorRT `_gemm_mha_v2` FP8 fusion.
- **`T >= 16K–64K` streaming / multi-turn agentic context**: `Olmicro` wins — `~79.8%` lower persistent KV/state memory at `64K`, `O(1)` incremental recurrent updates on `80%` of layers, and NoPE length generalization without RoPE rescaling.
