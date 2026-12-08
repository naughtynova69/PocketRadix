# Generalized Efficient & Controllable Inference for Local LLMs

**Prepared for:** College research submission
**Preliminary artifact:** Q4Steer (`q4steer`) — W4A16 CUDA engine, 47.31 tok/s on Tesla T4, 100/100 logit parity
**Date:** December 2026

---

## 1. What Q4Steer currently is (summary of existing work)

Q4Steer is a zero-dependency C++17/CUDA inference engine for 4-bit weight / 16-bit activation (W4A16) local LLM inference, with three contributions validated on a Tesla T4 (`sm_75`):

1. **Single-pass fused steering:** Rank-k orthonormal behavioral steering vectors are fused with residual-add + RMSNorm into one HBM pass using an exact algebraic norm identity (Gram–Schmidt orthonormality collapses all cross-terms). Result: multi-axis runtime behavioral control at **+0.82% end-to-end decode overhead** (2.39× kernel speedup vs. unfused).
2. **Quantization-matched steering extraction:** We measured that W4A16 quantization rotates FP16-extracted steering subspaces by **9.4°–12.5°** across 84 contrastive prompts; extracting subspaces directly from the quantized model eliminates this drift at < 0.02% storage cost.
3. **Verified autonomous kernel synthesis:** An LLM-driven CUDA kernel evolution loop gated by (i) clean compilation, (ii) FP32 numerical parity, (iii) 100-token greedy logit parity, and (iv) end-to-end throughput — improving decode from 32.54 → **47.31 tok/s (+45.4%)** while auto-rejecting numerically unsound candidates.

**Current limitation (the motivation for this proposal):** the engine is hard-wired to one architecture — `Qwen2.5-Coder-7B` geometry (28 layers, d=3584, 7:1 GQA, head_dim=128) is compile-time constants in `q4steer_format.h` / `kv_cache.h`, and the KV cache is a contiguous FP16 tensor (~56 KB/token → ~448 MiB at 8K context, 7 GiB at 128K). Running Llama 3, Gemma 3, DeepSeek, or MiniMax-class models requires a new engine build per model. Every published steering/quantization result is therefore single-model anecdote, not a general method.

---

## 2. Proposed Research Problem

### Title (pick one)

1. **Q5: A Model-Agnostic Inference Engine for Quantized, Steerable Local LLMs with Hybrid Linear-Attention KV Caching**
2. **One Engine, Most Models: Generalizing Fused Steering and Memory-Efficient KV Caches Across Heterogeneous Local LLM Architectures**
3. **Architecture-Portable W4A16 Inference with Quantization-Matched Steering and MiniMax-Style Hybrid KV Cache Compression**

### Problem statement

Local (on-device, single-GPU) LLM inference is fragmented along architecture lines: each family — dense GQA (Qwen, Llama), latent-compressed MLA (DeepSeek), hybrid linear/softmax attention (MiniMax-01/M1 lightning attention), sliding-window (Gemma) — demands its own kernels, cache layouts, and steering calibrations. Research techniques for efficient inference (quantization, activation steering, kernel auto-tuning) are validated on one model and one GPU, and do not transfer. We propose to build and evaluate a **single table-driven engine** that decouples model geometry from kernel code, and to extend the KV cache layer from a contiguous FP16 buffer to a **hybrid cache manager** that stores full KV only for softmax-attention layers and fixed-size recurrent state for linear-attention layers — reducing cache memory ~8× and enabling 100K+ token contexts on 16 GB GPUs.

### Research questions

- **RQ1 (Architecture portability):** Can a geometry-table-driven engine (dims, head counts, RoPE θ, norm ε, attention type per layer loaded at runtime from the model header rather than compiled in) run ≥ 4 heterogeneous model families at ≥ 90% of the throughput of their single-model hand-tuned counterparts?
- **RQ2 (Steering transfer under architecture change):** Does quantization-matched steering extraction generalize — i.e., do subspace angular drift and fusion overhead remain bounded (< 1% decode cost) across architectures with different depths, widths, GQA ratios, and norm placement?
- **RQ3 (Hybrid KV cache):** On hybrid linear/softmax architectures (MiniMax-style, e.g. 7 lightning-attention layers per 1 softmax layer), what is the measured KV memory reduction (target: ~56 KB → ~7 KB per token for a 7B-class model) and long-context throughput benefit versus a full-attention FP16 baseline, under INT8/INT4 cache quantization on top?
- **RQ4 (Verified autotuning across architectures):** Do the 4-stage verification gates (compile / FP32 parity / greedy logit parity / E2E throughput) remain sufficient to auto-tune kernels per architecture and per GPU (`sm_75` → `sm_89`) without numerical regressions?

### Method sketch

1. **Format v2:** move `model_cfg` from compile-time `Qwen25Coder7BConfig` constants to the runtime header (already serialized — currently only *validated* against hard-coded values); add per-layer attention-type tag (softmax | linear | sliding | MLA).
2. **Cache manager:** replace the contiguous FP16 `KVCache` struct with a per-layer allocator — paged full-KV for softmax layers, fixed-size state matrix for linear layers; optional INT8/INT4 KV quantization.
3. **Generalized kernels:** template `gqa_flash_decode` over head_dim/kv_heads; add linear-attention chunked scan and MLA absorbent-matmul paths.
4. **Evaluation:** same harness as Q4Steer (logit parity 100-token greedy, tok/s 3-trial, HumanEval+ dry-run) across Qwen2.5-7B, Llama-3.1-8B, Gemma-3 (sliding window), and a MiniMax-01-style hybrid checkpoint at 8K/32K/128K contexts.

### Expected contributions

- Evidence that fused steering is architecture-portable (not a Qwen artifact).
- First measurement of quantization-induced steering drift across model families.
- A hybrid KV cache manager enabling 100K+ contexts on 16 GB single GPUs with quantized weights + compressed cache.
- A reusable verification-gated kernel autotuning framework spanning `sm_75`/`sm_89`.

---

## 3. Ready-to-submit abstract (~260 words)

**One Engine, Most Models: Architecture-Portable Quantized Inference with Fused Steering and Hybrid KV Caching for Local LLMs**

Local deployment of large language models on consumer GPUs depends on weight quantization (W4A16), yet state-of-the-art efficiency techniques — activation steering for runtime behavioral control, quantization-matched calibration, and LLM-driven kernel auto-tuning — are validated on a single model architecture and do not transfer. We first present Q4Steer, a zero-dependency CUDA engine for Qwen2.5-Coder-7B that fuses rank-k orthonormal steering into a single RMSNorm kernel pass at +0.82% decode overhead, shows that 4-bit quantization rotates FP16-extracted steering subspaces by up to 12.5°, and uses a four-stage verification-gated autonomous kernel synthesizer to improve decode throughput by 45.4% (47.31 tok/s) while preserving 100/100 greedy logit parity. We then propose Q5, a generalization addressing Q4Steer's core limitation: model geometry hard-coded at compile time and a contiguous FP16 KV cache (~56 KB/token) that caps usable context at ~8K tokens on a 16 GB GPU. Q5 introduces (i) a table-driven engine architecture in which per-layer dimensions, GQA ratios, RoPE parameters, and attention type are loaded from a runtime header, (ii) a hybrid KV cache manager in the style of MiniMax-01/M1 lightning attention, storing full KV only for softmax-attention layers and fixed-size recurrent state for linear-attention layers (projected ~8× cache reduction, enabling 100K+ token contexts), and (iii) cross-architecture revalidation of steering drift, fusion overhead, and verified kernel auto-tuning across Qwen, Llama, Gemma, and hybrid linear-attention model families. We report the design, evaluation harness, and expected results on Tesla T4 and L4 GPUs.

---

## 4. KV-cache math (for your defense/viva)

Per-token KV bytes (FP16) = `num_softmax_layers × 2 (K+V) × kv_heads × head_dim × 2 bytes`.

| Configuration (7B-class) | Layers holding KV | Bytes/token | @ 32K ctx | @ 128K ctx |
| :--- | :---: | :---: | :---: | :---: |
| Qwen2.5-Coder-7B today (28 softmax, GQA 4×128) | 28 | 56 KB | 1.75 GiB | 7.0 GiB ❌ (16 GB card) |
| Same, INT8 KV | 28 | 28 KB | 875 MiB | 3.5 GiB |
| Same, INT4 KV | 28 | 14 KB | 437 MiB | 1.75 GiB |
| **Hybrid 7:1 (MiniMax-style: 4 softmax of 28)** | 4 | 8 KB | 250 MiB | 1.0 GiB ✅ |
| Hybrid 7:1 + INT4 KV | 4 | 2 KB | 62 MiB | 250 MiB |

(Linear-attention layers hold a fixed-size state matrix independent of sequence length — hence constant, not per-token, cost; per-token bytes above are for softmax layers only. The linear layers' fixed state is a few MB total for 7B-class dims.)

**MiniMax context, so you can speak to it:** MiniMax-01 (456B, Jan 2025) and MiniMax-M1 (456B/45.9B active, June 2025) interleave *lightning attention* (a linear-attention formulation with chunked-parallel scanning) with standard softmax attention at roughly a 7:1 ratio — full KV is kept only on the softmax layers, which is what shrinks the cache and lets them train/serve 1M-token contexts. M2 (Oct 2025) reverted to full attention for reasoning quality, which itself is useful evidence: hybrid cache is a *tunable* point on a quality-vs-memory frontier, not a free win — a good viva talking point.

---

## 5. Honest scope notes (examiners will ask)

- "Most models" ⇒ measurable claim: ≥ 4 families (dense GQA, sliding-window, hybrid linear/softmax, MLA) — don't promise *all* models.
- MoE (Qwen3-MoE, DeepSeek-V3, MiniMax) adds expert-layout loading; declare it out of scope for v1 or a stretch goal.
- BF16 activations: T4 (`sm_75`) lacks native BF16 — keep FP16 activations as today; note FP8 KV only on `sm_89`.
- The web demo and `gemini-3-flash-preview` autotuner are engineering garnish; the defensible science is drift measurement + fusion identity + gates.
