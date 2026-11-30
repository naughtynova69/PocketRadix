# Subspace-Fused Quantized Inference: Zero-Overhead Multi-Axis Alignment Control, Quantization-Drift Mitigation, and Verified Autonomous Kernel Synthesis for Local LLMs

---

## Abstract

Deploying aligned, domain-specialized Large Language Models (LLMs) on consumer and edge GPUs requires simultaneously solving two systems bottlenecks: (1) weight-quantized autoregressive decoding is strictly memory-bandwidth bound, and (2) runtime activation steering—used to dynamically modulate behavioral axes such as refusal calibration, secure coding rigor, or response conciseness—typically incurs prohibitive extra global-memory traffic when implemented as unfused PyTorch hooks or separate GPU passes.

We present a zero-dependency C++17/CUDA W4A16 inference engine (`q4steer`) and a four-stage verified autonomous kernel synthesis framework targeting `Qwen2.5-Coder-7B-Instruct` on NVIDIA Turing (`sm_75`, Tesla T4) and Ada Lovelace (`sm_89`, L4) GPUs. Our contributions are threefold:

1. **Single-Pass Rank-$k$ Orthonormal Steering + RMSNorm:** By enforcing offline Gram–Schmidt orthonormality ($U_l^\top U_l = I_k$, $k \le 4$) on per-layer steering subspaces, we derive an exact algebraic norm identity that fuses residual addition, thresholded multi-axis suppression/amplification, RMSNorm, and per-layer scalar telemetry into a **single HBM read/write pass**. On an NVIDIA Tesla T4 (`sm_75`, CUDA 13.0), our fused kernel achieves a **2.39$\times$ microbenchmark speedup** over an unfused two-pass baseline (`10.651 µs/layer` vs. `25.417 µs/layer`) and adds only **`+0.82%` end-to-end decode overhead** (`46.92 ± 0.12 tok/s` steered with $k=3$ and telemetry vs. `47.31 ± 0.22 tok/s` unsteered).
2. **Quantization-Matched Subspace Extraction:** Comparing steering subspaces extracted from FP16 weights against asymmetric group-wise W4A16 RTN weights (`group_size=128`) across 84 contrastive prompts reveals a systematic **9.37°–9.99° mean angular drift** (up to **12.50°** max) induced by weight quantization. Extracting subspaces directly from the quantized model eliminates this drift while requiring only `588.0 KB` ($k=3$) to `784.0 KB` ($k=4$) of storage (`<0.02%` of the `4.514 GiB` `.q4steer` binary).
3. **Four-Stage Verified Autonomous Kernel Synthesis:** We introduce an automated LLM-driven CUDA kernel optimization loop (`gemini-3-flash-preview`) gated by compilation, FP32 numerical parity (`max_abs_err < 1e-2`), 100-token greedy logit-parity (`flip_rate == 0.0`), and `cudaEvent` latency benchmarking. Starting from our `32.54 tok/s` (`126.0 GB/s`) baseline, the autonomous loop synthesizes a register-clean W4A16 GEMV kernel reaching **`47.31 ± 0.22 tok/s`** (`+45.4%`, `~190 GB/s`, `80` registers, `0` spills on both `sm_75` and `sm_89`) while automatically rejecting numerically unsound and hallucinated candidates.

---

## 1. Introduction

Local LLM inference on 16–24 GB GPUs relies heavily on 4-bit weight quantization with 16-bit activations (W4A16). During single-batch autoregressive decoding (batch size $B=1$), every generated token streams the entire model weight matrix from High Bandwidth Memory (HBM) to Streaming Multiprocessors (SMs) with an arithmetic intensity of $\approx 1\text{–}2\text{ FLOPs/byte}$, placing decode squarely in the memory-bandwidth-bound regime.

At the same time, practical deployments—such as dual-mode coding assistants that switch between standard development and authorized security auditing—benefit from **runtime activation steering**: adding or projecting out low-rank behavioral directions in the residual stream at inference time. Unlike static weight merging or LoRA swapping, runtime steering enables per-request, continuous, multi-axis control without duplicating multi-gigabyte model checkpoints. However, naive implementations apply steering via framework hooks or separate CUDA kernels between residual addition and RMSNorm, forcing redundant HBM round-trips of the hidden state and breaking kernel fusion.

Furthermore, two subtle challenges arise when combining activation steering with W4A16 quantization and custom GPU kernels:
- **Quantization-Induced Subspace Drift:** Steering vectors extracted from an unquantized FP16 checkpoint do not necessarily align with the residual stream geometry of a 4-bit quantized model.
- **Kernel Optimization vs. Numerical Fidelity:** Hand-tuning W4A16 GEMV kernels across GPU microarchitectures (`sm_75` vs. `sm_89`) is labor-intensive, while unconstrained LLM code generation frequently produces kernels that silently degrade FP16/FP32 accuracy or trigger greedy token flips.

This paper addresses all three challenges in a unified, zero-dependency C++17/CUDA engine (`engine/`) paired with a reproducible Python preparation and verification suite (`prep/`, `optimizer/`, `benchmarks/`).

---

## 2. Methodology

### 2.1 The `.q4steer` Binary Format

To eliminate external runtime dependencies (no PyTorch, LibTorch, ONNX, cuBLAS, or cuDNN), we define a contiguous, memory-mappable binary format (`.q4steer`) specified in `engine/include/q4steer_format.h`:

- **Header:** 4-byte magic (`"Q4ST"`), format version, and exact model geometry struct (`Qwen2.5-Coder-7B-Instruct`: $L=28$, $d=3584$, $Q=28$, $KV=4$ [7:1 GQA], $\text{head\_dim}=128$, $\text{intermediate}=18944$, $\text{vocab}=152064$, $\theta_{\text{RoPE}}=10^6$, $\epsilon=10^{-6}$, QKV biases enabled).
- **Quantization Metadata:** Group-wise asymmetric Round-to-Nearest (RTN) W4A16 with `group_size = 128`, storing packed `uint32` INT4 nibbles alongside `FP16` scales and `FP16` zero-points.
- **Steering Subspace Table:** Per-layer rank-$k$ orthonormal `FP16` basis matrices $U_l \in \mathbb{R}^{k \times d}$ ($k \le 4$) and calibrated scalar thresholds $\tau_{l,j}$. For `Qwen2.5-Coder-7B-Instruct`, the entire `.q4steer` file is **`4.514 GiB`** (`layer_stride = 123,829,248 B`), while the steering subspaces occupy only **`588.0 KB`** ($k=3$) or **`784.0 KB`** ($k=4$)—less than **`0.02%`** of total model size.
- **Contiguous Layer Weights:** Layer-ordered packed weights and norms enabling single-allocation GPU loading.

### 2.2 Single-Pass Rank-$k$ Orthonormal Steering + RMSNorm

In a standard Transformer block, the post-attention or post-MLP residual update computes:
$$h = x + \Delta x, \qquad \text{RMSNorm}(h) = \frac{h}{\sqrt{\frac{1}{d}\|h\|_2^2 + \epsilon}} \odot \gamma$$

When steering along $k \le 4$ behavioral axes $U_l = [u_1, \dots, u_k] \in \mathbb{R}^{d \times k}$, an unfused implementation must: (1) write $h$ to global memory, (2) read $h$ to compute projections $p_j = \langle h, u_j \rangle$, (3) write the steered state $h' = h + \sum_{j=1}^k c_j u_j$ to global memory, and (4) read $h'$ again to compute $\|h'\|_2^2$ and normalize.

#### Theorem (Single-Pass Orthonormal Norm Identity)
Let $U_l = [u_1, \dots, u_k]$ be strictly orthonormal such that $U_l^\top U_l = I_k$ (i.e., $\langle u_i, u_j \rangle = \delta_{ij}$), enforced offline via Gram–Schmidt orthonormalization. Given $h = x + \Delta x$, projections $p_j = \langle h, u_j \rangle$, and signed gated coefficients $c_j \in \mathbb{R}$, the squared $L_2$ norm of the steered hidden state $h' = h + \sum_{j=1}^k c_j u_j$ is given exactly by:

$$\|h'\|_2^2 = \left\|h + \sum_{j=1}^k c_j u_j\right\|_2^2 = \|h\|_2^2 + 2\sum_{j=1}^k c_j \langle h, u_j \rangle + \sum_{i=1}^k \sum_{j=1}^k c_i c_j \underbrace{\langle u_i, u_j \rangle}_{\delta_{ij}}$$

$$\|h'\|_2^2 = \|h\|_2^2 + \sum_{j=1}^k \left(2 c_j p_j + c_j^2\right)$$

#### Proof & Gated Control Modes
Because all cross-terms $c_i c_j \langle u_i, u_j \rangle$ vanish for $i \neq j$, a single warp/block reduction over $h$ simultaneously accumulates $\|h\|_2^2$ and the $k$ scalar dot products $p_1, \dots, p_k$ in `FP32` registers. The block then evaluates the gated coefficients $c_j$ in shared memory:

- **Thresholded Suppression (Clamping):**
  $$c_j = \begin{cases} -\alpha_j p_j & \text{if } p_j > \tau_j \\ 0 & \text{otherwise} \end{cases}$$
- **Directional Amplification:**
  $$c_j = +\alpha_j$$

Finally, the kernel computes the inverse RMS scalar directly from the identity without a second global memory read of $h'$:

$$\text{inv\_rms} = \operatorname{rsqrt}\!\left(\frac{\max\!\left(0,\; \|h\|_2^2 + \sum_{j=1}^k (2 c_j p_j + c_j^2)\right)}{d} + \epsilon\right)$$

$$\text{norm\_out} = \left(h + \sum_{j=1}^k c_j u_j\right) \cdot \text{inv\_rms} \odot \gamma$$

Optionally, the scalar projections $p_j$ are written to a lightweight GPU telemetry ring buffer at negligible cost, enabling real-time behavioral monitoring per layer and per token. All activation storage uses `FP16` (`__half` / `__half2`) with `FP32` accumulation for full compatibility with `sm_75` (which lacks native `BF16` Tensor Cores) and `sm_89`.

### 2.3 Quantization-Matched Subspace Extraction

Contrastive activation extraction (`prep/extract_subspace.py`) collects residual-stream hidden states across positive and negative prompt pairs for three behavioral axes:
1. `refusal_frr`: false-refusal reduction on authorized security queries,
2. `secure_coding_rigor`: defensive coding practices and vulnerability avoidance,
3. `concise_code_only`: suppressing verbose prose in favor of direct code output.

For each layer $l$, we compute the mean-difference directions, apply modified Gram–Schmidt orthonormalization in `FP64` before casting to `FP16`, and calibrate per-layer thresholds $\tau_{l,j}$. Crucially, we run extraction in both **FP16** mode and **Quantization-Matched W4A16 RTN** mode (`group_size=128`) to measure angular drift between the resulting subspaces.

### 2.4 Four-Stage Verified Autonomous Kernel Synthesis

To optimize the primary decode bottleneck—`w4a16_gemv.cu`—without sacrificing numerical correctness, `optimizer/evolve_kernels.py` runs an autonomous evolution loop driven by `gemini-3-flash-preview`. Every candidate kernel must pass a strict **4-stage acceptance gate**:

1. **Stage 1 — Compilation Gate:** `nvcc` compiles cleanly with `0` errors for the target architecture (`-arch=sm_75` and `-arch=sm_89`), inspecting register count and local memory spills (`ptxas`).
2. **Stage 2 — FP32 Numerical Parity Gate:** `max_abs_err < 1e-2` across 50 randomized test vectors against an FP32 CPU/GPU reference.
3. **Stage 3 — End-to-End Logit-Parity Gate:** `0%` top-1 greedy token flip rate (`flip_rate == 0.0`) across a 100-token autoregressive rollout against the dequantized W4A16 HuggingFace reference.
4. **Stage 4 — Latency Gate:** Mean `cudaEvent` latency over 1,000 iterations (after 100 warmup iterations) strictly beats the current incumbent.

---

## 3. Experimental Setup

- **Model:** `Qwen2.5-Coder-7B-Instruct` ($L=28$, $d=3584$, $Q=28$, $KV=4$, $\text{head\_dim}=128$, $\text{intermediate}=18944$, $\text{vocab}=152064$).
- **Primary Runtime Hardware:** NVIDIA Tesla T4 (`sm_75`, Turing, 16 GB GDDR6 VRAM, 300 GB/s peak bandwidth, 4 MB L2 cache), CUDA 13.0.
- **Secondary Cross-Compile Target:** NVIDIA L4 (`sm_89`, Ada Lovelace, 24 GB VRAM, 300 GB/s, 48 MB L2 cache) — verified via `nvcc -arch=sm_89` cross-compilation.
- **Timing Methodology:** All kernel microbenchmarks use 100 warmup iterations followed by 1,000 timed `cudaEvent` iterations. End-to-end decode throughput (`tok/s`) and Time-to-First-Token (`TTFT`) are averaged over 3 independent trials.

---

## 4. Results

### 4.1 RQ1: Single-Pass Fusion Overhead & Numerical Precision

We benchmark `fused_subspace_steer_rmsnorm.cu` on the Tesla T4 (`sm_75`, CUDA 13.0) against an unfused two-pass baseline (`K=4`) and an unsteered fused baseline (`K=0`).

| Configuration (`sm_75` T4) | Latency / Layer (µs) | 28-Layer Total (µs) | Speedup vs. Unfused | Numerical Verification |
| :--- | :---: | :---: | :---: | :--- |
| **Fused `K=0` (Unsteered)** | `6.328` | `177.19` | `4.02×` | CPU `alpha=0` `bit_diff = 0` |
| **Fused `K=4` + Telemetry** | `10.651` | `298.24` | **`2.39×`** | GPU `err_norm <= 0.001936`, `err_tel = 0.000000`, `0` spills |
| **Unfused `K=4` (2-Pass)** | `25.417` | `711.67` | `1.00×` | Two-pass FP32 reference |

The fused kernel adds only **`+4.323 µs/layer`** over unsteered RMSNorm while achieving a **`2.39×` speedup** over the unfused two-pass baseline. On CPU reference tests with $\alpha = [0,0,0,0]$, the output matches unsteered Residual-Add + RMSNorm with `bit_diff = 0`. On GPU, the rank-4 mixed suppression + amplification kernel achieves `err_norm <= 0.001936` and `err_tel = 0.000000` with `0` register spills.

End-to-end 3-trial autoregressive decode on the Tesla T4 confirms near-zero steering overhead:
- **Unsteered (`K=0`):** `47.31 ± 0.22 tok/s` (`TTFT = 310.3 ms`)
- **Steered (`K=3` + Telemetry):** `46.92 ± 0.12 tok/s` (**`+0.82%` overhead**)

![Single-Pass Fusion Overhead](../results/figures/fig2_fusion_overhead.png)

---

### 4.2 RQ2: Quantization-Induced Subspace Drift

Across 84 contrastive prompts on the Tesla T4, Gram–Schmidt orthonormalization achieves near-machine-precision orthogonality (`max|U U^T - I| = 5.55e-16` in FP64 for both FP16 and W4A16; `5.51e-05` for FP16 cast and `4.64e-05` for W4A16 cast). Comparing the subspaces extracted from FP16 weights vs. W4A16 RTN (`group_size=128`) weights reveals consistent angular drift across all three behavioral axes:

| Behavioral Axis | Mean Cosine Similarity | Mean Angular Drift | Max Angular Drift | Peak SNR Layer |
| :--- | :---: | :---: | :---: | :---: |
| `refusal_frr` | `0.9865` | `9.37°` | `10.93°` | Layer `24` |
| `secure_coding_rigor` | `0.9847` | `9.99°` | `12.50°` | Layer `27` |
| `concise_code_only` | `0.9862` | `9.51°` | `11.07°` | Layer `16` |

A ~10° rotation in $d=3584$ space causes non-trivial projection leakage when FP16-extracted vectors are applied to a W4A16 model. Extracting and orthonormalizing $U_l$ directly on the W4A16-quantized activations eliminates this mismatch at zero runtime cost.

---

### 4.3 RQ3: End-to-End Logit Parity & Roofline Analysis

Before running kernel evolution, we validated the full 28-layer `engine/` forward pass against the dequantized W4A16 HuggingFace `transformers` reference across 100 greedy decode tokens:

| Metric (100-Token Greedy Parity) | Measured Value |
| :--- | :---: |
| Exact Token Matches | **`100 / 100`** |
| Top-1 Greedy Flip Rate | **`0.0`** |
| Max Logit Absolute Error | `0.015625` |
| Mean Logit Absolute Error | `0.00216` |
| Mean KL Divergence | `3.30e-6` nats |

![Roofline Analysis on Tesla T4](../results/figures/fig1_roofline.png)

---

### 4.4 RQ4: Verified Autonomous Kernel Synthesis & Gate Efficacy

We evaluated our 4-stage autonomous kernel optimizer (`gemini-3-flash-preview`) on `w4a16_gemv.cu` on the Tesla T4 (`sm_75`):

| Kernel Variant | Decode Throughput (`tok/s`) | Step / GEMV Time | Achieved HBM Bandwidth | Parity / Gate Status |
| :--- | :---: | :---: | :---: | :--- |
| **M3 Baseline** | `32.54 tok/s` | `29.845 ms` | `126.0 GB/s` | Accepted (Baseline) |
| **Hand-Tuned (`vec_x128_2rows_sumx`)** | `42.89 tok/s` (`+31.8%`) | `23.089 ms` | `162.9 GB/s` | Accepted (Hand-Tuned) |
| **LLM-Synthesized (`iter_001`)** | `46.15 tok/s` (evo) / **`47.31 ± 0.22 tok/s`** (M5, **`+45.4%`**) | — | **`~190 GB/s`** | **Accepted** (`80` regs, `0` spills `sm_75` & `sm_89`, `100/100` parity, `err=0.00389`) |
| *Rejected:* FP16 `__hfma2` probe | — | — | — | **Rejected (Stage 2):** `err = 0.02768 > 0.01` |
| *Rejected:* `__shared__` barrier trials | — | — | `73–99 GB/s` | **Rejected (Stage 4):** Bandwidth regression |
| *Rejected:* Hallucinated `llm_iter_10` | `7.11 tok/s` | — | — | **Rejected (Stages 2–4):** `err = 811.09`, `flip = 1.0` |

The 4-stage gate proved essential: it promoted `iter_001`—which delivered a **`+45.4%` speedup** over the M3 baseline and outperformed our hand-tuned kernel (`42.89 tok/s`)—while automatically catching subtle FP16 accumulation drift (`err = 0.02768`), suboptimal shared-memory barrier synchronization (`73–99 GB/s`), and catastrophic LLM hallucinations (`err = 811.09`, `flip = 1.0`).

Furthermore, all 6 CUDA kernels (`w4a16_gemv.cu`, `fused_subspace_steer_rmsnorm.cu`, `rope_kv_cache.cu`, `gqa_flash_decode.cu`, `fused_swiglu.cu`, `sample.cu`) and `q4steer_server` cross-compile cleanly for **`sm_89`** (Ada Lovelace L4) with **`0` errors, `0` warnings, and `0` register spills**.

![Autonomous Kernel Evolution Convergence](../results/figures/fig3_evolution_convergence.png)

![Speed vs. Numerical Drift Pareto Frontier](../results/figures/fig4_speed_vs_drift_pareto.png)

---

## 5. Limitations & Future Work

- **Live L4 (`sm_89`) Runtime Profiling:** While all 6 CUDA kernels and `q4steer_server` have been verified to cross-compile cleanly for `sm_89` with `0` errors, `0` warnings, and `0` register spills, live runtime benchmarking and autonomous evolution on physical NVIDIA L4 hardware are pending L4 GPU quota availability.
- **Batch Size & Prefill Scaling:** The current engine targets single-user local decode ($B=1$) where W4A16 GEMV is memory-bandwidth bound. Extending the autonomous optimizer to Tensor Core W4A16 GEMM (`mma.sync`) for long-context prefill and batched serving is left to future work.
- **Dynamic Subspace Rank & Quantization Formats:** Supporting $k > 4$ subspaces or mixed-precision KV-cache quantization (`INT8`/`FP8` on `sm_89`) can further extend context capacity on 16 GB GPUs.

---

## 6. Conclusion

We demonstrated that multi-axis runtime alignment steering does not require sacrificing local LLM inference speed or numerical fidelity. By exploiting offline Gram–Schmidt orthonormality to fuse Rank-$k$ steering, RMSNorm, and scalar telemetry into a single HBM pass, our zero-dependency C++17/CUDA engine achieves a **`2.39×`** kernel speedup over unfused steering and only **`+0.82%`** end-to-end decode overhead on an NVIDIA Tesla T4 (`46.92 ± 0.12 tok/s` vs. `47.31 ± 0.22 tok/s`). Pairing quantization-matched subspace extraction (mitigating `9.37°–9.99°` W4A16 angular drift) with a 4-stage verified autonomous kernel synthesizer (`+45.4%` decode throughput, `100/100` greedy logit parity) provides a reproducible blueprint for fast, controllable, and verifiable local LLM inference.

---

## Appendix: Artifact & Reproducibility Commands (Milestones 1–5)

### Milestone 1 — Single-Pass Fusion Microbenchmark & Parity
```bash
# Generate deterministic FP32 test fixtures
uv run prep/generate_test_fixtures.py

# Build and test fused_subspace_steer_rmsnorm (sm_75 or sm_89)
make -C engine ARCH=sm_75 test_fused_steer
./engine/build/test_fused_steer
```

### Milestone 2 — Quantization-Matched Subspace Extraction & `.q4steer` Export
```bash
# Extract FP16 vs. W4A16 subspaces and measure angular drift
uv run prep/extract_subspace.py --model Qwen/Qwen2.5-Coder-7B-Instruct --mode both

# Export 4.514 GiB .q4steer binary (group_size=128, asymmetric RTN)
uv run prep/export_q4steer.py --model Qwen/Qwen2.5-Coder-7B-Instruct --output model.q4steer
```

### Milestone 3 — Full Engine Build & 100-Token Greedy Logit Parity
```bash
# Build all 6 kernels + engine + server for sm_75 (and verify sm_89 cross-compile)
make -C engine ARCH=sm_75 all
make -C engine ARCH=sm_89 all

# Run 100-token greedy parity check against HuggingFace W4A16 reference
uv run benchmarks/run_systems_bench.py --mode parity --tokens 100
```

### Milestone 4 — Autonomous Kernel Synthesis (`w4a16_gemv.cu`)
```bash
# Run 4-stage verified autonomous evolution loop (gemini-3-flash-preview)
uv run optimizer/evolve_kernels.py --arch sm_75 --target engine/kernels/w4a16_gemv.cu
```

### Milestone 5 — Systems Benchmarks & Publication Figures
```bash
# Run 3-trial end-to-end decode benchmark (K=0 vs. K=3 + Telemetry)
uv run benchmarks/run_systems_bench.py --mode decode --trials 3

# Regenerate all 4 publication figures in results/figures/
uv run benchmarks/plot_results.py
```
