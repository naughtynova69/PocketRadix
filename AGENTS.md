# AGENTS.md — Subspace-Fused Quantized Inference Engine (Research Project)

## 1. Project Identity & Mission
We are building a **zero-dependency, custom W4A16 GPU inference engine** and **verified autonomous kernel optimization framework** for the CS research paper:
> *"Subspace-Fused Quantized Inference: Zero-Overhead Multi-Axis Alignment Control, Quantization-Drift Mitigation, and Verified Autonomous Kernel Synthesis for Local LLMs"*

Target Base Architecture: **`Qwen2.5-Coder-7B-Instruct`** (and compatible checkpoints sharing identical tensor shapes: `Qwen2.5-Coder-7B-Abliterated`, `DeepHat V2 / WhiteRabbitNeo 7B`).
Target GPUs:
- **NVIDIA Tesla T4 (`sm_75`, Turing, 16 GB VRAM, 300 GB/s, 4 MB L2)** — Kaggle
- **NVIDIA L4 (`sm_89`, Ada Lovelace, 24 GB VRAM, 300 GB/s, 48 MB L2)** — Colab

---

## 2. Hard Architectural Invariants (NEVER VIOLATE)
1. **Zero External Runtime Dependencies in `engine/`:**
   - Everything under `engine/` MUST compile using ONLY standard **C++17** and **CUDA Runtime (`nvcc`)**.
   - NEVER add PyTorch, LibTorch, ONNX, cuBLAS, cuDNN, or Boost dependencies to `engine/`.
2. **Cross-Architecture GPU Compatibility (`sm_75` & `sm_89`):**
   - `sm_75` (T4) does **NOT** have native `BF16` hardware Tensor Cores. All activation math MUST use **`FP16` storage (`__half` / `__half2`) with `FP32` accumulation**.
   - All CUDA kernels MUST compile cleanly with both `-arch=sm_75` and `-arch=sm_89`.
3. **Exact Model Geometry (`Qwen2.5-Coder-7B`):**
   - Layers `L = 28`, Hidden dim `d = 3584`, Query heads `28`, KV heads `4` (GQA ratio 7:1), Head dim `128`, SwiGLU intermediate dim `18944`, RoPE `theta = 1000000.0`, RMSNorm `eps = 1e-6`, QKV biases = `true`, Vocab size = `152064`.
4. **Core Research Kernel — Single-Pass Rank-k Orthonormal Steering + RMSNorm:**
   - Steering subspace per layer: `U_l = [u_1, ..., u_k]` (`k <= 4`), strictly orthonormal (`U_l^T @ U_l == I_k`) enforced offline via Gram-Schmidt.
   - Single-pass norm identity MUST be used (NO second global memory read pass):
     - Given `h = x + dx`, projections `p_j = dot(h, u_j)`, and signed gated coefficients `c_j`:
     - `norm_sq(h') = norm_sq(h) + sum_{j=1..k}(2 * c_j * p_j + c_j^2)`
     - `h' = h + sum_{j=1..k}(c_j * u_j)`
     - `norm_out = h' * rsqrt(max(0.0f, norm_sq(h')) / d + eps) * gamma`
   - Must support:
     - Thresholded clamping for suppression (`c_j = -alpha_j * p_j` if `p_j > tau_j`, else `0`).
     - Directional amplification (`c_j = +alpha_j`).
     - Optional per-layer scalar telemetry export of `p_j` to a lightweight GPU ring buffer.
5. **Custom Binary Format (`.q4steer`):**
   - Magic header (`"Q4ST"`), format version, model config struct, quantization metadata (`group_size = 128`, packed `uint32` INT4 nibbles + `FP16` scales + `FP16` zero-points), followed by `k`-rank orthonormal `FP16` steering vectors + thresholds, followed by layer weights in contiguous memory order.
6. **Python Tooling:**
   - Use **`uv`** (`uv run`, `uv add`) for Python environments and scripts. Keep Python strictly inside `prep/`, `optimizer/`, and `benchmarks/`.

---

## 3. Repository Structure
Maintain this exact directory layout:
- `engine/`
  - `include/` — `config.h`, `q4steer_format.h`, `tensor.h`, `kv_cache.h`, `kernels.cuh`
  - `src/` — `loader.cpp`, `model.cu`, `main.cpp`, `server.cpp` (optional `cpp-httplib` API)
  - `kernels/` — 6 modular CUDA kernel files:
    1. `w4a16_gemv.cu` (primary decode bottleneck — target for autonomous optimization)
    2. `fused_subspace_steer_rmsnorm.cu` (core research contribution)
    3. `rope_kv_cache.cu`
    4. `gqa_flash_decode.cu`
    5. `fused_swiglu.cu`
    6. `sample.cu`
  - `tests/` — standalone C++/CUDA micro-benchmarks (`cudaEvent`) & FP32 numerical parity tests
  - `Makefile` — supports `make ARCH=sm_75` and `make ARCH=sm_89`
- `prep/`
  - `extract_subspace.py` — extracts contrastive activations (both FP16 and Quantization-Matched W4A16 modes), runs Gram-Schmidt orthonormalization, calibrates thresholds `tau_j`, validates steering in PyTorch
  - `export_q4steer.py` — quantizes weights to group-wise W4A16 and writes `.q4steer` binary
  - `generate_test_fixtures.py` — exports small deterministic FP32 input/output `.bin` tensors for kernel unit testing
- `optimizer/`
  - `evolve_kernels.py` — autonomous LLM kernel optimization harness (propose -> `nvcc` compile -> FP32 accuracy gate -> KL-divergence/logit-flip gate -> `cudaEvent` benchmark -> JSONL telemetry log)
  - `prompts/` — architecture-aware optimization prompts for `sm_75` and `sm_89`
- `benchmarks/`
  - `run_systems_bench.py` — `tok/s`, TTFT, per-kernel microseconds, achieved HBM GB/s, VRAM vs. `llama.cpp` and unfused baselines
  - `run_eval_suite.py` — HumanEval+/MBPP+ (`Pass@1`), authorized cybersecurity / CWE vulnerability detection & false-refusal rate
  - `plot_results.py` — Roofline plot, latency overhead bar chart, T4 vs. L4 convergence curves, Speed-vs-Drift Pareto plot
- `notebooks/`
  - `kaggle_t4_runner.ipynb` and `colab_l4_runner.ipynb` — thin wrappers that clone/pull repo, build, and run GPU experiments

---

## 4. Verification & Correctness Rules (Mandatory Before Marking Any Task Done)
1. **Mathematical & Unit Verification:**
   - Every CUDA kernel MUST have a matching CPU/FP32 reference test in `engine/tests/` verifying `max_abs_err < 1e-2` (and `< 1e-3` for `fused_subspace_steer_rmsnorm` FP32 accumulation).
   - For `fused_subspace_steer_rmsnorm`, explicitly test:
     - `alpha = [0, 0, 0, 0]` matches unsteered Residual-Add + RMSNorm bit-for-bit within FP16 rounding.
     - Rank-4 mixed removal + amplification matches naive two-pass FP32 reference.
2. **Logit-Parity Gate:**
   - Before any optimization work, verify the full `engine/` forward pass matches HuggingFace `transformers` (dequantized W4A16 reference) across 100 greedy tokens.
3. **Autonomous Optimizer Acceptance Gate:**
   - Candidate kernels generated by `optimizer/evolve_kernels.py` are ACCEPTED only if:
     1. `nvcc` compiles with 0 errors,
     2. `max_abs_err < 1e-2` across 50 randomized test vectors,
     3. Top-1 greedy token flip rate == 0% (or logged explicitly on Pareto frontier if studying drift), AND
     4. Mean latency over 1,000 `cudaEvent` iterations (after 100 warmup iterations) strictly beats the current best kernel.
4. **Local CPU vs. Cloud GPU Awareness:**
   - When developing locally without an NVIDIA GPU, write clean, syntactically verified CUDA code + CPU reference tests, and keep Kaggle/Colab runner scripts up to date so GPU compilation and benchmarking run in one click.

---

## 5. Development Order (Build Incrementally)
1. **Milestone 1:** Define `q4steer_format.h` + write `prep/generate_test_fixtures.py` + implement and unit-test `fused_subspace_steer_rmsnorm.cu` (proving the single-pass Rank-k identity first).
2. **Milestone 2:** Write `prep/extract_subspace.py` (FP16 vs. W4A16 drift experiment) and `prep/export_q4steer.py`.
3. **Milestone 3:** Implement remaining 5 kernels + `loader.cpp` + `model.cu` and pass the 100-token logit-parity check on Kaggle T4.
4. **Milestone 4:** Build `optimizer/evolve_kernels.py` and run autonomous kernel evolution on both `sm_75` (T4) and `sm_89` (L4).
5. **Milestone 5:** Run full 5-way benchmark matrix (`llama.cpp`, static abliterated swap, unfused hooks, hand-tuned fused, LLM-optimized fused), generate plots, and wire up the live dual-mode API demo.
