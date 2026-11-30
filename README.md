# Subspace-Fused Quantized Inference

[![C++17 / CUDA](https://img.shields.io/badge/Engine-C%2B%2B17%20%2F%20CUDA-76B900.svg)](#architecture)
[![GPU Targets](https://img.shields.io/badge/Arch-sm__75%20%7C%20sm__89-blue.svg)](#prerequisites)
[![Python 3.11+ (uv)](https://img.shields.io/badge/Tooling-Python%203.11%2B%20(uv)-3776AB.svg)](#quickstart)

**Zero-Overhead Multi-Axis Alignment Control, Quantization-Drift Mitigation, and Verified Autonomous Kernel Synthesis for Local LLMs.**

This repository implements a zero-dependency C++17/CUDA W4A16 inference engine and offline research toolkit for `Qwen2.5-Coder-7B-Instruct` (and architecture-identical checkpoints such as `Qwen2.5-Coder-7B-Abliterated` and `DeepHat V2 / WhiteRabbitNeo 7B`). It enables dynamic multi-axis behavioral steering—such as suppressing false refusals during authorized security auditing, amplifying secure-coding rigor, and enforcing concise code-only output—on a single ~4.51 GB quantized checkpoint without duplicate model files, unfused HBM overhead, uncharacterized 4-bit steering drift, or silent AI-kernel logit flips.

## Key Features

- **Zero-Dependency W4A16 CUDA Runtime**: Pure C++17 and `nvcc` (no PyTorch, LibTorch, cuBLAS, cuDNN, or Boost) targeting NVIDIA Tesla T4 (`sm_75`) and NVIDIA L4 (`sm_89`) with FP16 storage and FP32 accumulation.
- **Single-Pass Rank-$k$ ($k \le 4$) Steering + RMSNorm**: Fuses Gram-Schmidt orthonormal steering axes into Residual-Add + RMSNorm in a single global memory read (~802.8 KB extra VRAM, < 0.02% of the model footprint) using the exact single-pass norm identity:

  $$\Vert h' \Vert_2^2 = \Vert h \Vert_2^2 + \sum_{j=1}^{k} \left(2 c_j p_j + c_j^2\right), \qquad p_j = h \cdot \hat{u}_{l,j}$$

- **Threshold Gating & Built-In Telemetry**: Supports four per-axis control modes (`off`, `clamped_suppress`, `amplify`, `clamped_amplify`) that leave non-triggering tokens mathematically untouched while logging scalar projections $p_j$ (4 bytes/layer/token) to a lightweight GPU ring buffer.
- **Quantization-Matched Subspace Extraction (RQ2)**: Measures and mitigates 4-bit asymmetric RTN (`group_size = 128`) steering drift across all 28 layers using layer-by-layer GPU streaming (< 1.5 GB peak VRAM on a 16 GB T4).
- **Custom `.q4steer` Binary Format**: Single-file, 64-byte aligned format (`"Q4ST"`, v1, 256-byte header) packing W4A16 weights, FP16 scales/zero-points, orthonormal bases, calibrated thresholds $\tau$, and per-layer gains (~4.51 GB for Qwen2.5-Coder-7B).
- **Verified Autonomous Kernel Evolution (RQ4)**: Multi-provider LLM optimizer (`gemini`, `openai`, `openrouter`, `anthropic`, plus zero-API-key `builtin-mutations`) gated on `nvcc`/`ptxas`, 50-vector FP32 accuracy (`< 1e-2`), 100-token greedy logit parity (0% flip rate), and 1,000-iteration `cudaEvent` speedups.

> [!IMPORTANT]
> **Hard Architectural Invariants:** Everything under `engine/` MUST compile with only standard C++17 and `nvcc` (zero external runtime dependencies). Because Tesla T4 (`sm_75`) lacks native BF16 Tensor Cores, all activation math strictly uses `FP16` storage (`__half` / `__half2`) with `FP32` accumulation across both `sm_75` and `sm_89`.

## Architecture

```mermaid
flowchart LR
    subgraph Prep["Offline Prep (Python / uv)"]
        A["extract_subspace.py\n(FP16 & W4A16 RTN)"] --> B["export_q4steer.py\n(Gram-Schmidt + W4A16)"]
        B --> C[".q4steer Binary\n(~4.51 GB, 64B aligned)"]
    end

    subgraph Engine["Zero-Dependency C++17 / CUDA Engine (6 Kernels)"]
        D["w4a16_gemv.cu\n(INT4 -> FP16 GEMV)"] --> E["fused_subspace_steer_rmsnorm.cu\n(Rank-k Steer + Gate + RMSNorm)"]
        E --> F["rope_kv_cache.cu & gqa_flash_decode.cu\n(RoPE + 7:1 GQA Decode)"]
        F --> G["fused_swiglu.cu & sample.cu\n(SwiGLU + Argmax / Top-p)"]
    end

    subgraph Opt["Autonomous Kernel Synthesis (RQ4)"]
        H["evolve_kernels.py\n(LLM / Builtin Mutations)"] --> I["4-Stage Gatekeeper\n(nvcc -> FP32 -> Parity -> cudaEvent)"]
        I -->|"Verified winner"| D
    end

    C --> Engine
```

### The 6 Modular CUDA Kernels

| Kernel | Responsibility |
| --- | --- |
| `engine/kernels/w4a16_gemv.cu` | On-the-fly INT4 to FP16 dequantization + GEMV (~85% of decode time; primary optimizer target) |
| `engine/kernels/fused_subspace_steer_rmsnorm.cu` | Single-pass Rank-$k$ orthonormal steering, threshold gating, scalar telemetry, and RMSNorm |
| `engine/kernels/rope_kv_cache.cu` | In-place rotary positional embeddings (`theta = 1e6`) and FP16 KV-cache append |
| `engine/kernels/gqa_flash_decode.cu` | Single-query Grouped-Query Attention (28 Q heads / 4 KV heads, `head_dim = 128`) |
| `engine/kernels/fused_swiglu.cu` | Elementwise $\text{SiLU}(u) \odot v$ for the 18,944-dim MLP |
| `engine/kernels/sample.cu` | Greedy `argmax` (parity/eval) and `top-p` sampling |

### Repository Layout

```text
.
├── engine/         # Zero-dependency C++17/CUDA runtime, 6 kernels, Makefile, CPU/GPU tests
├── prep/           # Subspace extraction (RQ2), .q4steer exporter, fixtures, 100-token parity gate
├── optimizer/      # Verified autonomous CUDA kernel evolution harness (RQ4) & arch prompts
├── benchmarks/     # Systems/eval/plotting scripts (Milestone 5)
├── notebooks/      # One-click Kaggle T4 (sm_75) and Colab L4 (sm_89) runners
├── docs/           # Full project specification (Gautam_Project_Spec_v2.md)
└── results/        # Dry-run & experiment artifacts (drift reports, plots, evolution logs)
```

## Prerequisites

- **Local CPU Development**: Python 3.11+ and [`uv`](https://docs.astral.sh/uv/) (plus `g++` and `make` on Linux/WSL/macOS for C++17 CPU parity tests).
- **GPU Execution**: CUDA Toolkit (`nvcc`) and an NVIDIA GPU supporting `sm_75` (Tesla T4, 16 GB VRAM) or `sm_89` (NVIDIA L4, 24 GB VRAM).

> [!TIP]
> No local NVIDIA GPU? Use the one-click cloud notebooks in [`notebooks/kaggle_t4_runner.ipynb`](notebooks/kaggle_t4_runner.ipynb) (Kaggle Tesla T4, `sm_75`) or [`notebooks/colab_l4_runner.ipynb`](notebooks/colab_l4_runner.ipynb) (Google Colab L4, `sm_89`).

## Quickstart

### 1. Install Python Dependencies

```bash
# Base tooling (NumPy, SciPy, Matplotlib, fixtures, CPU tests)
uv sync

# Add GPU prep (PyTorch, Transformers, Safetensors) and/or LLM optimizer extras
uv sync --extra gpu --extra optimizer

# Optional evaluation suite (EvalPlus / datasets)
uv sync --extra eval
```

### 2. Local CPU Verification (No GPU Required)

```bash
# Generate deterministic FP32 fixtures and run Python unit tests
uv run python prep/generate_test_fixtures.py
uv run python prep/test_export_q4steer.py
uv run python prep/extract_subspace.py --dry-run-synthetic --out-dir results/subspace_dryrun

# Verify autonomous optimizer harness & CPU dry run
uv run python optimizer/test_evolve_kernels.py
uv run python optimizer/evolve_kernels.py --dry-run-cpu --out-dir results/evolve_dryrun

# Build and run pure C++17 CPU parity tests (Linux/WSL/macOS)
make -C engine test-cpu
```

### 3. Build & Test CUDA Engine on GPU

```bash
# Build for Tesla T4 (sm_75) or NVIDIA L4 (sm_89)
make -C engine ARCH=sm_75
# make -C engine ARCH=sm_89

# Cross-compile all targets for BOTH sm_75 and sm_89 with ptxas register stats
make -C engine verify-compile

# Run GPU FP32 numerical parity tests and cudaEvent micro-benchmarks
make -C engine test-gpu ARCH=sm_75
```

## Usage

### End-to-End GPU Pipeline

1. **Extract FP16 & W4A16 subspaces and measure 4-bit drift (RQ2):**

   ```bash
   uv run python prep/extract_subspace.py \
       --model Qwen/Qwen2.5-Coder-7B-Instruct \
       --prompts prep/contrastive_prompts.json \
       --mode both \
       --out-dir results/subspace
   ```

2. **Export the quantized `.q4steer` binary:**

   ```bash
   uv run python prep/export_q4steer.py \
       --model Qwen/Qwen2.5-Coder-7B-Instruct \
       --subspace results/subspace/subspace_w4a16.npz \
       --out model.q4steer
   ```

3. **Verify 100-token greedy logit parity against HuggingFace W4A16:**

   ```bash
   uv run python prep/verify_logit_parity.py \
       --model Qwen/Qwen2.5-Coder-7B-Instruct \
       --q4steer model.q4steer \
       --engine-bin engine/bin/sm_75/q4steer \
       --num-tokens 100 \
       --ref-cache hf_w4a16_ref.npz
   ```

### Inference CLI (`q4steer`)

The compiled engine accepts pre-tokenized prompt IDs and per-axis steering controls:

```bash
./engine/bin/sm_75/q4steer \
    --model model.q4steer \
    --prompt-tokens 151644,8948,198,2610,525,264,10950,17847,13,151645 \
    --max-new-tokens 64 \
    --alpha 1.0,0.5,0.0,0.0 \
    --mode suppress,amplify,off,off \
    --dump-telemetry telemetry.bin \
    --bench
```

| Option | Description | Default |
| --- | --- | --- |
| `--model <path.q4steer>` | Path to `.q4steer` model binary (required) | — |
| `--prompt-tokens <id0,id1,...>` | Comma-separated prompt token IDs (required) | — |
| `--max-new-tokens <N>` | Number of tokens to generate | `32` |
| `--alpha <a0,a1,a2,a3>` | Per-axis steering strength $\vec{\alpha}$ | `0,0,0,0` |
| `--mode <m0,m1,m2,m3>` | Per-axis mode: `0`/`off`, `1`/`suppress`, `2`/`amplify`, `3`/`clamped_amplify` | Header defaults |
| `--max-seq-len <N>` | KV-cache maximum sequence length | `8192` |
| `--dump-logits <path>` | Write FP32 logits `[vocab_size]` of the last prompt token | — |
| `--dump-telemetry <path>` | Write FP32 telemetry `[total_tokens, L, 4]` ring-buffer dump | — |
| `--bench` | Print prefill and decode throughput (`tok/s`) to `stderr` | Off |

### Autonomous Kernel Evolution (`optimizer/evolve_kernels.py`)

Run deterministic built-in mutations (no API key required) with the FP16-accumulation Pareto drift probe:

```bash
uv run python optimizer/evolve_kernels.py \
    --arch sm_75 \
    --provider builtin-mutations \
    --include-drift-probe \
    --q4steer model.q4steer \
    --ref-cache hf_w4a16_ref.npz \
    --parity-tokens 100 \
    --out-dir results/evolve_sm75 \
    --apply-best
```

To run live LLM-driven synthesis, export `GEMINI_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, or `ANTHROPIC_API_KEY` and pass `--provider auto --iterations 8`. Every candidate is logged to JSONL for Speed-vs-Drift Pareto analysis, while only candidates passing all four stages (`nvcc` 0 errors, FP32 `max_abs_err < 1e-2` over 50 random vectors, 0% Top-1 token flip rate, and strictly lower `cudaEvent` latency over 1,000 iterations) are promoted.

## Project Status & Documentation

| Milestone | Scope | Status |
| --- | --- | --- |
| **Milestone 1** | `.q4steer` format, deterministic fixtures, `fused_subspace_steer_rmsnorm.cu` + CPU/GPU parity | Implemented |
| **Milestone 2** | RQ2 FP16 vs. W4A16 subspace extraction (`prep/extract_subspace.py`) & `.q4steer` exporter | Implemented |
| **Milestone 3** | Full 6-kernel W4A16 runtime (`engine/src/model.cu`, `loader.cpp`, `q4steer` CLI) & 100-token parity gate | Implemented |
| **Milestone 4** | Verified autonomous kernel evolution harness (`optimizer/evolve_kernels.py`) for `sm_75` & `sm_89` | Implemented |
| **Milestone 5** | 5-way systems/security benchmarks, paper plots, and optional HTTP streaming server | In Progress |

> [!NOTE]
> `benchmarks/run_systems_bench.py`, `benchmarks/run_eval_suite.py`, `benchmarks/plot_results.py`, and `engine/src/server.cpp` are currently scaffolded for Milestone 5.

For the full research methodology, model geometry, and engineering invariants, see [`docs/Gautam_Project_Spec_v2.md`](docs/Gautam_Project_Spec_v2.md) and [`AGENTS.md`](AGENTS.md).
