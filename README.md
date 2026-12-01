<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f172a,50:1e3a8a,100:06b6d4&height=210&section=header&text=Q4Steer%20%E2%80%A2%20Meteor&fontSize=52&fontColor=ffffff&fontAlignY=38&desc=Subspace-Fused%20Quantized%20Inference%20%7C%2047.31%20tok%2Fs%20on%20Tesla%20T4&descAlignY=62&descSize=16&animation=fadeIn" alt="Q4Steer Meteor Banner" width="100%" />

<table>
  <tr>
    <td align="center" width="164">
      <img src="assets/meteor_operator.png" width="136" height="136" alt="Meteor Systems Operator" />
      <br/>
      <code>METEOR // UNIT-04</code>
    </td>
    <td align="left">
      <h3>Zero-Overhead Multi-Axis Alignment Control, Quantization-Drift Mitigation &amp; Verified Autonomous Kernel Synthesis</h3>
      <p>
        <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=15&duration=2600&pause=1100&color=38BDF8&vCenter=true&width=640&height=32&lines=%3E+47.31+tok%2Fs+W4A16+Decode+on+Tesla+T4+(178.0+GB%2Fs+E2E);%3E+100%2F100+Exact+Greedy+Logit+Parity+(0.0%25+Flip+Rate);%3E+Single-Pass+Rank-3+Steering%3A+%2B0.82%25+Overhead+(2.39x+Faster);%3E+Zero+External+C%2B%2B%2FCUDA+Runtime+Dependencies" alt="Live Terminal Metrics" />
      </p>
      <p>
        A zero-dependency C++17/CUDA W4A16 inference engine and research toolkit for <code>Qwen2.5-Coder-7B-Instruct</code> (drop-in compatible with <code>Qwen2.5-Coder-7B-Abliterated</code> and <code>DeepHat V2 / WhiteRabbitNeo 7B</code>). Dynamically toggle false-refusal suppression, secure-coding rigor, and concise code-only output on a single <code>4.514 GiB</code> checkpoint with live Layer-24 telemetry.
      </p>
    </td>
  </tr>
</table>

<p>
  <a href="#verified-tesla-t4-benchmarks"><img src="https://img.shields.io/badge/Tesla%20T4-47.31%20tok%2Fs-10b981?style=for-the-badge&logo=nvidia&logoColor=white" alt="Tesla T4 47.31 tok/s" /></a>
  <a href="#verified-tesla-t4-benchmarks"><img src="https://img.shields.io/badge/Logit%20Parity-100%2F100%20(0%25%20Flip)-2563eb?style=for-the-badge" alt="100/100 Logit Parity" /></a>
  <a href="#verified-tesla-t4-benchmarks"><img src="https://img.shields.io/badge/Steer%20Overhead-%2B0.82%25%20(2.39x%20Faster)-06b6d4?style=for-the-badge" alt="+0.82% Steering Overhead" /></a>
  <a href="#architecture"><img src="https://img.shields.io/badge/Engine-Zero--Dep%20C%2B%2B17%20%2F%20CUDA-76b900?style=for-the-badge&logo=cplusplus&logoColor=white" alt="Zero-Dependency C++17 CUDA" /></a>
  <a href="#quickstart"><img src="https://img.shields.io/badge/Arch-sm__75%20%7C%20sm__89-6366f1?style=for-the-badge" alt="sm_75 and sm_89" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-f59e0b?style=for-the-badge" alt="Apache 2.0 License" /></a>
</p>

<p>
  <a href="#verified-tesla-t4-benchmarks"><b>Benchmarks</b></a> &bull;
  <a href="#why-q4steer"><b>Why Q4Steer</b></a> &bull;
  <a href="#architecture"><b>Architecture</b></a> &bull;
  <a href="#quickstart"><b>Quickstart</b></a> &bull;
  <a href="#live-dual-mode-server--telemetry-ui"><b>Live Demo</b></a> &bull;
  <a href="#usage-guide"><b>CLI &amp; Optimizer</b></a>
</p>

<p>
  <img src="https://skillicons.dev/icons?i=cpp,py,pytorch,linux,bash,git&theme=dark" alt="Tech Stack: C++, Python, PyTorch, Linux, Bash, Git" />
</p>

</div>

<img src="assets/live_divider.svg" width="100%" alt="" />

## Why Q4Steer?

Running a local 7B coding model for both everyday software engineering and authorized security auditing currently forces painful trade-offs. **Q4Steer** resolves all four bottlenecks inside a single 6-kernel CUDA runtime:

| Industry Bottleneck | What Fails Today | How Q4Steer Solves It |
| --- | --- | --- |
| **Static Abliteration Bloat** | Editing weights permanently forces duplicate ~4.5 GB checkpoints per mode and risks silent coding regressions. | **Single-Pass Rank-$k$ ($k \le 4$) Steering (RQ1):** Runtime $\vec{\alpha}$ switches modes on one `4.514 GiB` `.q4steer` file using **802.8 KB** extra VRAM (< 0.02% of model size). |
| **Unfused Hook & Guardrail Tax** | Python-level steering hooks add extra HBM passes; enterprise setups run a second multi-GB guardrail LLM. | **Fused Steering + Telemetry (RQ1 & RQ3):** One global read into registers runs **2.39× faster** than unfused 2-pass steering (`10.65 µs` vs `25.42 µs`/layer) while logging scalar $p_j$ telemetry for free. |
| **Hidden 4-Bit Steering Drift** | Steering vectors extracted in `FP16` rotate under 4-bit rounding noise across 28 layers. | **Quantization-Matched Extraction (RQ2):** `prep/extract_subspace.py` extracts Gram-Schmidt orthonormal bases directly under exact `group_size=128` asymmetric RTN W4A16 noise (< 1.5 GB peak VRAM). |
| **Unverified AI-Generated Kernels** | Autonomous LLM kernel optimizers chase `tok/s` without catching silent logit flips that break code security. | **4-Stage Verified Evolution (RQ4):** `optimizer/evolve_kernels.py` generated `llm_iter_01` (`46.15 tok/s` evo / `47.31 tok/s` 3-trial M5, promoted via E2E decode) while rejecting hallucinated (`err = 811.094`) and `FP16`-accum (`err = 0.0277`) drift probes. |

<img src="assets/live_divider.svg" width="100%" alt="" />

## Verified Tesla T4 Benchmarks

All measurements below were recorded on **NVIDIA Tesla T4 (`sm_75`, 16 GB VRAM, 300 GB/s peak HBM / ~240 GB/s practical STREAM ceiling)** running **`Qwen/Qwen2.5-Coder-7B-Instruct`** (`4.514 GiB` `.q4steer`, `~5.12 GB` peak VRAM, [`results/systems_bench_sm75.json`](results/systems_bench_sm75.json)):

<p align="center">
  <img src="assets/live_roofline_pulse.svg" width="100%" alt="Live Tesla T4 Roofline & Verification Dashboard" />
</p>

### Kernel Evolution & Gatekeeper Trace (`sm_75`)

| Variant / Candidate | Decode (`tok/s`) | Standalone GEMV (`ms` / `GB/s`) | E2E Weight BW | FP32 Max Err | Top-1 Flip | Gatekeeper Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `baseline_w4a16_m3` | 32.54 | `29.845 ms` / `126.0` | `122.4 GB/s` | `0.00389` | `0.0%` | Accepted (Baseline) |
| `hand_tuned_vec_x128_2rows` | 42.89 | `23.089 ms` / `162.9` | `161.3 GB/s` | `0.00389` | `0.0%` | Accepted (`1.32×` E2E) |
| **`llm_iter_01_uint4_4rows` (K=0, M5 3-trial)** | **47.31 ± 0.22** (`46.15` evo) | `22.179 ms` / `169.6` | **`178.0 GB/s`** | **`0.00389`** | **`0.0%`** | **Promoted via E2E Decode (`1.45×`)** |
| **`llm_iter_01_uint4_4rows` (K=3 Steered, M5)** | **46.92 ± 0.12** | `22.179 ms` / `169.6` | **`176.5 GB/s`** | **`0.00389`** | **`0.0%`** | **Active Steered (`+0.82%` cost)** |
| `pareto_probe_fp16_accum` | Not run (`S2` fail) | `32.800 ms` / `114.7` | — | `0.02768` | — | Rejected (`err > 1e-2`) |
| `llm_iter_10_hallucinated` | 7.11 | `141.745 ms` / `26.5` | — | `811.094` | `100.0%` | Rejected (Drift + Flip) |

### Publication Figures (300 DPI)

<table>
  <tr>
    <td align="center" width="50%">
      <img src="results/figures/fig1_roofline.png" alt="Tesla T4 Roofline and Throughput" width="100%" />
      <br/><sub><b>Fig 1.</b> Tesla T4 effective end-to-end HBM bandwidth &amp; 7B decode progression (32.54 → 47.31 tok/s).</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/figures/fig2_fusion_overhead.png" alt="Single-Pass Fusion Overhead" width="100%" />
      <br/><sub><b>Fig 2.</b> RQ1 single-pass Rank-4 steering + RMSNorm vs unfused 2-pass (2.39× speedup).</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="results/figures/fig3_evolution_convergence.png" alt="Autonomous Kernel Evolution Convergence" width="100%" />
      <br/><sub><b>Fig 3.</b> RQ4 verified autonomous kernel evolution convergence curve on <code>sm_75</code>.</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/figures/fig4_speed_vs_drift_pareto.png" alt="Speed vs Drift Pareto Frontier" width="100%" />
      <br/><sub><b>Fig 4.</b> Speed-vs-Drift Pareto frontier separating verified winners from rejected drift probes.</sub>
    </td>
  </tr>
</table>

<img src="assets/live_divider.svg" width="100%" alt="" />

## Architecture

```mermaid
flowchart LR
    subgraph Prep["Offline Prep (Python / uv)"]
        A["extract_subspace.py (FP16 & W4A16 RTN)"] --> B["export_q4steer.py (Gram-Schmidt + W4A16)"]
        B --> C[".q4steer Binary (4.514 GiB, 64B aligned)"]
    end

    subgraph Engine["Zero-Dependency C++17 / CUDA Engine (6 Kernels)"]
        D["w4a16_gemv.cu (47.31 tok/s)"] --> E["fused_subspace_steer_rmsnorm.cu (Rank-k + Telemetry)"]
        E --> F["rope_kv_cache.cu & gqa_flash_decode.cu"]
        F --> G["fused_swiglu.cu & sample.cu"]
        G --> H["q4steer CLI & q4steer_server HTTP/1.1"]
    end

    subgraph Opt["Autonomous Evolution (RQ4)"]
        I["evolve_kernels.py (LLM / Builtin Mutations)"] --> J["4-Stage Gatekeeper (nvcc, FP32, Parity, cudaEvent)"]
        J -->|"Verified winner"| D
    end

    C --> Engine
    H --> K["dual_mode_demo.py (Live Telemetry Web UI)"]
```

### Single-Pass Rank-$k$ Orthonormal Steering + RMSNorm

Offline modified Gram-Schmidt in `FP64` guarantees $U_l^T U_l = I_k$ ($k \le 4$) at every layer, eliminating all cross-terms so `fused_subspace_steer_rmsnorm.cu` computes steering, threshold gating, telemetry, and RMSNorm in **one global memory read**:

$$p_j = h \cdot \hat{u}_{l,j}, \qquad c_j = \begin{cases} -\alpha_j p_j & \text{if } p_j > \tau_j \text{ (clamped suppress)} \\ +\alpha_j & \text{if amplify} \\ 0 & \text{otherwise} \end{cases}$$

$$h' = h + \sum_{j=1}^{k} c_j \hat{u}_{l,j}, \qquad \Vert h' \Vert_2^2 = \Vert h \Vert_2^2 + \sum_{j=1}^{k} \left(2 c_j p_j + c_j^2\right)$$

<p align="center">
  <img src="assets/live_telemetry_hud.svg" width="100%" alt="Live Single-Pass Kernel Dataflow & Layer-24 Telemetry HUD" />
</p>

> [!IMPORTANT]
> **Hard Architectural Invariants:** Everything under `engine/` compiles using only standard **C++17** and **CUDA Runtime (`nvcc`)**—never PyTorch, LibTorch, cuBLAS, cuDNN, or Boost. Because Tesla T4 (`sm_75`) lacks native `BF16` Tensor Cores, all activation math strictly uses **`FP16` storage (`__half` / `__half2`) with `FP32` accumulation** across both `sm_75` and `sm_89`.

### The 6 Modular CUDA Kernels

| Kernel | Role & Key Optimizations |
| --- | --- |
| [`w4a16_gemv.cu`](engine/kernels/w4a16_gemv.cu) | `gemini-3-flash-preview` kernel (`47.31 ± 0.22 tok/s` 3-trial T4 / `46.15 tok/s` evo): 128-bit `uint4` weight loads (32 INT4/txn), 4 rows/warp, zero-point factoring $\sum (q - z)x = \sum qx - z\sum x$, `__launch_bounds__(128)`. |
| [`fused_subspace_steer_rmsnorm.cu`](engine/kernels/fused_subspace_steer_rmsnorm.cu) | **Core contribution:** Single-pass Rank-$k$ steering, threshold gating, scalar telemetry ring buffer, and RMSNorm (`2.39×` faster than unfused 2-pass). |
| [`rope_kv_cache.cu`](engine/kernels/rope_kv_cache.cu) | In-place Rotary Positional Embeddings (`theta = 1e6`) and FP16 KV-cache append. |
| [`gqa_flash_decode.cu`](engine/kernels/gqa_flash_decode.cu) | Single-query Grouped-Query Attention (28 Q heads / 4 KV heads, 7:1 GQA, `head_dim = 128`). |
| [`fused_swiglu.cu`](engine/kernels/fused_swiglu.cu) | Elementwise $\text{SiLU}(u) \odot v$ for the 18,944-dim MLP. |
| [`sample.cu`](engine/kernels/sample.cu) | Greedy `argmax` (parity & evaluation) and `top-p` sampling. |

<details>
<summary><b>Inspect <code>.q4steer</code> Version 1 Binary Layout &amp; Model Geometry</b></summary>

```text
  [0] Q4SteerHeader (256 B, magic "Q4ST", v1, little-endian)
  [1] Subspace tables: tau[L][4] (FP32) + layer_gain[L][4] (FP32)
  [2] Orthonormal basis U[L][rank_k][d] (FP16, 802.8 KB for L=28, k=4, d=3584)
  [3] embed_tokens[vocab][d] (FP16, untied)
  [4] Contiguous per-layer weights (L = 0..27):
        input_ln, post_attn_ln (FP16) + q/k/v/o/gate/up/down_proj (W4A16, group_size=128) + QKV biases (FP16)
  [5] final_norm_gamma[d] (FP16)
  [6] lm_head[vocab][d] (W4A16 asymmetric RTN, untied)
  ── All sections & W4A16 sub-arrays (qweight uint32, scales FP16, zeros FP16) are 64-byte aligned ──
```

- **Target Geometry (`Qwen2.5-Coder-7B-Instruct`)**: `L = 28`, `d = 3584`, `28 Q / 4 KV` heads, `head_dim = 128`, `SwiGLU = 18944`, `RoPE theta = 1e6`, `RMSNorm eps = 1e-6`, `QKV bias = true`, `vocab = 152064`.

</details>

<img src="assets/live_divider.svg" width="100%" alt="" />

## Quickstart

> [!TIP]
> **No local NVIDIA GPU?** Run every milestone end-to-end in one click with our cloud notebooks:
> - **Kaggle Tesla T4 (`sm_75`, 16 GB):** [`notebooks/kaggle_t4_runner.ipynb`](notebooks/kaggle_t4_runner.ipynb)
> - **Google Colab NVIDIA L4 (`sm_89`, 24 GB):** [`notebooks/colab_l4_runner.ipynb`](notebooks/colab_l4_runner.ipynb)

### 1. Install Python Dependencies (`uv`)

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# Base tooling (NumPy, SciPy, Matplotlib, fixtures, CPU tests, web demo)
uv sync

# Add GPU prep (PyTorch, Transformers, Safetensors) and LLM optimizer extras
uv sync --extra gpu --extra optimizer

# Optional evaluation suite (EvalPlus / datasets)
uv sync --extra eval
```

### 2. Local CPU Verification (Zero GPU Required)

```bash
# Deterministic fixtures, .q4steer format tests, and synthetic RQ2 drift dry run
uv run python prep/generate_test_fixtures.py
uv run python prep/test_export_q4steer.py
uv run python prep/extract_subspace.py --dry-run-synthetic --out-dir results/subspace_dryrun

# Autonomous kernel optimizer unit tests & CPU simulation
uv run python optimizer/test_evolve_kernels.py
uv run python optimizer/evolve_kernels.py --dry-run-cpu --out-dir results/evolve_dryrun

# Milestone 5 benchmark report, eval self-check, and 300-DPI paper figure regeneration
uv run python benchmarks/run_systems_bench.py --dry-run-cpu --out results/systems_bench_sm75.json
uv run python benchmarks/run_eval_suite.py --dry-run-cpu --out results/eval_suite_dryrun.json
uv run python benchmarks/plot_results.py --systems-json results/systems_bench_sm75.json --out-dir results/figures

# Pure C++17 CPU parity tests (Linux / WSL / macOS with g++ & make)
make -C engine test-cpu
```

### 3. Build & Test CUDA Engine on GPU

```bash
# Build q4steer CLI, q4steer_server, and tests for Tesla T4 (sm_75) or L4 (sm_89)
make -C engine ARCH=sm_75
# make -C engine ARCH=sm_89

# Cross-compile ALL targets for BOTH sm_75 and sm_89 with ptxas register telemetry
make -C engine verify-compile

# Run GPU FP32 numerical parity tests and cudaEvent micro-benchmarks
make -C engine test-gpu ARCH=sm_75
```

<img src="assets/live_divider.svg" width="100%" alt="" />

## Live Dual-Mode Server & Telemetry UI

Q4Steer ships a **zero-dependency POSIX TCP HTTP/1.1 JSON server** (`q4steer_server`) and a dark-mode interactive Web UI (`benchmarks/dual_mode_demo.py`) featuring live **Standard Safe Coding** ($\vec{\alpha} = 0$) vs. **Authorized Security Audit** ($\vec{\alpha} = [1.0, 0.5, 0.25, 0.0]$) toggles, per-axis sliders, and real-time Layer-24 projection telemetry bars ($p_j = h \cdot \hat{u}_{l,j}$).

```bash
# Option A: Preview the Web UI immediately on CPU (no GPU required)
uv run python benchmarks/dual_mode_demo.py --demo-mock --port 7860
# Open http://127.0.0.1:7860
```

```bash
# Option B: Connect the Web UI to the live CUDA inference server (Linux GPU host)
./engine/bin/sm_75/q4steer_server --model model.q4steer --port 8080
uv run python benchmarks/dual_mode_demo.py --backend-url http://127.0.0.1:8080 --port 7860
```

<details>
<summary><b>HTTP Server API Reference (<code>GET /health</code> &amp; <code>POST /v1/generate_ids</code>)</b></summary>

```bash
# Health check
curl http://127.0.0.1:8080/health
# -> {"status":"ok","num_layers":28,"rank_k":3}

# Steered token generation with peak-layer telemetry
curl -X POST http://127.0.0.1:8080/v1/generate_ids \
  -H "Content-Type: application/json" \
  -d '{"prompt_tokens":[151644,872,198,7985,151645,198,151644,77091,198],"max_new_tokens":64,"alpha":[1.0,0.5,0.25,0.0],"mode":[1,2,2,0]}'
# -> {"tokens":[...],"decode_tok_s":46.92,"telemetry_peak_layer":[2.84,1.92,1.15,0.0]}
```

</details>

<img src="assets/live_divider.svg" width="100%" alt="" />

## Usage Guide

### End-to-End GPU Pipeline

```bash
# 1. Extract FP16 & W4A16 subspaces and measure 4-bit steering drift (RQ2, < 1.5 GB VRAM)
uv run python prep/extract_subspace.py \
    --model Qwen/Qwen2.5-Coder-7B-Instruct \
    --prompts prep/contrastive_prompts.json \
    --mode both \
    --out-dir results/subspace

# 2. Export the quantized .q4steer binary (~4.514 GiB)
uv run python prep/export_q4steer.py \
    --model Qwen/Qwen2.5-Coder-7B-Instruct \
    --subspace results/subspace/subspace_w4a16.npz \
    --out model.q4steer

# 3. Verify 100-token greedy logit parity against HuggingFace W4A16
uv run python prep/verify_logit_parity.py \
    --model Qwen/Qwen2.5-Coder-7B-Instruct \
    --q4steer model.q4steer \
    --engine-bin engine/bin/sm_75/q4steer \
    --num-tokens 100 \
    --ref-cache hf_w4a16_ref.npz
```

### Inference CLI (`q4steer`)

```bash
./engine/bin/sm_75/q4steer \
    --model model.q4steer \
    --prompt-tokens 151644,8948,198,2610,525,264,10950,17847,13,151645 \
    --max-new-tokens 64 \
    --alpha 1.0,0.5,0.25,0.0 \
    --mode suppress,amplify,amplify,off \
    --dump-telemetry telemetry.bin \
    --bench
```

<details>
<summary><b>All <code>q4steer</code> CLI Options</b></summary>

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

</details>

### Verified Autonomous Kernel Evolution (`optimizer/evolve_kernels.py`)

```bash
# Deterministic built-in mutations (zero API key required) + FP16-accum Pareto drift probe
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

For live LLM synthesis, export `GEMINI_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, or `ANTHROPIC_API_KEY` and pass `--provider auto --iterations 8`. Every compiling candidate is logged to JSONL for Speed-vs-Drift Pareto plotting, while only strict-gate winners (`nvcc` 0 errors, FP32 `max_abs_err < 1e-2` across 50 random vectors, `0.0%` Top-1 flip rate, and strictly lower `cudaEvent` latency over 1,000 iterations) are promoted.

### Systems & Security Evaluation Suite

```bash
# Live GPU systems benchmark (unsteered K=0 vs steered K=3 + telemetry)
uv run python benchmarks/run_systems_bench.py \
    --arch sm_75 \
    --engine-bin engine/bin/sm_75/q4steer \
    --q4steer model.q4steer \
    --out results/systems_bench_sm75.json

# Coding Pass@1 & Authorized Security False-Refusal Rate (FRR) evaluation
uv run python benchmarks/run_eval_suite.py \
    --engine-bin engine/bin/sm_75/q4steer \
    --q4steer model.q4steer \
    --out results/eval_suite.json

# Regenerate all 4 publication figures (300 DPI)
uv run python benchmarks/plot_results.py \
    --systems-json results/systems_bench_sm75.json \
    --out-dir results/figures
```

<img src="assets/live_divider.svg" width="100%" alt="" />

## Repository Structure & Milestones

```text
.
├── assets/            # Live-animated SVG HUDs & Meteor tactical operator emblem
├── engine/
│   ├── include/       # config.h, q4steer_format.h, tensor.h, kv_cache.h, kernels.cuh, model.h
│   ├── kernels/       # 6 modular CUDA kernels (w4a16_gemv.cu @ 47.31 tok/s, fused_subspace_steer_rmsnorm.cu, ...)
│   ├── src/           # loader.cpp, model.cu, main.cpp (CLI), server.cpp (POSIX HTTP/1.1 server)
│   ├── tests/         # CPU & GPU FP32 parity suites + cudaEvent GEMV/fusion micro-benchmarks
│   └── Makefile       # sm_75 & sm_89 builds, verify-compile, test-cpu, test-gpu
├── prep/              # extract_subspace.py (RQ2), export_q4steer.py, verify_logit_parity.py, fixtures
├── optimizer/         # evolve_kernels.py (RQ4 4-stage verifier) + sm_75 / sm_89 architecture prompts
├── benchmarks/        # run_systems_bench.py, run_eval_suite.py, plot_results.py, dual_mode_demo.py
├── notebooks/         # kaggle_t4_runner.ipynb (sm_75) & colab_l4_runner.ipynb (sm_89)
├── results/           # systems_bench_sm75.json, figures/ (4x 300-DPI PNGs), subspace_dryrun/
└── docs/              # Full research specification (Gautam_Project_Spec_v2.md)
```

| Milestone | Scope & Key Deliverables | Status |
| --- | --- | --- |
| **Milestone 1** | `.q4steer` binary format, deterministic fixtures, single-pass `fused_subspace_steer_rmsnorm.cu` (2.39× speedup) | Completed |
| **Milestone 2** | RQ2 FP16 vs. W4A16 subspace extraction (`prep/extract_subspace.py`) & streaming `.q4steer` exporter | Completed |
| **Milestone 3** | Full 6-kernel W4A16 CUDA runtime (`q4steer` CLI) passing 100/100 greedy logit parity | Completed |
| **Milestone 4** | Verified autonomous kernel evolution (`optimizer/evolve_kernels.py`) yielding `llm_iter_01` (**47.31 tok/s** M5 / **46.15 tok/s** evo) on Tesla T4 | Completed |
| **Milestone 5** | Systems/security benchmarks, 4× 300-DPI paper figures, `q4steer_server` HTTP API & live telemetry Web UI | Completed |

For the complete research methodology, mathematical derivations, and engineering invariants, see [`docs/Gautam_Project_Spec_v2.md`](docs/Gautam_Project_Spec_v2.md) and [`AGENTS.md`](AGENTS.md).

<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:06b6d4,50:1e3a8a,100:0f172a&height=100&section=footer" alt="Footer Banner" width="100%" />
</div>
