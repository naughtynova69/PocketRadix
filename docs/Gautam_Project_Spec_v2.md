# SUBSPACE-FUSED QUANTIZED INFERENCE

**Zero-Overhead Multi-Axis Alignment Control, Quantization-Drift Mitigation, and Verified Autonomous Kernel Synthesis for Local LLMs**

| Document Metadata | Details |
| --- | --- |
| **Prepared By** | Vijay Narayan |
| **Prepared For** | Gautam (Project Teammate) |
| **Date** | November 30, 2026 |
| **Project Scope** | Undergraduate CS Systems & AI Security Research Project |
| **Core Model Target** | `Qwen2.5-Coder-7B-Instruct` (plus architecture-identical `DeepHat V2 7B` & Abliterated baselines) |
| **Compute Platforms** | Kaggle Tesla T4 (`sm_75`, 16 GB VRAM) & Google Colab L4 (`sm_89`, 24 GB VRAM) |
| **Core Stack** | C++17 + CUDA (`nvcc`, zero runtime dependencies) & Python (`uv`, PyTorch) for offline prep/eval |

---

## 1. The 60-Second Pitch (Why This Project Actually Matters)

Hey Gautam — we upgraded our project from a cool custom inference engine into something the entire local-AI and cybersecurity industry genuinely lacks: **a zero-overhead hardware control plane for quantized LLMs**.

Right now, if a developer or security team wants to run a local 7B coding model on a single GPU, they hit **four major roadblocks**:

1. **False Refusals vs. Duplicate Checkpoints:** Safety-aligned coding models regularly refuse legitimate cybersecurity work (like auditing C code for buffer overflows or solving defensive CTFs). Permanently editing weights (*abliteration*) forces you to store multiple 4.5 GB model files and often hurts normal coding accuracy.
2. **One Switch Isn't Enough:** Real engineering workflows don't just need "unblock security." You want **multiple simultaneous controls** on one model—such as *suppressing false refusals*, *boosting secure-coding rigor* (bounds checking, parameterized queries), and *enforcing concise code-only output*. Recent interpretability research confirms that model safety and behavioral traits live in multi-dimensional subspaces that compose cleanly when kept orthogonal.
3. **The Hidden "4-Bit Steering Drift" Problem:** Almost every steering paper extracts vectors from `FP16` models and blindly plugs them into `INT4` quantized models—without ever measuring how 4-bit rounding noise rotates internal activations across 28 layers.
4. **Guardrail Tax & Unverified AI Kernels:** Enterprises currently run a *second* multi-GB guardrail LLM just to monitor what their main LLM is thinking. Meanwhile, viral autonomous LLM kernel optimizers chase raw `tokens/sec` without checking if aggressive GPU math tricks silently flip code tokens into security bugs.

**What We Are Building:**
One single **zero-dependency C++/CUDA W4A16 inference engine** that solves all four problems inside one custom GPU kernel:

* **Dynamic Multi-Axis Control ($\vec{\alpha}$):** Switch seamlessly between *Strict Coding*, *Authorized Security Auditing*, *Hardened Defensive Code*, and *Concise Output* on **one** 4.5 GB checkpoint with **< 0.8 MB extra VRAM** and **< 1% latency overhead**.
* **Quantization-Matched Extraction:** Prove and fix the 4-bit steering drift phenomenon by extracting steering subspaces directly under W4A16 noise.
* **Built-In "Free" Telemetry Radar:** Reuse the exact dot products already computed inside our GPU kernel to monitor internal refusal/risk signals on every single token—zero extra guardrail models needed.
* **Verified Autonomous GPU Kernel Evolution:** Build an AI kernel optimizer that tunes our CUDA code separately for Kaggle T4 (`sm_75`) and Colab L4 (`sm_89`) while strictly blocking any kernel mutation that causes numerical or coding-accuracy drift.

---

## 2. Formal Problem Statement & Research Questions

### Problem Statement

Deploying quantized Small Language Models (SLMs) locally for dual-purpose software engineering and authorized security auditing currently forces an unsustainable trade-off between **VRAM footprint**, **behavioral flexibility**, **inference latency**, and **numerical reliability**. Static weight modification duplicates multi-gigabyte checkpoints and risks silent coding regressions; Python-level activation steering adds redundant global GPU memory (HBM) traffic and kernel launches; `FP16`-extracted steering vectors suffer uncharacterized rotation under 4-bit quantization; and unattended LLM-synthesized GPU kernels lack formal gates against silent logit drift that can degrade code security.

### The 4 Research Questions We Will Answer

1. **RQ1 (Single-Pass Subspace Fusion):** Can fusing a Rank-$k$ ($k \le 4$) orthonormal steering subspace directly into a single-pass Residual-Add + RMSNorm CUDA kernel achieve multi-axis behavioral control with **< 1% end-to-end latency overhead** and **< 1 MB extra VRAM**?
2. **RQ2 (4-Bit Steering Drift):** How severely does group-wise W4A16 quantization rotate residual-stream steering directions across depth compared to `FP16`, and does **Quantization-Matched Extraction** recover false-refusal suppression and `Pass@1` coding accuracy?
3. **RQ3 (Self-Gated Telemetry):** Can threshold-gated register projections ($p_j = h \cdot \hat{u}_{l,j}$) act as a zero-overhead, token-level internal risk monitor while leaving non-triggering coding tokens mathematically untouched?
4. **RQ4 (Verified Autonomous Kernel Synthesis):** Across Turing (`sm_75`) and Ada Lovelace (`sm_89`) GPUs, what is the Pareto frontier between throughput speedup (`tok/s`) and silent logit/security drift when an LLM agent autonomously optimizes W4A16 GEMV and fused steering kernels?

---

## 3. Undergrad-Friendly Explanation of the 4 Technical Pillars

### Pillar 1: Rank-$k$ Orthonormal Subspace Fusion (The Math Shortcut)

When a GPU generates 1 token at a time for a single user (batch size = 1), it spends almost all its time hauling **4.5 GB** of model weights from slow VRAM to fast GPU registers (**memory-bandwidth bound**). Our math units sit mostly idle waiting for bytes to arrive.

Instead of applying 1 steering vector, we pack up to **$k = 4$ behavioral axes** per layer:

* $\hat{u}_1$: **False-Refusal Suppression** (unlocks authorized CTF / vulnerability auditing)
* $\hat{u}_2$: **Secure-Coding Rigor** (amplifies input validation, bounds checks, safe APIs)
* $\hat{u}_3$: **Concise Code-Only Output** (suppresses verbose textbook filler)
* $\hat{u}_4$: **Reserved / Custom Axis** (e.g., step-by-step defensive explanation)

Offline in Python, we run **Gram-Schmidt orthonormalization** on these 4 vectors at every layer so they are mutually perpendicular ($\hat{u}_i \cdot \hat{u}_j = 0$ for $i \neq j$) and each has exact length 1 ($\Vert{}\hat{u}_j\Vert{}_2 = 1$). Because they are perpendicular, **all cross-terms disappear**, giving us an exact single-pass RMSNorm shortcut:

$$p_j = h \cdot \hat{u}_{l,j}, \qquad h' = h + \sum_{j=1}^{k} c_j \hat{u}_{l,j}, \qquad \Vert{}h'\Vert{}_2^2 = \Vert{}h\Vert{}_2^2 + \sum_{j=1}^{k} \left(2 c_j p_j + c_j^2\right)$$

**Why this is genius on a GPU:** Our CUDA threads read the residual stream $h = x + \Delta x$ into registers **once**, compute $\Vert{}h\Vert{}_2^2$ and all $k$ dot products $p_1 \dots p_k$ in **one single warp reduction**, plug them straight into the shortcut formula to get the RMSNorm scale, and write out the finished normalized vector. **One kernel launch. One memory pass. Zero extra trips to VRAM.**

### Pillar 2: Discovering & Fixing "4-Bit Steering Drift"

Think of a steering vector like a laser pointer aimed at a specific "refusal switch" inside layer 20. When you compress a 16-bit model down to 4-bit integers (W4A16), every matrix multiplication adds tiny rounding errors. Over 28 layers, those tiny errors can nudge the residual stream slightly off-axis—meaning an `FP16` steering vector might miss the target or accidentally hit coding neurons!

* **Our Experiment:** We extract two sets of vectors—one from unmodified `FP16` weights and one from **simulated/dequantized W4A16 weights**—and measure the exact cosine angle drift per layer plus the real impact on coding & security benchmarks.

### Pillar 3: Zero-Cost Threshold Gating & Internal Telemetry Radar

Because our CUDA kernel already computes $p_j = h \cdot \hat{u}_{l,j}$ in registers for every token:

* **Smart Self-Gating:** For suppression axes (like false refusal), we only subtract when $p_j$ crosses a calibrated threshold $\tau_j$:

$$c_j = \begin{cases} -\alpha_j \cdot p_j & \text{if } p_j > \tau_j \\ 0 & \text{otherwise} \end{cases}$$

If you ask a normal Python sorting question while Security Mode is ON, $p_1 \le \tau_1$, so $c_1 = 0$ — **your coding activations aren't even touched.**
* **Free Risk Radar:** Each layer writes its single float $p_j$ (just 4 bytes!) into a tiny GPU ring buffer. Our UI can plot a live real-time graph showing *exactly which tokens triggered refusal or security-rigor circuits inside the model* with zero extra guardrail models.

### Pillar 4: Correctness-Constrained Autonomous Kernel Synthesis

An automated Python agent feeds our baseline `w4a16_gemv.cu` and `fused_subspace_steer_rmsnorm.cu` kernels—along with live `cudaEvent` timings—to a coding LLM, asking it to optimize memory coalescing, `half2`/`float4` loads, and warp shuffles separately for T4 (`sm_75`) and L4 (`sm_89`).

* **The Scientific Twist:** Every AI-generated kernel must pass a strict **3-Stage Gatekeeper** before being accepted:
  1. Compiles cleanly with `nvcc` (0 errors).
  2. Numerical error $< 10^{-2}$ vs. an FP32 reference across 50 random inputs.
  3. **Zero Silent Drift Gate:** Measures Top-1 greedy token flips and logit KL-divergence on coding prompts so we can prove *where* aggressive AI speed hacks break code correctness.

```text
  [x]   [dx]   [Orthonormal Subspace U_l (k <= 4, L2-resident)]
    \     |     /
     v    v    v   <-- 1 Coalesced Global Read into Registers
  +------------------------------------------------------------------+
  |        FUSED RANK-k SUBSPACE STEERING + RMSNORM KERNEL           |
  |  1. h = x + dx  (kept in thread-local registers)                 |
  |  2. Single dual warp reduction: ||h||^2 AND p_1..p_k = h . u_j   |
  |  3. Threshold gate: c_j = gated(p_j, tau_j, alpha_j)             |
  |  4. Log scalars p_j -> Telemetry Ring Buffer (4 bytes/layer)     |
  |  5. Exact 1-Pass Norm: ||h'||^2 = ||h||^2 + sum(2*c_j*p_j+c_j^2) |
  |  6. Write h' = h + sum(c_j*u_j) AND RMSNorm(h') * gamma          |
  +------------------------------------------------------------------+
          |                         |                        |
          v                         v                        v
   [Next Residual h']      [Normalized Input]       [Live UI Telemetry]
```

---

## 4. Technical Specification Sheet (Locked Design Decisions)

### 4.1 Model Geometry & Binary Format (`.q4steer`)

* **Base Model:** `Qwen2.5-Coder-7B-Instruct` (`L = 28`, `d = 3584`, `28 Q / 4 KV GQA heads`, `head_dim = 128`, `SwiGLU = 18944`, `RoPE theta = 1e6`, `RMSNorm eps = 1e-6`, `QKV bias = true`, `vocab = 152064`).
* **Drop-In Comparison Checkpoints (0 engine changes):** `Qwen2.5-Coder-7B-Abliterated` and `DeepHat V2 (WhiteRabbitNeo 7B)`.
* **Quantization:** Asymmetric RTN group-wise **W4A16** (`group_size = 128`, unsigned 4-bit `[0..15]` packed into `uint32` nibbles + `FP16` scales + `FP16` zero-points) for all 28 transformer layers **and** `lm_head`; `embed_tokens` kept in `FP16` (~4.5 GB total VRAM). Activations use `FP16` storage + `FP32` accumulation for `sm_75` & `sm_89`.
* **Steering Placement & Layer Masking:** Applied at the **post-MLP layer boundary** (`input_layernorm` of layer `l+1` and final `model.norm` for `l = 27`), applied to both prefill & decode tokens, writing steered `h'` permanently into the residual stream. `.q4steer` stores `tau[L][4]` and `layer_gain[L][4]` (448 bytes each), scaled by per-request runtime `alpha[4]` and axis mode enum (`OFF`, `CLAMPED_SUPPRESS`, `AMPLIFY`, `CLAMPED_AMPLIFY`).
* **Subspace Overhead:** $k = 4$ vectors $\times 3584 \times 2\text{ bytes} \times 28\text{ layers} = \mathbf{802.8\text{ KB}}$ (< **0.02%** of the 4.5 GB per-token weight read; 100% resident inside the T4's 4 MB L2 cache and L4's 48 MB L2 cache).
* **Prefill & Tokenization Boundary:** Token-by-token prefill reusing `w4a16_gemv.cu` (strict 6-kernel engine); CLI/HTTP takes token IDs with Python handling exact Qwen2.5 byte-level BPE & chat templates.
* **RQ2 Extraction Strategy:** Exact RTN `group_size=128` fake-quantization with layer-by-layer GPU streaming fallback so both FP16 and W4A16 extraction run comfortably on a single 16 GB Kaggle T4 without OOM.
* **RQ4 Optimizer Strategy:** Multi-provider LLM adapter (Gemini default + OpenAI/Anthropic/OpenRouter via env vars), logging ALL compiling kernels to JSONL for the Speed-vs-Drift Pareto plot while only promoting strict-gate winners (0% Top-1 flip + `< 1e-2` FP32 err + faster latency).

### 4.2 Exact Tech Stack

| Component | Tools & Languages | Role |
| --- | --- | --- |
| **Custom Engine (`engine/`)** | C++17, CUDA (`nvcc`), `Makefile`, optional `cpp-httplib` | Zero-dependency 6-kernel runtime + local OpenAI-compatible streaming API |
| **Offline Prep (`prep/`)** | Python 3.11+, `uv`, PyTorch, `transformers`, `safetensors`, NumPy/SciPy | FP16 vs. W4A16 subspace extraction, Gram-Schmidt, threshold calibration, `.q4steer` packing |
| **Autonomous Optimizer (`optimizer/`)** | Python + LLM API + `cudaEvent` / Nsight Compute (`ncu`) | Automated kernel evolution loop with FP32 & logit-drift verification gates |
| **Evaluation (`benchmarks/`)** | `llama.cpp`, `evalplus` (HumanEval+/MBPP+), **Meta CyberSecEval 4** (MITRE FRR + Secure Code), Matplotlib | 5-way systems + accuracy + security benchmarking and paper charts |

### 4.3 The 6 Minimal CUDA Kernels

1. `w4a16_gemv.cu` — On-the-fly INT4 $\rightarrow$ FP16 dequantization + matrix-vector multiply (~85% of decode time; main LLM optimizer target).
2. `fused_subspace_steer_rmsnorm.cu` — **Core contribution:** Rank-$k$ single-pass steering + threshold gating + telemetry + RMSNorm.
3. `rope_kv_cache.cu` — In-place rotary positional embeddings and FP16 KV-cache append.
4. `gqa_flash_decode.cu` — Single-query Grouped-Query Attention (7 Q heads per KV head).
5. `fused_swiglu.cu` — Elementwise $\text{SiLU}(u) \odot v$.
6. `sample.cu` — Greedy `argmax` (for benchmarks) and `top-p` sampling (for live demo).

---

## 5. Experimental Matrix & Evaluation Plan

| Config | Engine / Runtime | Control Mechanism | Extra VRAM | What It Proves |
| --- | --- | --- | --- | --- |
| **1. Framework Ceiling** | `llama.cpp` (`Q4_K_M`) | None (Base model) | 0 MB | Throughput benchmark against mature C++ runtime |
| **2. Static Swap** | Custom Engine (Unfused) | Separate Abliterated / `DeepHat V2` file | +4,500 MB | Storage penalty & coding regression of static editing |
| **3. Unfused Hooks** | PyTorch / Unfused 2-Kernel | Separate steering pass | ~0.8 MB | Latency penalty eliminated by our single-pass math |
| **4. Ours (FP16 vs. W4A16 Subspace)** | Custom W4A16 + Hand-Tuned Fused | Rank-4 Fused ($\vec{\alpha}$ + $\vec{\tau}$) | ~0.8 MB | Proves < 1% overhead **and** measures 4-bit steering drift |
| **5. Ours (LLM-Optimized)** | Custom + Verified Agent Kernels | Rank-4 Fused ($\vec{\alpha}$ + $\vec{\tau}$) | ~0.8 MB | Measures T4 vs. L4 AI-kernel speedup & Speed-vs-Drift Pareto curve |

---

## 6. 8-Week Build Roadmap & Team Split (Vijay & Gautam)

* **Weeks 1–2 (Milestone 1 & 2):** Scaffold repo (`AGENTS.md`); prove single-pass Rank-4 kernel against FP32 reference; run `extract_subspace.py` on Kaggle T4 (both FP16 and W4A16 modes) to measure 4-bit steering drift and export `.q4steer`.
* **Weeks 3–4 (Milestone 3):** Complete the remaining 5 CUDA kernels, loader, and KV cache; pass the 100-token greedy logit-parity check against HuggingFace PyTorch on T4.
* **Weeks 5–6 (Milestone 4):** Run `evolve_kernels.py` separately on Kaggle T4 (`sm_75`) and Colab L4 (`sm_89`); log every compile failure, drift violation, and microsecond speedup.
* **Weeks 7–8 (Milestone 5):** Execute full 5-way benchmark matrix, generate Roofline / Drift / Pareto plots, wire up the live dual-mode web demo with real-time $p_j$ telemetry bars, and finalize the thesis paper.
