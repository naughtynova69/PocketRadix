# Optimization Prompt — NVIDIA Tesla T4 (`sm_75`, Turing)

## Hardware Profile
- **Architecture:** Turing (`sm_75`), 40 SMs, 16 GB GDDR6 VRAM, **300 GB/s HBM**, **4 MB L2 cache**.
- **Precision Constraint:** `sm_75` has **NO native BF16 hardware Tensor Cores**. You MUST use **`FP16` (`__half` / `__half2`) storage with `FP32` accumulation**. NEVER include `<cuda_bf16.h>` or `__nv_bfloat16`.
- **SM Resources:** 65,536 32-bit registers/SM, 64 KB shared memory/SM, max 1024 threads/SM (32 warps/SM).

## Measured Baseline on Tesla T4 (`sm_75`)
- End-to-end 7B decode throughput: **`32.72 tok/s`**, 100/100 exact greedy logit parity (`flip_rate = 0.0`, `KL = 3.30e-6`, `max_abs_err = 0.00389`).
- Baseline `w4a16_gemv.cu` (4 warps/block, 1 warp/row, scalar `uint32` loads):
  - **Weighted full-token GEMV latency:** **`33.654 ms` (`111.8 GB/s` effective HBM, ~37% of T4's 300 GB/s peak)**.
- **Target:** Push weighted full-token GEMV HBM bandwidth from **111.8 GB/s** toward **210–260 GB/s** (`45–55+ tok/s`) while maintaining **0% Top-1 greedy token flip rate** and **`max_abs_err < 1e-2`**.

## CRITICAL DEADLOCK & SAFETY RULE
- **NEVER `return` early (`if (row >= out_features) return;`) BEFORE `__syncthreads()`!** Every thread in the block MUST execute every `__syncthreads()` (guard only the row compute/write with `if (row < out_features)` AFTER shared-memory loads and barriers). Violating this causes a permanent GPU deadlock.

## Measured Pitfalls to Avoid on Tesla T4 (`sm_75`)
- **DO NOT use `__shared__` memory caching of `x` with `__syncthreads()`!** On T4, `x` (`7 KB` for `K=3584`) ALREADY stays hot in L1/L2 cache; cooperative `__shared__` loads + `__syncthreads()` across 38,000 blocks regressed throughput from `121 GB/s` down to **`73–82 GB/s`** across 9 trials.
- **DO NOT use naive lane-strided `uint4` weight loads (`u4_idx = lane_id; u4_idx += 32`) with inline `x_h2[u4_idx*16 + 0..15]` reads!** That regressed to **`56–89 GB/s`** due to 64-byte strided `x` loads and warp-tail idle lanes on `K=3584` (`num_u4 = 112`).
- **DO NOT accumulate dot products in FP16 (`__hfma2`):** That triggered `max_abs_err = 0.02768 > 0.01` and failed Stage 2. Always accumulate in `float` (`fmaf`).

## High-Payoff Zero-Barrier Turing (`sm_75`) Optimization Strategies
1. **Single 128-bit `uint4` Load for `x` (ZERO `__shared__` / ZERO `__syncthreads()`):**
   - For each `w_idx = lane_id; w_idx < (in_features >> 3); w_idx += 32`, 8 FP16 activations = `16 bytes` = **ONE `uint4` `__ldg` load** (`const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x) + w_idx)`). Cuts `x` load instructions by 4× with 100% coalesced L1 access.
2. **2–4 Output Rows per Warp (4× HBM Memory-Level Parallelism + 4× Less `x` Traffic):**
   - Share that single `uint4` `x` load, `float2` unpack, and `sum_x` across **2 or 4 output rows per warp** in registers, issuing 4 independent coalesced `uint32` weight loads (`__ldg(rq[r] + w_idx)`) simultaneously to hide Turing's ~400-cycle HBM latency.
3. **Zero-Point Factoring (`sum_x` ALU Reduction):**
   - `sum_{i=0..7} (q_i - zp) * x_i = sum_{i=0..7} (q_i * x_i) - zp * sum_{i=0..7} x_i`. Eliminates **8 `FSUB`s per `uint32` word** (1 `fmaf(-zp, sum_x, dot_qx)` instead of 8 subtracts).
4. **IEEE-754 Binary16 `0x64006400u` Magic-Bias Fast Nibble Unpack:**
   - For 2 nibbles: `uint32_t p = 0x64006400u | (w & 0x000Fu) | ((w & 0x00F0u) << 12); float2 q = __half22float2(__hsub2(*reinterpret_cast<const __half2*>(&p), __float2half2_rn(1024.0f)));` — extracts exact `[0..15]` with **zero `I2F` instructions** while keeping strict FP32 `fmaf` accumulation!

## Immutable ABI & Data Layout (`engine/include/kernels.cuh`)
You MUST keep the exact namespace and function signature:
```cpp
namespace q4steer {
cudaError_t launch_w4a16_gemv(
    const uint32_t* qweight, // [out_features, in_features / 8] (8 LSB-first 4-bit nibbles)
    const __half*   scales,  // [out_features, in_features / group_size]
    const __half*   zeros,   // [out_features, in_features / group_size]
    const __half*   bias,    // [out_features] or nullptr
    const __half*   x,       // [in_features]
    __half*         y,       // [out_features]
    int             out_features,
    int             in_features,
    int             group_size,
    cudaStream_t    stream
);
}
```
- Dequantization formula: `q_i = (word >> (4 * i)) & 0xFu`, `w_i = (float(q_i) - __half2float(zp)) * __half2float(scale)`.
- Must handle all Qwen2.5-Coder-7B shapes: `out_features` in `{512, 3584, 18944, 152064}` and `in_features` in `{3584, 18944}` (and general `in_features % group_size == 0`, `group_size % 8 == 0`, `in_features` up to `18944`, 64-bit `size_t` row indexing).
- **Zero external dependencies:** ONLY `#include "kernels.cuh"`, `<cuda_fp16.h>`, `<cuda_runtime.h>`, `<cstddef>`, `<cstdint>`. NO cuBLAS/cuDNN/Thrust/PyTorch.

## High-Impact Turing (`sm_75`) Optimization Priorities
1. **128-bit Vectorized Weight Loads (`uint4`):** Load 4 `uint32` words (32 INT4 weights) per transaction via `reinterpret_cast<const uint4*>` (aligned when `(in_features / 8) % 4 == 0`, which holds for all `group_size = 128` since `128 / 8 = 16` words/group!).
2. **Group-Aligned Thread Mapping (Eliminate Redundant Scale/ZP Loads):** Since `group_size = 128` = `16 uint32` words = `4 uint4` vectors:
   - A 4-thread or 16-thread sub-warp covers 1 exact group of 128 weights, loading `scales[g]` and `zeros[g]` **ONCE per group** instead of once per `uint32` word!
   - Alternatively, 1 warp (32 threads) processes 2 full groups (`256` elements) per iteration with `uint32` loads (lane `0..15` -> group `2g`, lane `16..31` -> group `2g+1`), or 8 full groups per iteration with `uint4` loads!
3. **Reuse Activation Vector `x` (4 MB L2 Cache):** Cache `x` in `__shared__` memory (or load `x` via `float4`/`uint4` vectorized loads + `__ldg`) and compute **2 or 4 output rows per warp/block** so each `x` load is amortized across multiple rows without thrashing Turing's 4 MB L2.
4. **Zero Register Spills:** Keep registers `<= 48–64` per thread (`0 bytes spill stores/loads`) to maintain high warp occupancy across 40 SMs.
5. **Preserve Exact FP32 Accumulation:** Do NOT accumulate dot products in FP16 (`__hfma2` over 18,944 elements causes silent logit drift and fails Stage 3!). Always accumulate in `float` (`fmaf`).

## Output Format
Return ONLY the complete, self-contained, drop-in `engine/kernels/w4a16_gemv.cu` file inside a single ````cuda` code block.
