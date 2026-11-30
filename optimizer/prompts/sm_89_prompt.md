# Optimization Prompt — NVIDIA L4 (`sm_89`, Ada Lovelace)

## Hardware Profile
- **Architecture:** Ada Lovelace (`sm_89`), 58 SMs, 24 GB GDDR6 VRAM, **300 GB/s HBM**, **48 MB L2 cache**.
- **Precision Constraint:** Keep **`FP16` (`__half` / `__half2`) storage with `FP32` accumulation** for exact cross-architecture parity with `sm_75`. NEVER include `<cuda_bf16.h>` or `__nv_bfloat16`.
- **L2 Advantage:** Ada Lovelace's massive **48 MB L2 cache** easily keeps activations `x`, KV cache, and all 28 steering subspaces permanently L2-resident.

## Target Objective on NVIDIA L4 (`sm_89`)
- Push weighted full-token GEMV HBM bandwidth toward the **260–285 GB/s** roofline (~90%+ of 300 GB/s peak) across all Qwen2.5-Coder-7B shapes (`512x3584`, `3584x3584`, `18944x3584`, `3584x18944`, `152064x3584`) while maintaining **0% Top-1 greedy token flip rate** and **`max_abs_err < 1e-2`**.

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
- **Zero external dependencies:** ONLY `#include "kernels.cuh"`, `<cuda_fp16.h>`, `<cuda_runtime.h>`, `<cstddef>`, `<cstdint>`. NO cuBLAS/cuDNN/Thrust/PyTorch.

## High-Impact Ada Lovelace (`sm_89`) Optimization Priorities
1. **128-bit Vectorized Weight Loads (`uint4`) + Cache Streaming:** Load 4 `uint32` words (32 INT4 weights) per transaction via `uint4` (`__ldg` or `ld.global.cs` streaming hint for weights so huge weight matrices do not evict hot activations or steering basis `U_l` from the 48 MB L2!).
2. **Higher SM Concurrency (58 SMs):** Use 16-thread half-warps or 8 warps/block (256 threads) so small `out_features = 512` (`k_proj`, `v_proj`) and `3584` (`q_proj`, `o_proj`, `down_proj`) saturate all 58 SMs cleanly.
3. **Group-Aligned Scale/ZP Reuse:** With `group_size = 128` (`16 uint32` words = `4 uint4` vectors), load `scales[g]` and `zeros[g]` once per 128-element group rather than per `uint32` word.
4. **Zero Register Spills & Strict FP32 Accumulation:** Keep `0 bytes spill stores/loads` and accumulate dot products in `float` (`fmaf`) to guarantee `max_abs_err < 1e-2` and 0% Top-1 greedy token flip rate.

## Output Format
Return ONLY the complete, self-contained, drop-in `engine/kernels/w4a16_gemv.cu` file inside a single ````cuda` code block.
