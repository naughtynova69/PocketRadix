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
1. **Zero-Barrier 128-bit `uint4` `x` Loads + 2–4 Output Rows per Warp:** Do NOT use `__shared__` memory barriers for `x` (48 MB L2 keeps `x` permanently hot!). Load 8 FP16 activations via a single `uint4` `__ldg` load and reuse `x` + `sum_x` across 2–4 rows per warp while issuing 4 independent coalesced `uint32` weight loads in flight.
2. **Zero-Point Factoring (`sum_x`) + IEEE-754 `0x64006400u` Magic-Bias Nibble Unpack:** Eliminate 8 `FSUB`s and 8 `I2F`s per `uint32` word while keeping strict FP32 `fmaf` accumulation (`max_abs_err < 1e-2`, 0% Top-1 flip rate).
3. **Higher SM Concurrency (58 SMs):** Use 4–8 warps/block (`128–256` threads) and `#pragma unroll 2` to saturate all 58 SMs cleanly with `0` register spills.

## Output Format
Return ONLY the complete, self-contained, drop-in `engine/kernels/w4a16_gemv.cu` file inside a single ````cuda` code block.
