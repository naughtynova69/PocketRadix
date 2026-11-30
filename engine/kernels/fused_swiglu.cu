#include "kernels.cuh"

#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace q4steer {

namespace {

constexpr int kBlockSize = 256;

__device__ __forceinline__ float silu_fp32(float g) {
    return g / (1.0f + expf(-g));
}

// ============================================================================
// Kernel 5: Fused SwiGLU Activation: out[i] = SiLU(gate[i]) * up[i]
// Vectorized __half2 fast path with odd-tail safety and FP32 math.
// ============================================================================
__global__ void fused_swiglu_half2_kernel(
    const __half* __restrict__ gate,
    const __half* __restrict__ up,
    __half*       __restrict__ out,
    int                        n
) {
    const int n_half2 = n >> 1;
    const int idx     = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n_half2) {
        const __half2* gate_h2 = reinterpret_cast<const __half2*>(gate);
        const __half2* up_h2   = reinterpret_cast<const __half2*>(up);
        __half2*       out_h2  = reinterpret_cast<__half2*>(out);

        const float2 g = __half22float2(gate_h2[idx]);
        const float2 u = __half22float2(up_h2[idx]);

        const float2 res = make_float2(
            silu_fp32(g.x) * u.x,
            silu_fp32(g.y) * u.y
        );
        out_h2[idx] = __float22half2_rn(res);
    } else if ((n & 1) != 0 && idx == n_half2) {
        const int last = n - 1;
        const float g  = __half2float(gate[last]);
        const float u  = __half2float(up[last]);
        out[last]      = __float2half(silu_fp32(g) * u);
    }
}

__global__ void fused_swiglu_scalar_kernel(
    const __half* __restrict__ gate,
    const __half* __restrict__ up,
    __half*       __restrict__ out,
    int                        n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float g = __half2float(gate[idx]);
        const float u = __half2float(up[idx]);
        out[idx]      = __float2half(silu_fp32(g) * u);
    }
}

} // namespace

cudaError_t launch_fused_swiglu(
    const __half* gate,
    const __half* up,
    __half*       out,
    int           n,
    cudaStream_t  stream
) {
    if (n < 0) {
        return cudaErrorInvalidValue;
    }
    if (n == 0) {
        return cudaSuccess;
    }
    if (gate == nullptr || up == nullptr || out == nullptr) {
        return cudaErrorInvalidValue;
    }

    const bool aligned_h2 =
        (((reinterpret_cast<uintptr_t>(gate) |
           reinterpret_cast<uintptr_t>(up) |
           reinterpret_cast<uintptr_t>(out)) & 3u) == 0u);

    if (aligned_h2) {
        const int total_items = (n >> 1) + (n & 1);
        const int grid        = (total_items + kBlockSize - 1) / kBlockSize;
        fused_swiglu_half2_kernel<<<grid, kBlockSize, 0, stream>>>(gate, up, out, n);
    } else {
        const int grid = (n + kBlockSize - 1) / kBlockSize;
        fused_swiglu_scalar_kernel<<<grid, kBlockSize, 0, stream>>>(gate, up, out, n);
    }

    return cudaGetLastError();
}

} // namespace q4steer
