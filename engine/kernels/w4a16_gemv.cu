#include "kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace q4steer {

namespace {

constexpr int kWarpSize      = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kBlockSize     = kWarpsPerBlock * kWarpSize; // 128 threads

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = kWarpSize >> 1; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

// ============================================================================
// Kernel 1: W4A16 Group-Wise Asymmetric Dequantizing GEMV (y = W * x + bias)
//
// Layout (from q4steer_format.h):
//   qweight: uint32_t[out_features][in_features / 8] (8 LSB-first 4-bit nibbles)
//   scales:  __half[out_features][in_features / group_size]
//   zeros:   __half[out_features][in_features / group_size]
//   bias:    __half[out_features] (optional, may be nullptr)
//   x:       __half[in_features]
//   y:       __half[out_features]
//
// Dequantization:
//   q_i = (word >> (4 * i)) & 0xFu   for i in 0..7
//   w_i = (float(q_i) - __half2float(zp)) * __half2float(scale)
//
// Mapping: 1 warp (32 threads) per output row, 4 warps/block (128 threads).
// Each warp issues coalesced 128-byte uint32 loads along in_features / 8,
// vectorized __half2 loads of x, FP32 accumulation, and warp shuffle reduction.
// ============================================================================
template <int kStaticGroupSize>
__global__ void w4a16_gemv_kernel(
    const uint32_t* __restrict__ qweight,
    const __half*   __restrict__ scales,
    const __half*   __restrict__ zeros,
    const __half*   __restrict__ bias,
    const __half*   __restrict__ x,
    __half*         __restrict__ y,
    int                          out_features,
    int                          in_features,
    int                          group_size
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row     = blockIdx.x * kWarpsPerBlock + warp_id;

    if (row >= out_features) {
        return;
    }

    const int num_words       = in_features >> 3; // in_features / 8
    const int words_per_group = (kStaticGroupSize > 0) ? (kStaticGroupSize >> 3) : (group_size >> 3);
    const int num_groups      = (kStaticGroupSize > 0) ? (in_features / kStaticGroupSize) : (in_features / group_size);

    const uint32_t* row_q = qweight + static_cast<size_t>(row) * static_cast<size_t>(num_words);
    const __half*   row_s = scales  + static_cast<size_t>(row) * static_cast<size_t>(num_groups);
    const __half*   row_z = zeros   + static_cast<size_t>(row) * static_cast<size_t>(num_groups);

    const __half2* x_h2 = reinterpret_cast<const __half2*>(x);

    float acc = 0.0f;

    for (int w_idx = lane_id; w_idx < num_words; w_idx += kWarpSize) {
        const uint32_t word = row_q[w_idx];

        const int group_idx = (kStaticGroupSize == 128)
                                  ? (w_idx >> 4)
                                  : (w_idx / words_per_group);

        const float scale = __half2float(row_s[group_idx]);
        const float zp    = __half2float(row_z[group_idx]);

        // 8 FP16 activations == 4 __half2 pairs
        const int h2_base = w_idx << 2;
        const float2 x01 = __half22float2(x_h2[h2_base + 0]);
        const float2 x23 = __half22float2(x_h2[h2_base + 1]);
        const float2 x45 = __half22float2(x_h2[h2_base + 2]);
        const float2 x67 = __half22float2(x_h2[h2_base + 3]);

        const float q0 = static_cast<float>((word >>  0) & 0xFu);
        const float q1 = static_cast<float>((word >>  4) & 0xFu);
        const float q2 = static_cast<float>((word >>  8) & 0xFu);
        const float q3 = static_cast<float>((word >> 12) & 0xFu);
        const float q4 = static_cast<float>((word >> 16) & 0xFu);
        const float q5 = static_cast<float>((word >> 20) & 0xFu);
        const float q6 = static_cast<float>((word >> 24) & 0xFu);
        const float q7 = static_cast<float>((word >> 28) & 0xFu);

        float dot8 = 0.0f;
        dot8 = fmaf(q0 - zp, x01.x, dot8);
        dot8 = fmaf(q1 - zp, x01.y, dot8);
        dot8 = fmaf(q2 - zp, x23.x, dot8);
        dot8 = fmaf(q3 - zp, x23.y, dot8);
        dot8 = fmaf(q4 - zp, x45.x, dot8);
        dot8 = fmaf(q5 - zp, x45.y, dot8);
        dot8 = fmaf(q6 - zp, x67.x, dot8);
        dot8 = fmaf(q7 - zp, x67.y, dot8);

        acc = fmaf(dot8, scale, acc);
    }

    acc = warp_reduce_sum(acc);

    if (lane_id == 0) {
        if (bias != nullptr) {
            acc += __half2float(bias[row]);
        }
        y[row] = __float2half(acc);
    }
}

} // namespace

cudaError_t launch_w4a16_gemv(
    const uint32_t* qweight,
    const __half*   scales,
    const __half*   zeros,
    const __half*   bias,
    const __half*   x,
    __half*         y,
    int             out_features,
    int             in_features,
    int             group_size,
    cudaStream_t    stream
) {
    if (out_features <= 0 || in_features <= 0 || group_size <= 0) {
        return cudaErrorInvalidValue;
    }
    if ((in_features & 7) != 0 || (group_size & 7) != 0 || (in_features % group_size) != 0) {
        return cudaErrorInvalidValue;
    }
    if (qweight == nullptr || scales == nullptr || zeros == nullptr || x == nullptr || y == nullptr) {
        return cudaErrorInvalidValue;
    }

    const int grid = (out_features + kWarpsPerBlock - 1) / kWarpsPerBlock;

    if (group_size == 128) {
        w4a16_gemv_kernel<128><<<grid, kBlockSize, 0, stream>>>(
            qweight, scales, zeros, bias, x, y, out_features, in_features, group_size
        );
    } else {
        w4a16_gemv_kernel<0><<<grid, kBlockSize, 0, stream>>>(
            qweight, scales, zeros, bias, x, y, out_features, in_features, group_size
        );
    }

    return cudaGetLastError();
}

} // namespace q4steer
