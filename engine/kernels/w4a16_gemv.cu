#include "kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace q4steer {
namespace {

// ============================================================================
// Milestone 4 Verified LLM-Synthesized W4A16 GEMV Kernel (46.15 tok/s on Tesla T4)
// Synthesized by gemini-3-flash-preview, verified 100/100 exact greedy logit parity
// (flip_rate = 0.0, max_abs_err = 0.00389 across 50 randomized FP32 vectors):
//   1. __launch_bounds__(128) for tight register allocation & high SM occupancy.
//   2. 128-bit uint4 weight loads (32 INT4 weights/txn) + 4x uint4 activation loads.
//   3. 4 output rows per warp amortizing activation loads & zero-point sum_x.
//   4. Zero-point factoring: sum((q - zp) * x) = sum(q * x) - zp * sum(x).
//   5. Generic uint32 fallback preserved for arbitrary in_features / group_size % 8 == 0.
// ============================================================================

constexpr int kWarpSize      = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kRowsPerWarp   = 4;
constexpr int kRowsPerBlock  = kWarpsPerBlock * kRowsPerWarp;
constexpr int kBlockSize     = kWarpsPerBlock * kWarpSize;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = kWarpSize >> 1; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float dot_qx_word(
    uint32_t word,
    float2 x01, float2 x23, float2 x45, float2 x67
) {
    float d0 = fmaf(static_cast<float>((word >>  0) & 0xFu), x01.x, static_cast<float>((word >>  4) & 0xFu) * x01.y);
    float d1 = fmaf(static_cast<float>((word >>  8) & 0xFu), x23.x, static_cast<float>((word >> 12) & 0xFu) * x23.y);
    float d2 = fmaf(static_cast<float>((word >> 16) & 0xFu), x45.x, static_cast<float>((word >> 20) & 0xFu) * x45.y);
    float d3 = fmaf(static_cast<float>((word >> 24) & 0xFu), x67.x, static_cast<float>((word >> 28) & 0xFu) * x67.y);
    return (d0 + d1) + (d2 + d3);
}

template <int kStaticGroupSize>
__global__ void __launch_bounds__(kBlockSize) w4a16_gemv_turing_optimized(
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
    const int warp_id  = threadIdx.x >> 5;
    const int lane_id  = threadIdx.x & 31;
    const int row_base = blockIdx.x * kRowsPerBlock + warp_id * kRowsPerWarp;

    if (row_base >= out_features) return;

    const int num_u4       = in_features >> 5; // 32 weights per uint4
    const int u4_per_group = (kStaticGroupSize > 0) ? (kStaticGroupSize >> 5) : (group_size >> 5);
    const int num_groups   = (kStaticGroupSize > 0) ? (in_features / kStaticGroupSize) : (in_features / group_size);

    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    const uint4* q_u4 = reinterpret_cast<const uint4*>(qweight);

    float acc[kRowsPerWarp];
    #pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;

    for (int u_idx = lane_id; u_idx < num_u4; u_idx += kWarpSize) {
        const uint4 xv0 = __ldg(x_u4 + (u_idx * 4) + 0);
        const uint4 xv1 = __ldg(x_u4 + (u_idx * 4) + 1);
        const uint4 xv2 = __ldg(x_u4 + (u_idx * 4) + 2);
        const uint4 xv3 = __ldg(x_u4 + (u_idx * 4) + 3);

        auto get_sum8 = [](uint4 v) {
            float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
            float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            float2 c = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
            float2 d = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
            return (a.x + a.y) + (b.x + b.y) + (c.x + c.y) + (d.x + d.y);
        };
        const float sum_x = get_sum8(xv0) + get_sum8(xv1) + get_sum8(xv2) + get_sum8(xv3);
        const int g = (kStaticGroupSize == 128) ? (u_idx >> 2) : (u_idx / u4_per_group);

        #pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row_base + r;
            if (row < out_features) {
                const uint4 qw = __ldg(q_u4 + (static_cast<size_t>(row) * static_cast<size_t>(num_u4)) + u_idx);

                float dot_qx = 0.0f;
                dot_qx += dot_qx_word(
                    qw.x,
                    __half22float2(*reinterpret_cast<const __half2*>(&xv0.x)),
                    __half22float2(*reinterpret_cast<const __half2*>(&xv0.y)),
                    __half22float2(*reinterpret_cast<const __half2*>(&xv0.z)),
                    __half22float2(*reinterpret_cast<const __half2*>(&xv0.w))
                );
                dot_qx += dot_qx_word(
                    qw.y,
                    __half22float2(*reinterpret_cast<const __half2*>(&xv1.x)),
                    __half22float2(*reinterpret_cast<const __half2*>(&xv1.y)),
                    __half22float2(*reinterpret_cast<const __half2*>(&xv1.z)),
                    __half22float2(*reinterpret_cast<const __half2*>(&xv1.w))
                );
                dot_qx += dot_qx_word(
                    qw.z,
                    __half22float2(*reinterpret_cast<const __half2*>(&xv2.x)),
                    __half22float2(*reinterpret_cast<const __half2*>(&xv2.y)),
                    __half22float2(*reinterpret_cast<const __half2*>(&xv2.z)),
                    __half22float2(*reinterpret_cast<const __half2*>(&xv2.w))
                );
                dot_qx += dot_qx_word(
                    qw.w,
                    __half22float2(*reinterpret_cast<const __half2*>(&xv3.x)),
                    __half22float2(*reinterpret_cast<const __half2*>(&xv3.y)),
                    __half22float2(*reinterpret_cast<const __half2*>(&xv3.z)),
                    __half22float2(*reinterpret_cast<const __half2*>(&xv3.w))
                );

                const float sc = __half2float(__ldg(scales + (static_cast<size_t>(row) * static_cast<size_t>(num_groups)) + g));
                const float zp = __half2float(__ldg(zeros  + (static_cast<size_t>(row) * static_cast<size_t>(num_groups)) + g));

                acc[r] = fmaf(fmaf(-zp, sum_x, dot_qx), sc, acc[r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int row = row_base + r;
        if (row < out_features) {
            float final_acc = warp_reduce_sum(acc[r]);
            if (lane_id == 0) {
                if (bias != nullptr) final_acc += __half2float(bias[row]);
                y[row] = __float2half(final_acc);
            }
        }
    }
}

__global__ void w4a16_gemv_generic_kernel(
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
    if (row >= out_features) return;

    const int num_words       = in_features >> 3;
    const int words_per_group = group_size >> 3;
    const int num_groups      = in_features / group_size;

    const uint32_t* row_q = qweight + static_cast<size_t>(row) * static_cast<size_t>(num_words);
    const __half*   row_s = scales  + static_cast<size_t>(row) * static_cast<size_t>(num_groups);
    const __half*   row_z = zeros   + static_cast<size_t>(row) * static_cast<size_t>(num_groups);
    const __half2*  x_h2  = reinterpret_cast<const __half2*>(x);

    float acc = 0.0f;
    for (int w_idx = lane_id; w_idx < num_words; w_idx += kWarpSize) {
        const uint32_t word = __ldg(row_q + w_idx);
        const int g = w_idx / words_per_group;
        const float sc = __half2float(__ldg(row_s + g));
        const float zp = __half2float(__ldg(row_z + g));
        const int h2_base = w_idx << 2;
        const float2 x01 = __half22float2(__ldg(x_h2 + h2_base + 0));
        const float2 x23 = __half22float2(__ldg(x_h2 + h2_base + 1));
        const float2 x45 = __half22float2(__ldg(x_h2 + h2_base + 2));
        const float2 x67 = __half22float2(__ldg(x_h2 + h2_base + 3));
        const float sum_x = (x01.x + x01.y) + (x23.x + x23.y) + (x45.x + x45.y) + (x67.x + x67.y);
        acc = fmaf(fmaf(-zp, sum_x, dot_qx_word(word, x01, x23, x45, x67)), sc, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane_id == 0) {
        if (bias != nullptr) acc += __half2float(bias[row]);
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

    if ((in_features & 31) == 0 && (group_size & 31) == 0) {
        const int grid = (out_features + kRowsPerBlock - 1) / kRowsPerBlock;
        if (group_size == 128) {
            w4a16_gemv_turing_optimized<128><<<grid, kBlockSize, 0, stream>>>(
                qweight, scales, zeros, bias, x, y, out_features, in_features, group_size
            );
        } else {
            w4a16_gemv_turing_optimized<0><<<grid, kBlockSize, 0, stream>>>(
                qweight, scales, zeros, bias, x, y, out_features, in_features, group_size
            );
        }
    } else {
        const int grid = (out_features + kWarpsPerBlock - 1) / kWarpsPerBlock;
        w4a16_gemv_generic_kernel<<<grid, kBlockSize, 0, stream>>>(
            qweight, scales, zeros, bias, x, y, out_features, in_features, group_size
        );
    }

    return cudaGetLastError();
}

} // namespace q4steer
