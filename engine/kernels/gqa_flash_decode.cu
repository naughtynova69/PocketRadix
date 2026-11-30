#include "kernels.cuh"

#include <cfloat>
#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace q4steer {

namespace {

constexpr int kBlockSize  = 256;
constexpr int kWarpSize   = 32;
constexpr int kNumWarps   = kBlockSize / kWarpSize; // 8
constexpr int kMaxHeadDim = 256;

__device__ __forceinline__ float warp_reduce_sum_all(float val) {
    #pragma unroll
    for (int offset = kWarpSize >> 1; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

// ============================================================================
// Single-query GQA Flash-Decode Attention
// Grid:  num_q_heads blocks (1 block per query head)
// Block: 256 threads (8 warps); each warp streams t = warp_id, warp_id + 8, ...
//        with online numerically stable FlashAttention softmax in FP32, then
//        merges warp partials in shared memory with zero external scratch.
// ============================================================================
template <int kElemsPerLane, int kSharedHeadDim>
__global__ void gqa_flash_decode_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half*       __restrict__ attn_out,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim
) {
    const int q_head = blockIdx.x;
    if (q_head >= num_q_heads) return;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kv_head   = q_head / gqa_ratio;
    const float scale   = rsqrtf(static_cast<float>(head_dim));

    // Cache q[q_head, 0..head_dim-1] in per-lane registers.
    const __half* q_ptr = q + static_cast<size_t>(q_head) * head_dim;
    float q_reg[kElemsPerLane];
    float acc_reg[kElemsPerLane];

    #pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        const int d = lane_id + i * kWarpSize;
        q_reg[i]   = (d < head_dim) ? __half2float(q_ptr[d]) : 0.0f;
        acc_reg[i] = 0.0f;
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;

    // Stream KV tokens across warps with online FlashAttention softmax.
    for (int t = warp_id; t < seq_len; t += kNumWarps) {
        const size_t kv_offset =
            (static_cast<size_t>(t) * num_kv_heads + kv_head) * head_dim;
        const __half* k_ptr = k_cache + kv_offset;
        const __half* v_ptr = v_cache + kv_offset;

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const int d = lane_id + i * kWarpSize;
            if (d < head_dim) {
                dot += q_reg[i] * __half2float(k_ptr[d]);
            }
        }
        dot = warp_reduce_sum_all(dot);
        const float score = dot * scale;

        const float m_new = fmaxf(m_w, score);
        const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        const float beta  = expf(score - m_new);

        l_w = l_w * alpha + beta;
        m_w = m_new;

        #pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const int d = lane_id + i * kWarpSize;
            if (d < head_dim) {
                acc_reg[i] = acc_reg[i] * alpha + beta * __half2float(v_ptr[d]);
            }
        }
    }

    // Store warp partials into shared memory for exact cross-warp merge.
    __shared__ float s_m[kNumWarps];
    __shared__ float s_l[kNumWarps];
    __shared__ float s_w_scale[kNumWarps];
    __shared__ float s_inv_l;
    __shared__ float s_acc[kNumWarps][kSharedHeadDim];

    if (lane_id == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        const int d = lane_id + i * kWarpSize;
        if (d < head_dim) {
            s_acc[warp_id][d] = acc_reg[i];
        }
    }
    __syncthreads();

    // Thread 0 computes exact global max, per-warp rescaling factors, and 1 / l_global.
    if (tid == 0) {
        float m_global = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < kNumWarps; ++w) {
            if (s_l[w] > 0.0f) {
                m_global = fmaxf(m_global, s_m[w]);
            }
        }

        float l_global = 0.0f;
        #pragma unroll
        for (int w = 0; w < kNumWarps; ++w) {
            if (s_l[w] > 0.0f) {
                const float ws = expf(s_m[w] - m_global);
                s_w_scale[w] = ws;
                l_global += s_l[w] * ws;
            } else {
                s_w_scale[w] = 0.0f;
            }
        }
        s_inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    }
    __syncthreads();

    // Merge across warps and write FP16 output (1 thread per head element, head_dim <= 256).
    if (tid < head_dim) {
        float out_val = 0.0f;
        #pragma unroll
        for (int w = 0; w < kNumWarps; ++w) {
            out_val += s_acc[w][tid] * s_w_scale[w];
        }
        attn_out[static_cast<size_t>(q_head) * head_dim + tid] = __float2half(out_val * s_inv_l);
    }
}

} // namespace

cudaError_t launch_gqa_flash_decode(
    const __half* q,
    const __half* k_cache,
    const __half* v_cache,
    __half*       attn_out,
    int           seq_len,
    int           num_q_heads,
    int           num_kv_heads,
    int           head_dim,
    cudaStream_t  stream
) {
    if (!q || !k_cache || !v_cache || !attn_out) {
        return cudaErrorInvalidValue;
    }
    if (seq_len <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        head_dim <= 0 || head_dim > kMaxHeadDim) {
        return cudaErrorInvalidValue;
    }
    if ((num_q_heads % num_kv_heads) != 0) {
        return cudaErrorInvalidValue;
    }

    if (head_dim <= 128) {
        gqa_flash_decode_kernel<4, 128><<<num_q_heads, kBlockSize, 0, stream>>>(
            q, k_cache, v_cache, attn_out,
            seq_len, num_q_heads, num_kv_heads, head_dim
        );
    } else {
        gqa_flash_decode_kernel<8, kMaxHeadDim><<<num_q_heads, kBlockSize, 0, stream>>>(
            q, k_cache, v_cache, attn_out,
            seq_len, num_q_heads, num_kv_heads, head_dim
        );
    }

    return cudaGetLastError();
}

} // namespace q4steer
