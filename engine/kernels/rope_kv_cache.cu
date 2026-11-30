#include "kernels.cuh"

#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace q4steer {

namespace {

// Exact Qwen2.5 NeoX half-split RoPE + contiguous FP16 KV-cache append.
// Grid:  num_q_heads + num_kv_heads blocks (1 block per head)
// Block: up to 256 threads covering i in [0, head_dim / 2)
__global__ void rope_kv_cache_kernel(
    __half* __restrict__ q,
    __half* __restrict__ k,
    const __half* __restrict__ v,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int   pos,
    int   num_q_heads,
    int   num_kv_heads,
    int   head_dim,
    float rope_theta
) {
    const int head_idx = blockIdx.x;
    const int half_dim = head_dim >> 1;

    const double theta_d    = static_cast<double>(rope_theta);
    const double head_dim_d = static_cast<double>(head_dim);
    const double pos_d      = static_cast<double>(pos);

    if (head_idx < num_q_heads) {
        __half* q_head = q + static_cast<size_t>(head_idx) * head_dim;

        for (int i = threadIdx.x; i < half_dim; i += blockDim.x) {
            const double inv_freq = 1.0 / pow(theta_d, (2.0 * static_cast<double>(i)) / head_dim_d);
            const double angle    = pos_d * inv_freq;
            const float  c        = static_cast<float>(cos(angle));
            const float  s        = static_cast<float>(sin(angle));

            const float x0 = __half2float(q_head[i]);
            const float x1 = __half2float(q_head[i + half_dim]);

            q_head[i]            = __float2half(x0 * c - x1 * s);
            q_head[i + half_dim] = __float2half(x1 * c + x0 * s);
        }
    } else {
        const int kv_head = head_idx - num_q_heads;
        if (kv_head >= num_kv_heads) return;

        __half*       k_head       = k + static_cast<size_t>(kv_head) * head_dim;
        const __half* v_head       = v + static_cast<size_t>(kv_head) * head_dim;
        const size_t  cache_offset =
            (static_cast<size_t>(pos) * num_kv_heads + kv_head) * head_dim;
        __half*       k_cache_head = k_cache + cache_offset;
        __half*       v_cache_head = v_cache + cache_offset;

        for (int i = threadIdx.x; i < half_dim; i += blockDim.x) {
            const double inv_freq = 1.0 / pow(theta_d, (2.0 * static_cast<double>(i)) / head_dim_d);
            const double angle    = pos_d * inv_freq;
            const float  c        = static_cast<float>(cos(angle));
            const float  s        = static_cast<float>(sin(angle));

            const float x0 = __half2float(k_head[i]);
            const float x1 = __half2float(k_head[i + half_dim]);

            const __half r0 = __float2half(x0 * c - x1 * s);
            const __half r1 = __float2half(x1 * c + x0 * s);

            k_head[i]                  = r0;
            k_head[i + half_dim]       = r1;
            k_cache_head[i]            = r0;
            k_cache_head[i + half_dim] = r1;

            v_cache_head[i]            = v_head[i];
            v_cache_head[i + half_dim] = v_head[i + half_dim];
        }
    }
}

} // namespace

cudaError_t launch_rope_kv_cache(
    __half*      q,
    __half*      k,
    __half*      v,
    __half*      k_cache,
    __half*      v_cache,
    int          pos,
    int          num_q_heads,
    int          num_kv_heads,
    int          head_dim,
    float        rope_theta,
    cudaStream_t stream
) {
    if (!q || !k || !v || !k_cache || !v_cache) {
        return cudaErrorInvalidValue;
    }
    if (pos < 0 || num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) {
        return cudaErrorInvalidValue;
    }

    const int half_dim   = head_dim >> 1;
    int       block_size = ((half_dim + 31) / 32) * 32;
    if (block_size < 32)  block_size = 32;
    if (block_size > 256) block_size = 256;

    const int grid_size = num_q_heads + num_kv_heads;

    rope_kv_cache_kernel<<<grid_size, block_size, 0, stream>>>(
        q, k, v, k_cache, v_cache,
        pos, num_q_heads, num_kv_heads, head_dim, rope_theta
    );

    return cudaGetLastError();
}

} // namespace q4steer
