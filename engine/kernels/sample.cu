#include "kernels.cuh"

#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace q4steer {

namespace {

constexpr int kBlockSize = 512;
constexpr int kWarpSize  = 32;
constexpr int kNumWarps  = kBlockSize / kWarpSize; // 16

struct ArgMaxPair {
    float val;
    int   idx;
};

// Strict total order:
//   - Valid index (idx >= 0) beats sentinel (idx < 0)
//   - Non-NaN beats NaN
//   - Larger float value wins
//   - Ties (including equal -INFINITY or both NaN) break by smallest index
__device__ __forceinline__ ArgMaxPair argmax_reduce_op(ArgMaxPair a, ArgMaxPair b) {
    if (b.idx < 0) return a;
    if (a.idx < 0) return b;

    const bool a_nan = isnan(a.val);
    const bool b_nan = isnan(b.val);
    if (a_nan && b_nan) return (a.idx < b.idx) ? a : b;
    if (b_nan) return a;
    if (a_nan) return b;

    if (b.val > a.val) return b;
    if (a.val > b.val) return a;
    return (a.idx < b.idx) ? a : b;
}

__device__ __forceinline__ ArgMaxPair warp_reduce_argmax(ArgMaxPair p) {
    #pragma unroll
    for (int offset = kWarpSize >> 1; offset > 0; offset >>= 1) {
        ArgMaxPair other;
        other.val = __shfl_down_sync(0xffffffffu, p.val, offset);
        other.idx = __shfl_down_sync(0xffffffffu, p.idx, offset);
        p = argmax_reduce_op(p, other);
    }
    return p;
}

// ============================================================================
// Kernel 6: Deterministic Single-Block Argmax Sampling
//
// Single-block 512-thread vectorized grid-stride scan + warp/block reduction.
// Zero temporary scratch memory, 100% deterministic, tie-breaks by smallest
// index, and safe against -INFINITY / NaN logits.
// ============================================================================
__global__ void sample_argmax_kernel(
    const __half* __restrict__ logits,
    int*          __restrict__ out_token_id,
    int                        vocab_size
) {
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    ArgMaxPair best{-INFINITY, -1};

    const bool aligned_h2 = ((reinterpret_cast<uintptr_t>(logits) & 3u) == 0u);
    if (aligned_h2) {
        const int      n_half2   = vocab_size >> 1;
        const __half2* logits_h2 = reinterpret_cast<const __half2*>(logits);

        for (int i = tid; i < n_half2; i += kBlockSize) {
            const float2 v        = __half22float2(logits_h2[i]);
            const int    base_idx = i << 1;
            best = argmax_reduce_op(best, ArgMaxPair{v.x, base_idx});
            best = argmax_reduce_op(best, ArgMaxPair{v.y, base_idx + 1});
        }

        if ((vocab_size & 1) != 0 && tid == 0) {
            const int last = vocab_size - 1;
            best = argmax_reduce_op(best, ArgMaxPair{__half2float(logits[last]), last});
        }
    } else {
        for (int i = tid; i < vocab_size; i += kBlockSize) {
            best = argmax_reduce_op(best, ArgMaxPair{__half2float(logits[i]), i});
        }
    }

    best = warp_reduce_argmax(best);

    __shared__ float s_val[kNumWarps];
    __shared__ int   s_idx[kNumWarps];

    if (lane_id == 0) {
        s_val[warp_id] = best.val;
        s_idx[warp_id] = best.idx;
    }
    __syncthreads();

    if (warp_id == 0) {
        ArgMaxPair final_best = (lane_id < kNumWarps)
                                    ? ArgMaxPair{s_val[lane_id], s_idx[lane_id]}
                                    : ArgMaxPair{-INFINITY, -1};
        final_best = warp_reduce_argmax(final_best);
        if (lane_id == 0) {
            *out_token_id = (final_best.idx >= 0) ? final_best.idx : 0;
        }
    }
}

} // namespace

cudaError_t launch_sample_argmax(
    const __half* logits,
    int*          out_token_id,
    int           vocab_size,
    cudaStream_t  stream
) {
    if (vocab_size <= 0 || logits == nullptr || out_token_id == nullptr) {
        return cudaErrorInvalidValue;
    }

    sample_argmax_kernel<<<1, kBlockSize, 0, stream>>>(logits, out_token_id, vocab_size);
    return cudaGetLastError();
}

} // namespace q4steer
