#pragma once

#include "config.h"
#include "q4steer_format.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace q4steer {

// Per-request runtime steering controls passed by value into CUDA constant memory.
struct SteerParams {
    float    alpha[Qwen25Coder7BConfig::kMaxSteerRank]; // Global intensity per axis
    uint32_t mode[Qwen25Coder7BConfig::kMaxSteerRank];  // SteerAxisMode per axis
    int      rank_k;                                    // Active rank (0..4)
};

// Lightweight GPU ring buffer for per-token, per-layer projection telemetry p_j = h . u_{l,j}.
// Indexed as: [slot][layer_idx][axis_j], where slot = token_pos % capacity.
struct TelemetryRingBuffer {
    float* d_projections = nullptr; // [capacity * num_layers * kMaxSteerRank]
    int    capacity      = 0;
    int    num_layers    = 0;
};

// ============================================================================
// Kernel 2 (Core Research Contribution):
// Single-Pass Rank-k Orthonormal Steering + Residual-Add + RMSNorm + Telemetry
//
// Given incoming residual x, sublayer output dx (may be nullptr -> h = x),
// strictly orthonormal basis U_layer [rank_k, d] (FP16), thresholds tau_layer [4],
// per-layer gains gain_layer [4] (may be nullptr -> 1.0f), and RMSNorm weight gamma [d]:
//   1. h = x + dx                                (cached in thread registers)
//   2. Single fused warp/block reduction: ||h||^2 and p_j = dot(h, u_j)
//   3. Threshold gating: c_j = gated(p_j, tau_j, alpha_j * gain_j, mode_j)
//   4. Optional scalar telemetry write: telemetry_ring[slot][layer][j] = p_j
//   5. Exact single-pass norm identity:
//        ||h'||^2 = ||h||^2 + sum_j (2 * c_j * p_j + c_j^2)
//        inv_rms  = rsqrt(max(0.0f, ||h'||^2) / d + eps)
//   6. Write steered residual h_out = h + sum_j (c_j * u_j) (safe to alias x!)
//      and normalized output norm_out = h' * inv_rms * gamma.
// ============================================================================
cudaError_t launch_fused_subspace_steer_rmsnorm(
    const __half*        x,
    const __half*        dx,
    const __half*        gamma,
    const __half*        U_layer,
    const float*         tau_layer,
    const float*         gain_layer,
    __half*              h_out,
    __half*              norm_out,
    SteerParams          params,
    float                eps,
    int                  d,
    int                  num_tokens,
    TelemetryRingBuffer  telemetry,
    int                  layer_idx,
    int                  token_offset,
    cudaStream_t         stream = nullptr
);

// Unfused 2-pass baseline (used in micro-benchmarks to measure fusion speedup)
cudaError_t launch_unfused_steer_then_rmsnorm_baseline(
    const __half*        x,
    const __half*        dx,
    const __half*        gamma,
    const __half*        U_layer,
    const float*         tau_layer,
    const float*         gain_layer,
    __half*              h_out,
    __half*              norm_out,
    float*               d_scratch_p, // [num_tokens * kMaxSteerRank]
    SteerParams          params,
    float                eps,
    int                  d,
    int                  num_tokens,
    cudaStream_t         stream = nullptr
);

// ---- Milestone 3 Kernel Declarations (stubs implemented in Milestone 3) ----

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
    cudaStream_t    stream = nullptr
);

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
    cudaStream_t stream = nullptr
);

cudaError_t launch_gqa_flash_decode(
    const __half* q,
    const __half* k_cache,
    const __half* v_cache,
    __half*       attn_out,
    int           seq_len,
    int           num_q_heads,
    int           num_kv_heads,
    int           head_dim,
    cudaStream_t  stream = nullptr
);

cudaError_t launch_fused_swiglu(
    const __half* gate,
    const __half* up,
    __half*       out,
    int           n,
    cudaStream_t  stream = nullptr
);

cudaError_t launch_sample_argmax(
    const __half* logits,
    int*          out_token_id,
    int           vocab_size,
    cudaStream_t  stream = nullptr
);

} // namespace q4steer
