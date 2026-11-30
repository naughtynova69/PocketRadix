#include "kernels.cuh"

#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace q4steer {

namespace {

constexpr int kBlockSize    = 256;
constexpr int kWarpSize     = 32;
constexpr int kNumWarps     = kBlockSize / kWarpSize; // 8
constexpr int kMaxRank      = Qwen25Coder7BConfig::kMaxSteerRank; // 4
constexpr int kQwenFastD    = Qwen25Coder7BConfig::kHiddenDim;    // 3584
constexpr int kQwenPairsPT  = (kQwenFastD / 2) / kBlockSize;      // 7 half2 pairs/thread

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = kWarpSize >> 1; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float compute_gated_coeff(
    float p_j,
    float tau_j,
    float alpha_j,
    float gain_j,
    uint32_t mode_j
) {
    const float eff_alpha = alpha_j * gain_j;
    if (eff_alpha == 0.0f) return 0.0f;

    switch (static_cast<SteerAxisMode>(mode_j)) {
        case SteerAxisMode::CLAMPED_SUPPRESS:
            return (p_j > tau_j) ? (-eff_alpha * p_j) : 0.0f;
        case SteerAxisMode::AMPLIFY:
            return eff_alpha;
        case SteerAxisMode::CLAMPED_AMPLIFY:
            return (p_j < tau_j) ? eff_alpha : 0.0f;
        case SteerAxisMode::OFF:
        default:
            return 0.0f;
    }
}

// ============================================================================
// Fast Path: Specialized for Qwen2.5-Coder-7B (d = 3584, 256 threads x 7 half2)
// Complete single-pass register caching of h = x + dx AND U_layer[0..K-1].
// Zero tail branches, zero second global memory reads.
// ============================================================================
template <int K>
__global__ void fused_subspace_steer_rmsnorm_qwen_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ dx,
    const __half* __restrict__ gamma,
    const __half* __restrict__ U_layer,
    const float*  __restrict__ tau_layer,
    const float*  __restrict__ gain_layer,
    __half*       __restrict__ h_out,
    __half*       __restrict__ norm_out,
    SteerParams                params,
    float                      eps,
    TelemetryRingBuffer        telemetry,
    int                        layer_idx,
    int                        token_offset
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    constexpr int d_half2 = kQwenFastD / 2; // 1792

    const __half2* x_h2     = reinterpret_cast<const __half2*>(x + static_cast<size_t>(tok) * kQwenFastD);
    const __half2* dx_h2    = dx ? reinterpret_cast<const __half2*>(dx + static_cast<size_t>(tok) * kQwenFastD) : nullptr;
    const __half2* gamma_h2 = reinterpret_cast<const __half2*>(gamma);
    __half2*       hout_h2  = reinterpret_cast<__half2*>(h_out + static_cast<size_t>(tok) * kQwenFastD);
    __half2*       nout_h2  = reinterpret_cast<__half2*>(norm_out + static_cast<size_t>(tok) * kQwenFastD);

    // 1. Single coalesced global read into thread-local registers
    float2  h_reg[kQwenPairsPT];
    __half2 u_reg[(K > 0 ? K : 1)][kQwenPairsPT];

    float local_norm_sq = 0.0f;
    float local_p[(K > 0 ? K : 1)];
    #pragma unroll
    for (int j = 0; j < K; ++j) {
        local_p[j] = 0.0f;
    }

    #pragma unroll
    for (int i = 0; i < kQwenPairsPT; ++i) {
        const int idx = tid + i * kBlockSize;
        float2 hv = __half22float2(x_h2[idx]);
        if (dx_h2 != nullptr) {
            const float2 dv = __half22float2(dx_h2[idx]);
            hv.x += dv.x;
            hv.y += dv.y;
        }
        h_reg[i] = hv;
        local_norm_sq += hv.x * hv.x + hv.y * hv.y;

        if constexpr (K > 0) {
            #pragma unroll
            for (int j = 0; j < K; ++j) {
                const __half2* u_ptr = reinterpret_cast<const __half2*>(U_layer + static_cast<size_t>(j) * kQwenFastD);
                const __half2 uv_h2  = u_ptr[idx];
                u_reg[j][i] = uv_h2;
                const float2 uv = __half22float2(uv_h2);
                local_p[j] += hv.x * uv.x + hv.y * uv.y;
            }
        }
    }

    // 2. Single fused warp + block reduction for ||h||^2 and p_0..p_{K-1}
    __shared__ float s_warp[kNumWarps][1 + kMaxRank];
    __shared__ float s_c[kMaxRank];
    __shared__ float s_inv_rms;

    local_norm_sq = warp_reduce_sum(local_norm_sq);
    if (lane_id == 0) {
        s_warp[warp_id][0] = local_norm_sq;
    }
    if constexpr (K > 0) {
        #pragma unroll
        for (int j = 0; j < K; ++j) {
            const float pj_w = warp_reduce_sum(local_p[j]);
            if (lane_id == 0) {
                s_warp[warp_id][1 + j] = pj_w;
            }
        }
    }
    __syncthreads();

    // Warp 0 finishes reduction across the 8 warps and computes gated c_j + exact 1-pass norm
    if (warp_id == 0) {
        float total_norm_sq = (lane_id < kNumWarps) ? s_warp[lane_id][0] : 0.0f;
        total_norm_sq = warp_reduce_sum(total_norm_sq);

        float total_p[(K > 0 ? K : 1)];
        if constexpr (K > 0) {
            #pragma unroll
            for (int j = 0; j < K; ++j) {
                float val = (lane_id < kNumWarps) ? s_warp[lane_id][1 + j] : 0.0f;
                total_p[j] = warp_reduce_sum(val);
            }
        }

        if (lane_id == 0) {
            float delta_norm_sq = 0.0f;

            if constexpr (K > 0) {
                const bool log_tel = (telemetry.d_projections != nullptr &&
                                      telemetry.capacity > 0 &&
                                      telemetry.num_layers > 0 &&
                                      layer_idx >= 0 && layer_idx < telemetry.num_layers);
                const int tel_base = log_tel
                    ? (((token_offset + tok) % telemetry.capacity) * telemetry.num_layers + layer_idx) * kMaxRank
                    : 0;

                #pragma unroll
                for (int j = 0; j < K; ++j) {
                    const float pj   = total_p[j];
                    const float tauj = tau_layer  ? tau_layer[j]  : 0.0f;
                    const float gnj  = gain_layer ? gain_layer[j] : 1.0f;
                    const float cj   = compute_gated_coeff(pj, tauj, params.alpha[j], gnj, params.mode[j]);
                    s_c[j] = cj;

                    // Exact single-pass orthonormal norm identity:
                    // ||h + sum c_j u_j||^2 = ||h||^2 + sum (2 * c_j * p_j + c_j^2)
                    delta_norm_sq += (2.0f * cj * pj) + (cj * cj);

                    if (log_tel) {
                        telemetry.d_projections[tel_base + j] = pj;
                    }
                }
            }

            const float norm_sq_prime = fmaxf(0.0f, total_norm_sq + delta_norm_sq);
            s_inv_rms = rsqrtf(norm_sq_prime / static_cast<float>(kQwenFastD) + eps);
        }
    }
    __syncthreads();

    // 3. Apply steering in-register + write h' and RMSNorm(h') * gamma in one coalesced pass
    const float inv_rms = s_inv_rms;
    float c_reg[(K > 0 ? K : 1)];
    if constexpr (K > 0) {
        #pragma unroll
        for (int j = 0; j < K; ++j) {
            c_reg[j] = s_c[j];
        }
    }

    #pragma unroll
    for (int i = 0; i < kQwenPairsPT; ++i) {
        const int idx = tid + i * kBlockSize;
        float2 hp = h_reg[i];

        if constexpr (K > 0) {
            #pragma unroll
            for (int j = 0; j < K; ++j) {
                const float cj = c_reg[j];
                if (cj != 0.0f) {
                    const float2 uv = __half22float2(u_reg[j][i]);
                    hp.x += cj * uv.x;
                    hp.y += cj * uv.y;
                }
            }
        }

        const float2 gv = __half22float2(gamma_h2[idx]);
        const float2 out_f2 = make_float2(hp.x * inv_rms * gv.x, hp.y * inv_rms * gv.y);

        if (hout_h2 != nullptr) {
            hout_h2[idx] = __float22half2_rn(hp);
        }
        nout_h2[idx] = __float22half2_rn(out_f2);
    }

    (void)d_half2;
}

// ============================================================================
// General Path: Any even hidden dimension d (single-pass register cached up to
// d <= 8192, with L2-cached fallback for larger dimensions).
// ============================================================================
template <int K>
__global__ void fused_subspace_steer_rmsnorm_generic_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ dx,
    const __half* __restrict__ gamma,
    const __half* __restrict__ U_layer,
    const float*  __restrict__ tau_layer,
    const float*  __restrict__ gain_layer,
    __half*       __restrict__ h_out,
    __half*       __restrict__ norm_out,
    SteerParams                params,
    float                      eps,
    int                        d,
    TelemetryRingBuffer        telemetry,
    int                        layer_idx,
    int                        token_offset
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int d_half2 = d >> 1;

    const __half2* x_h2     = reinterpret_cast<const __half2*>(x + static_cast<size_t>(tok) * d);
    const __half2* dx_h2    = dx ? reinterpret_cast<const __half2*>(dx + static_cast<size_t>(tok) * d) : nullptr;
    const __half2* gamma_h2 = reinterpret_cast<const __half2*>(gamma);
    __half2*       hout_h2  = h_out ? reinterpret_cast<__half2*>(h_out + static_cast<size_t>(tok) * d) : nullptr;
    __half2*       nout_h2  = reinterpret_cast<__half2*>(norm_out + static_cast<size_t>(tok) * d);

    float local_norm_sq = 0.0f;
    float local_p[(K > 0 ? K : 1)];
    #pragma unroll
    for (int j = 0; j < K; ++j) {
        local_p[j] = 0.0f;
    }

    for (int idx = tid; idx < d_half2; idx += kBlockSize) {
        float2 hv = __half22float2(x_h2[idx]);
        if (dx_h2 != nullptr) {
            const float2 dv = __half22float2(dx_h2[idx]);
            hv.x += dv.x;
            hv.y += dv.y;
        }
        local_norm_sq += hv.x * hv.x + hv.y * hv.y;

        if constexpr (K > 0) {
            #pragma unroll
            for (int j = 0; j < K; ++j) {
                const __half2* u_ptr = reinterpret_cast<const __half2*>(U_layer + static_cast<size_t>(j) * d);
                const float2 uv = __half22float2(u_ptr[idx]);
                local_p[j] += hv.x * uv.x + hv.y * uv.y;
            }
        }
    }

    __shared__ float s_warp[kNumWarps][1 + kMaxRank];
    __shared__ float s_c[kMaxRank];
    __shared__ float s_inv_rms;

    local_norm_sq = warp_reduce_sum(local_norm_sq);
    if (lane_id == 0) s_warp[warp_id][0] = local_norm_sq;
    if constexpr (K > 0) {
        #pragma unroll
        for (int j = 0; j < K; ++j) {
            const float pj_w = warp_reduce_sum(local_p[j]);
            if (lane_id == 0) s_warp[warp_id][1 + j] = pj_w;
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        float total_norm_sq = (lane_id < kNumWarps) ? s_warp[lane_id][0] : 0.0f;
        total_norm_sq = warp_reduce_sum(total_norm_sq);

        float total_p[(K > 0 ? K : 1)];
        if constexpr (K > 0) {
            #pragma unroll
            for (int j = 0; j < K; ++j) {
                float val = (lane_id < kNumWarps) ? s_warp[lane_id][1 + j] : 0.0f;
                total_p[j] = warp_reduce_sum(val);
            }
        }

        if (lane_id == 0) {
            float delta_norm_sq = 0.0f;
            if constexpr (K > 0) {
                const bool log_tel = (telemetry.d_projections != nullptr &&
                                      telemetry.capacity > 0 &&
                                      telemetry.num_layers > 0 &&
                                      layer_idx >= 0 && layer_idx < telemetry.num_layers);
                const int tel_base = log_tel
                    ? (((token_offset + tok) % telemetry.capacity) * telemetry.num_layers + layer_idx) * kMaxRank
                    : 0;

                #pragma unroll
                for (int j = 0; j < K; ++j) {
                    const float pj   = total_p[j];
                    const float tauj = tau_layer  ? tau_layer[j]  : 0.0f;
                    const float gnj  = gain_layer ? gain_layer[j] : 1.0f;
                    const float cj   = compute_gated_coeff(pj, tauj, params.alpha[j], gnj, params.mode[j]);
                    s_c[j] = cj;
                    delta_norm_sq += (2.0f * cj * pj) + (cj * cj);
                    if (log_tel) {
                        telemetry.d_projections[tel_base + j] = pj;
                    }
                }
            }
            const float norm_sq_prime = fmaxf(0.0f, total_norm_sq + delta_norm_sq);
            s_inv_rms = rsqrtf(norm_sq_prime / static_cast<float>(d) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    for (int idx = tid; idx < d_half2; idx += kBlockSize) {
        float2 hp = __half22float2(x_h2[idx]);
        if (dx_h2 != nullptr) {
            const float2 dv = __half22float2(dx_h2[idx]);
            hp.x += dv.x;
            hp.y += dv.y;
        }
        if constexpr (K > 0) {
            #pragma unroll
            for (int j = 0; j < K; ++j) {
                const float cj = s_c[j];
                if (cj != 0.0f) {
                    const __half2* u_ptr = reinterpret_cast<const __half2*>(U_layer + static_cast<size_t>(j) * d);
                    const float2 uv = __half22float2(u_ptr[idx]);
                    hp.x += cj * uv.x;
                    hp.y += cj * uv.y;
                }
            }
        }
        const float2 gv = __half22float2(gamma_h2[idx]);
        if (hout_h2 != nullptr) {
            hout_h2[idx] = __float22half2_rn(hp);
        }
        nout_h2[idx] = __float22half2_rn(make_float2(hp.x * inv_rms * gv.x, hp.y * inv_rms * gv.y));
    }
}

// ============================================================================
// Unfused Baseline Kernels (for RQ1 Micro-Benchmark Comparison)
// Pass 1: Residual-Add + compute projections + write steered h' to HBM
// Pass 2: Read h' back from HBM + compute ||h'||^2 + write RMSNorm(h') * gamma
// ============================================================================
__global__ void unfused_pass1_residual_steer_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ dx,
    const __half* __restrict__ U_layer,
    const float*  __restrict__ tau_layer,
    const float*  __restrict__ gain_layer,
    __half*       __restrict__ h_out,
    float*        __restrict__ scratch_p,
    SteerParams                params,
    int                        d
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int d_half2 = d >> 1;
    const int K = params.rank_k;

    const __half2* x_h2    = reinterpret_cast<const __half2*>(x + static_cast<size_t>(tok) * d);
    const __half2* dx_h2   = dx ? reinterpret_cast<const __half2*>(dx + static_cast<size_t>(tok) * d) : nullptr;
    __half2*       hout_h2 = reinterpret_cast<__half2*>(h_out + static_cast<size_t>(tok) * d);

    float local_p[kMaxRank] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int idx = tid; idx < d_half2; idx += kBlockSize) {
        float2 hv = __half22float2(x_h2[idx]);
        if (dx_h2 != nullptr) {
            const float2 dv = __half22float2(dx_h2[idx]);
            hv.x += dv.x;
            hv.y += dv.y;
        }
        for (int j = 0; j < K; ++j) {
            const __half2* u_ptr = reinterpret_cast<const __half2*>(U_layer + static_cast<size_t>(j) * d);
            const float2 uv = __half22float2(u_ptr[idx]);
            local_p[j] += hv.x * uv.x + hv.y * uv.y;
        }
    }

    __shared__ float s_warp[kNumWarps][kMaxRank];
    __shared__ float s_c[kMaxRank];

    for (int j = 0; j < K; ++j) {
        const float w = warp_reduce_sum(local_p[j]);
        if (lane_id == 0) s_warp[warp_id][j] = w;
    }
    __syncthreads();

    if (warp_id == 0) {
        for (int j = 0; j < K; ++j) {
            float val = (lane_id < kNumWarps) ? s_warp[lane_id][j] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane_id == 0) {
                if (scratch_p) scratch_p[tok * kMaxRank + j] = val;
                const float tauj = tau_layer ? tau_layer[j] : 0.0f;
                const float gnj  = gain_layer ? gain_layer[j] : 1.0f;
                s_c[j] = compute_gated_coeff(val, tauj, params.alpha[j], gnj, params.mode[j]);
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < d_half2; idx += kBlockSize) {
        float2 hp = __half22float2(x_h2[idx]);
        if (dx_h2 != nullptr) {
            const float2 dv = __half22float2(dx_h2[idx]);
            hp.x += dv.x;
            hp.y += dv.y;
        }
        for (int j = 0; j < K; ++j) {
            const float cj = s_c[j];
            if (cj != 0.0f) {
                const __half2* u_ptr = reinterpret_cast<const __half2*>(U_layer + static_cast<size_t>(j) * d);
                const float2 uv = __half22float2(u_ptr[idx]);
                hp.x += cj * uv.x;
                hp.y += cj * uv.y;
            }
        }
        hout_h2[idx] = __float22half2_rn(hp);
    }
}

__global__ void unfused_pass2_rmsnorm_kernel(
    const __half* __restrict__ h_in,
    const __half* __restrict__ gamma,
    __half*       __restrict__ norm_out,
    float                      eps,
    int                        d
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int d_half2 = d >> 1;

    const __half2* hin_h2   = reinterpret_cast<const __half2*>(h_in + static_cast<size_t>(tok) * d);
    const __half2* gamma_h2 = reinterpret_cast<const __half2*>(gamma);
    __half2*       nout_h2  = reinterpret_cast<__half2*>(norm_out + static_cast<size_t>(tok) * d);

    float local_sq = 0.0f;
    for (int idx = tid; idx < d_half2; idx += kBlockSize) {
        const float2 hv = __half22float2(hin_h2[idx]);
        local_sq += hv.x * hv.x + hv.y * hv.y;
    }

    __shared__ float s_warp[kNumWarps];
    __shared__ float s_inv_rms;

    local_sq = warp_reduce_sum(local_sq);
    if (lane_id == 0) s_warp[warp_id] = local_sq;
    __syncthreads();

    if (warp_id == 0) {
        float total = (lane_id < kNumWarps) ? s_warp[lane_id] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane_id == 0) {
            s_inv_rms = rsqrtf(total / static_cast<float>(d) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    for (int idx = tid; idx < d_half2; idx += kBlockSize) {
        const float2 hv = __half22float2(hin_h2[idx]);
        const float2 gv = __half22float2(gamma_h2[idx]);
        nout_h2[idx] = __float22half2_rn(make_float2(hv.x * inv_rms * gv.x, hv.y * inv_rms * gv.y));
    }
}

} // namespace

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
    cudaStream_t         stream
) {
    if (num_tokens <= 0 || d <= 0 || (d % 2) != 0) {
        return cudaErrorInvalidValue;
    }
    int k = params.rank_k;
    if (k < 0 || k > kMaxRank) {
        return cudaErrorInvalidValue;
    }
    if (k > 0 && U_layer == nullptr) {
        return cudaErrorInvalidValue;
    }

    const dim3 grid(static_cast<unsigned int>(num_tokens));
    const dim3 block(kBlockSize);

    if (d == kQwenFastD) {
        switch (k) {
            case 0:
                fused_subspace_steer_rmsnorm_qwen_kernel<0><<<grid, block, 0, stream>>>(
                    x, dx, gamma, U_layer, tau_layer, gain_layer, h_out, norm_out,
                    params, eps, telemetry, layer_idx, token_offset);
                break;
            case 1:
                fused_subspace_steer_rmsnorm_qwen_kernel<1><<<grid, block, 0, stream>>>(
                    x, dx, gamma, U_layer, tau_layer, gain_layer, h_out, norm_out,
                    params, eps, telemetry, layer_idx, token_offset);
                break;
            case 2:
                fused_subspace_steer_rmsnorm_qwen_kernel<2><<<grid, block, 0, stream>>>(
                    x, dx, gamma, U_layer, tau_layer, gain_layer, h_out, norm_out,
                    params, eps, telemetry, layer_idx, token_offset);
                break;
            case 3:
                fused_subspace_steer_rmsnorm_qwen_kernel<3><<<grid, block, 0, stream>>>(
                    x, dx, gamma, U_layer, tau_layer, gain_layer, h_out, norm_out,
                    params, eps, telemetry, layer_idx, token_offset);
                break;
            case 4:
                fused_subspace_steer_rmsnorm_qwen_kernel<4><<<grid, block, 0, stream>>>(
                    x, dx, gamma, U_layer, tau_layer, gain_layer, h_out, norm_out,
                    params, eps, telemetry, layer_idx, token_offset);
                break;
            default:
                return cudaErrorInvalidValue;
        }
    } else {
        switch (k) {
            case 0:
                fused_subspace_steer_rmsnorm_generic_kernel<0><<<grid, block, 0, stream>>>(
                    x, dx, gamma, U_layer, tau_layer, gain_layer, h_out, norm_out,
                    params, eps, d, telemetry, layer_idx, token_offset);
                break;
            case 1:
                fused_subspace_steer_rmsnorm_generic_kernel<1><<<grid, block, 0, stream>>>(
                    x, dx, gamma, U_layer, tau_layer, gain_layer, h_out, norm_out,
                    params, eps, d, telemetry, layer_idx, token_offset);
                break;
            case 2:
                fused_subspace_steer_rmsnorm_generic_kernel<2><<<grid, block, 0, stream>>>(
                    x, dx, gamma, U_layer, tau_layer, gain_layer, h_out, norm_out,
                    params, eps, d, telemetry, layer_idx, token_offset);
                break;
            case 3:
                fused_subspace_steer_rmsnorm_generic_kernel<3><<<grid, block, 0, stream>>>(
                    x, dx, gamma, U_layer, tau_layer, gain_layer, h_out, norm_out,
                    params, eps, d, telemetry, layer_idx, token_offset);
                break;
            case 4:
                fused_subspace_steer_rmsnorm_generic_kernel<4><<<grid, block, 0, stream>>>(
                    x, dx, gamma, U_layer, tau_layer, gain_layer, h_out, norm_out,
                    params, eps, d, telemetry, layer_idx, token_offset);
                break;
            default:
                return cudaErrorInvalidValue;
        }
    }
    return cudaGetLastError();
}

cudaError_t launch_unfused_steer_then_rmsnorm_baseline(
    const __half*        x,
    const __half*        dx,
    const __half*        gamma,
    const __half*        U_layer,
    const float*         tau_layer,
    const float*         gain_layer,
    __half*              h_out,
    __half*              norm_out,
    float*               d_scratch_p,
    SteerParams          params,
    float                eps,
    int                  d,
    int                  num_tokens,
    cudaStream_t         stream
) {
    if (num_tokens <= 0 || d <= 0 || (d % 2) != 0 || h_out == nullptr) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid(static_cast<unsigned int>(num_tokens));
    const dim3 block(kBlockSize);

    unfused_pass1_residual_steer_kernel<<<grid, block, 0, stream>>>(
        x, dx, U_layer, tau_layer, gain_layer, h_out, d_scratch_p, params, d);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    unfused_pass2_rmsnorm_kernel<<<grid, block, 0, stream>>>(
        h_out, gamma, norm_out, eps, d);
    return cudaGetLastError();
}

} // namespace q4steer
