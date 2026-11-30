#include "model.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace q4steer {

namespace {

void set_err(std::string* err_msg, const std::string& msg) {
    if (err_msg) {
        *err_msg = msg;
    }
}

// Lightweight FP16 GEMV fallback for untied FP16 lm_head (when lm_head_quantized == 0).
// One warp per output row; FP32 accumulation; half2 vectorized loads along K.
__global__ void fp16_gemv_kernel(
    const __half* __restrict__ W, // [out_features, in_features]
    const __half* __restrict__ x, // [in_features]
    __half* __restrict__       y, // [out_features]
    int                        out_features,
    int                        in_features
) {
    constexpr int kWarpsPerBlock = 4;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= out_features) return;

    const __half2* w_row2 = reinterpret_cast<const __half2*>(W + static_cast<size_t>(row) * in_features);
    const __half2* x2     = reinterpret_cast<const __half2*>(x);
    const int k2          = in_features >> 1;

    float acc = 0.0f;
    for (int i = lane; i < k2; i += 32) {
        const float2 wf = __half22float2(w_row2[i]);
        const float2 xf = __half22float2(x2[i]);
        acc += wf.x * xf.x + wf.y * xf.y;
    }

    // Warp reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }

    if (lane == 0) {
        y[row] = __float2half(acc);
    }
}

cudaError_t launch_fp16_gemv(
    const __half* W,
    const __half* x,
    __half*       y,
    int           out_features,
    int           in_features,
    cudaStream_t  stream
) {
    constexpr int kWarpsPerBlock = 4;
    constexpr int kThreads       = kWarpsPerBlock * 32;
    const int blocks = (out_features + kWarpsPerBlock - 1) / kWarpsPerBlock;
    fp16_gemv_kernel<<<blocks, kThreads, 0, stream>>>(W, x, y, out_features, in_features);
    return cudaGetLastError();
}

inline cudaError_t launch_q4_linear(
    const Q4LinearView& view,
    const __half*       x,
    __half*             y,
    cudaStream_t        stream
) {
    return launch_w4a16_gemv(
        view.qweight,
        reinterpret_cast<const __half*>(view.scales),
        reinterpret_cast<const __half*>(view.zeros),
        reinterpret_cast<const __half*>(view.bias),
        x,
        y,
        static_cast<int>(view.out_features),
        static_cast<int>(view.in_features),
        static_cast<int>(view.group_size),
        stream
    );
}

SteerParams make_zero_steer_params() {
    SteerParams p{};
    for (uint32_t j = 0; j < Qwen25Coder7BConfig::kMaxSteerRank; ++j) {
        p.alpha[j] = 0.0f;
        p.mode[j]  = static_cast<uint32_t>(SteerAxisMode::OFF);
    }
    p.rank_k = 0;
    return p;
}

} // namespace

Q4SteerRuntime::~Q4SteerRuntime() {
    destroy();
}

bool Q4SteerRuntime::init(
    const std::string& model_path,
    uint32_t           max_seq_len,
    uint32_t           telemetry_capacity,
    std::string*       err_msg
) {
    destroy();

    if (!load_q4steer_to_gpu(model_path, weights_, err_msg)) {
        return false;
    }

    const auto& cfg = weights_.header.model_cfg;
    const uint32_t d      = cfg.hidden_dim;
    const uint32_t kv_dim = cfg.num_kv_heads * cfg.head_dim;
    const uint32_t mlp    = cfg.intermediate_dim;
    const uint32_t vocab  = cfg.vocab_size;

    kv_cache_.num_layers   = cfg.num_layers;
    kv_cache_.max_seq_len  = (max_seq_len > 0) ? max_seq_len : Qwen25Coder7BConfig::kDefaultMaxSeqLen;
    kv_cache_.num_kv_heads = cfg.num_kv_heads;
    kv_cache_.head_dim     = cfg.head_dim;
    kv_cache_.cur_seq_len  = 0;

    telemetry_.capacity   = static_cast<int>(
        (telemetry_capacity > 0) ? telemetry_capacity : Qwen25Coder7BConfig::kDefaultTelemetryCapacity);
    telemetry_.num_layers = static_cast<int>(cfg.num_layers);

    auto alloc_or_fail = [&](auto** ptr, size_t count, const char* name) -> bool {
        using ElemT = typename std::remove_pointer<decltype(*ptr)>::type;
        const size_t bytes = count * sizeof(ElemT);
        cudaError_t err = cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
        if (err != cudaSuccess) {
            std::ostringstream oss;
            oss << "cudaMalloc failed for " << name << " (" << bytes << " B): " << cudaGetErrorString(err);
            set_err(err_msg, oss.str());
            return false;
        }
        return true;
    };

    const size_t tel_elems = static_cast<size_t>(telemetry_.capacity) *
                             static_cast<size_t>(telemetry_.num_layers) *
                             Qwen25Coder7BConfig::kMaxSteerRank;

    if (!alloc_or_fail(&kv_cache_.d_k_cache, kv_cache_.total_elements(), "kv_cache.k") ||
        !alloc_or_fail(&kv_cache_.d_v_cache, kv_cache_.total_elements(), "kv_cache.v") ||
        !alloc_or_fail(&telemetry_.d_projections, tel_elems, "telemetry.projections") ||
        !alloc_or_fail(&d_x_, d, "d_x") ||
        !alloc_or_fail(&d_dx_, d, "d_dx") ||
        !alloc_or_fail(&d_norm_, d, "d_norm") ||
        !alloc_or_fail(&d_q_, d, "d_q") ||
        !alloc_or_fail(&d_k_, kv_dim, "d_k") ||
        !alloc_or_fail(&d_v_, kv_dim, "d_v") ||
        !alloc_or_fail(&d_attn_out_, d, "d_attn_out") ||
        !alloc_or_fail(&d_gate_, mlp, "d_gate") ||
        !alloc_or_fail(&d_up_, mlp, "d_up") ||
        !alloc_or_fail(&d_swiglu_, mlp, "d_swiglu") ||
        !alloc_or_fail(&d_logits_, vocab, "d_logits") ||
        !alloc_or_fail(&d_next_token_, 1, "d_next_token")) {
        destroy();
        return false;
    }

    cudaMemset(telemetry_.d_projections, 0, tel_elems * sizeof(float));
    initialized_ = true;
    return true;
}

void Q4SteerRuntime::destroy() {
    auto safe_free = [](auto*& ptr) {
        if (ptr != nullptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
    };

    safe_free(kv_cache_.d_k_cache);
    safe_free(kv_cache_.d_v_cache);
    safe_free(telemetry_.d_projections);
    safe_free(d_x_);
    safe_free(d_dx_);
    safe_free(d_norm_);
    safe_free(d_q_);
    safe_free(d_k_);
    safe_free(d_v_);
    safe_free(d_attn_out_);
    safe_free(d_gate_);
    safe_free(d_up_);
    safe_free(d_swiglu_);
    safe_free(d_logits_);
    safe_free(d_next_token_);

    free_q4steer_gpu(weights_);
    kv_cache_    = KVCache{};
    telemetry_   = TelemetryRingBuffer{};
    initialized_ = false;
}

void Q4SteerRuntime::reset_kv_cache() {
    kv_cache_.cur_seq_len = 0;
}

bool Q4SteerRuntime::forward_token(
    int                 token_id,
    int                 pos,
    const SteerParams&  steer,
    int*                out_next_token,
    std::vector<float>* out_logits_host,
    cudaStream_t        stream
) {
    if (!initialized_) return false;

    const auto& cfg = weights_.header.model_cfg;
    const int L     = static_cast<int>(cfg.num_layers);
    const int d     = static_cast<int>(cfg.hidden_dim);
    const int nqh   = static_cast<int>(cfg.num_q_heads);
    const int nkvh  = static_cast<int>(cfg.num_kv_heads);
    const int hd    = static_cast<int>(cfg.head_dim);
    const int mlp   = static_cast<int>(cfg.intermediate_dim);
    const int vocab = static_cast<int>(cfg.vocab_size);
    const float eps = cfg.rms_norm_eps;

    if (token_id < 0 || token_id >= vocab) return false;
    if (pos < 0 || static_cast<uint32_t>(pos) >= kv_cache_.max_seq_len) return false;

    const SteerParams zero_steer = make_zero_steer_params();
    const TelemetryRingBuffer empty_tel{};

    // Clamp requested steering rank to what is actually present in the .q4steer file
    SteerParams eff_steer = steer;
    const int file_rank_k = static_cast<int>(weights_.header.subspace_meta.rank_k);
    eff_steer.rank_k = std::min(eff_steer.rank_k, file_rank_k);

    // 1. Token embedding lookup: d_x_ = embed_tokens[token_id]
    const uint16_t* embed_row = weights_.d_embed_tokens + static_cast<size_t>(token_id) * d;
    if (cudaMemcpyAsync(d_x_, embed_row, static_cast<size_t>(d) * sizeof(uint16_t),
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        return false;
    }

    // 2. Layer 0 unsteered input_layernorm (dx = nullptr, rank_k = 0)
    if (launch_fused_subspace_steer_rmsnorm(
            d_x_,
            nullptr,
            reinterpret_cast<const __half*>(weights_.layers[0].input_ln),
            nullptr,
            nullptr,
            nullptr,
            d_x_,
            d_norm_,
            zero_steer,
            eps,
            d,
            1,
            empty_tel,
            0,
            pos,
            stream) != cudaSuccess) {
        return false;
    }

    const size_t kv_layer_stride =
        static_cast<size_t>(kv_cache_.max_seq_len) * nkvh * hd;

    // 3. Transformer layers 0 .. L-1
    for (int l = 0; l < L; ++l) {
        const Q4LayerWeights& lw = weights_.layers[l];

        // Q, K, V projections
        if (launch_q4_linear(lw.q_proj, d_norm_, d_q_, stream) != cudaSuccess) return false;
        if (launch_q4_linear(lw.k_proj, d_norm_, d_k_, stream) != cudaSuccess) return false;
        if (launch_q4_linear(lw.v_proj, d_norm_, d_v_, stream) != cudaSuccess) return false;

        // RoPE + KV cache append
        __half* layer_k_cache = reinterpret_cast<__half*>(kv_cache_.d_k_cache + static_cast<size_t>(l) * kv_layer_stride);
        __half* layer_v_cache = reinterpret_cast<__half*>(kv_cache_.d_v_cache + static_cast<size_t>(l) * kv_layer_stride);

        if (launch_rope_kv_cache(
                d_q_, d_k_, d_v_,
                layer_k_cache, layer_v_cache,
                pos, nqh, nkvh, hd, cfg.rope_theta, stream) != cudaSuccess) {
            return false;
        }

        // GQA Flash Decode attention over [0 .. pos] (seq_len = pos + 1)
        if (launch_gqa_flash_decode(
                d_q_, layer_k_cache, layer_v_cache, d_attn_out_,
                pos + 1, nqh, nkvh, hd, stream) != cudaSuccess) {
            return false;
        }

        // O projection
        if (launch_q4_linear(lw.o_proj, d_attn_out_, d_dx_, stream) != cudaSuccess) return false;

        // Post-attention residual-add + unsteered post_attn_layernorm (rank_k = 0)
        if (launch_fused_subspace_steer_rmsnorm(
                d_x_,
                d_dx_,
                reinterpret_cast<const __half*>(lw.post_attn_ln),
                nullptr,
                nullptr,
                nullptr,
                d_x_,
                d_norm_,
                zero_steer,
                eps,
                d,
                1,
                empty_tel,
                l,
                pos,
                stream) != cudaSuccess) {
            return false;
        }

        // MLP: Gate & Up projections -> Fused SwiGLU -> Down projection
        if (launch_q4_linear(lw.gate_proj, d_norm_, d_gate_, stream) != cudaSuccess) return false;
        if (launch_q4_linear(lw.up_proj,   d_norm_, d_up_,   stream) != cudaSuccess) return false;
        if (launch_fused_swiglu(d_gate_, d_up_, d_swiglu_, mlp, stream) != cudaSuccess) return false;
        if (launch_q4_linear(lw.down_proj, d_swiglu_, d_dx_, stream) != cudaSuccess) return false;

        // Post-MLP layer-boundary fused steering + next-layer input_ln (or final_norm for l == L-1)
        const __half* next_gamma = (l + 1 < L)
            ? reinterpret_cast<const __half*>(weights_.layers[l + 1].input_ln)
            : reinterpret_cast<const __half*>(weights_.d_final_norm);

        const __half* U_l = (file_rank_k > 0 && weights_.d_steer_vectors != nullptr)
            ? reinterpret_cast<const __half*>(
                  weights_.d_steer_vectors + static_cast<size_t>(l) * file_rank_k * d)
            : nullptr;
        const float* tau_l  = weights_.d_tau_table + static_cast<size_t>(l) * Qwen25Coder7BConfig::kMaxSteerRank;
        const float* gain_l = weights_.d_layer_gain_table + static_cast<size_t>(l) * Qwen25Coder7BConfig::kMaxSteerRank;

        if (launch_fused_subspace_steer_rmsnorm(
                d_x_,
                d_dx_,
                next_gamma,
                U_l,
                tau_l,
                gain_l,
                d_x_,
                d_norm_,
                eff_steer,
                eps,
                d,
                1,
                telemetry_,
                l,
                pos,
                stream) != cudaSuccess) {
            return false;
        }
    }

    // 4. LM Head
    if (cfg.lm_head_quantized) {
        if (launch_q4_linear(weights_.lm_head_q4, d_norm_, d_logits_, stream) != cudaSuccess) {
            return false;
        }
    } else {
        if (launch_fp16_gemv(
                reinterpret_cast<const __half*>(weights_.d_lm_head_fp16),
                d_norm_, d_logits_, vocab, d, stream) != cudaSuccess) {
            return false;
        }
    }

    // 5. Argmax sampling
    if (launch_sample_argmax(d_logits_, d_next_token_, vocab, stream) != cudaSuccess) {
        return false;
    }

    kv_cache_.cur_seq_len = std::max(kv_cache_.cur_seq_len, static_cast<uint32_t>(pos + 1));

    // 6. Copy outputs to host if requested
    if (out_next_token != nullptr) {
        if (cudaMemcpyAsync(out_next_token, d_next_token_, sizeof(int),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            return false;
        }
    }

    if (out_logits_host != nullptr) {
        std::vector<__half> h_logits(static_cast<size_t>(vocab));
        if (cudaMemcpyAsync(h_logits.data(), d_logits_,
                            static_cast<size_t>(vocab) * sizeof(__half),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            return false;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        out_logits_host->resize(static_cast<size_t>(vocab));
        for (int i = 0; i < vocab; ++i) {
            (*out_logits_host)[i] = __half2float(h_logits[i]);
        }
    } else if (out_next_token != nullptr) {
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
    }

    return true;
}

bool Q4SteerRuntime::read_telemetry_slot(int token_pos, std::vector<float>& out_proj) const {
    if (!initialized_ || telemetry_.d_projections == nullptr || telemetry_.capacity <= 0) {
        return false;
    }
    const int slot = token_pos % telemetry_.capacity;
    const size_t elems_per_slot =
        static_cast<size_t>(telemetry_.num_layers) * Qwen25Coder7BConfig::kMaxSteerRank;
    out_proj.resize(elems_per_slot);
    const float* d_slot = telemetry_.d_projections + static_cast<size_t>(slot) * elems_per_slot;
    return cudaMemcpy(out_proj.data(), d_slot, elems_per_slot * sizeof(float),
                      cudaMemcpyDeviceToHost) == cudaSuccess;
}

} // namespace q4steer
