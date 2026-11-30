#pragma once

#include "config.h"
#include "kv_cache.h"
#include "q4steer_format.h"
#include "tensor.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#ifndef Q4STEER_CPU_ONLY
#include "kernels.cuh"
#include <cuda_runtime.h>
#endif

namespace q4steer {

// Per-layer non-owning weight views (works for both host and device pointers).
struct Q4LayerWeights {
    const uint16_t* input_ln     = nullptr; // [hidden_dim] FP16
    const uint16_t* post_attn_ln = nullptr; // [hidden_dim] FP16
    Q4LinearView    q_proj{};               // [hidden_dim, hidden_dim]
    Q4LinearView    k_proj{};               // [kv_dim, hidden_dim]
    Q4LinearView    v_proj{};               // [kv_dim, hidden_dim]
    Q4LinearView    o_proj{};               // [hidden_dim, hidden_dim]
    Q4LinearView    gate_proj{};            // [intermediate_dim, hidden_dim]
    Q4LinearView    up_proj{};              // [intermediate_dim, hidden_dim]
    Q4LinearView    down_proj{};            // [hidden_dim, intermediate_dim]
};

// Pure C++17 host reader & validator for .q4steer binary files.
// Compiles cleanly with -DQ4STEER_CPU_ONLY (zero CUDA or external dependencies).
class Q4SteerHostFile {
public:
    Q4SteerHostFile() = default;

    // Reads the entire .q4steer file into memory and validates header, exact file size,
    // 64-byte section alignment, monotonic offsets, and layer stride.
    bool load(const std::string& path, std::string* err_msg = nullptr);

    bool is_loaded() const { return !raw_bytes_.empty(); }
    const Q4SteerHeader& header() const { return header_; }
    const uint8_t* raw_data() const { return raw_bytes_.data(); }
    size_t raw_size() const { return raw_bytes_.size(); }

    // Typed host views into the loaded file buffer
    const float*    tau_table() const;        // [num_layers * 4]
    const float*    layer_gain_table() const; // [num_layers * 4]
    const uint16_t* steer_vectors() const;    // [num_layers * rank_k * hidden_dim] (nullptr if rank_k == 0)
    const uint16_t* embed_tokens() const;     // [vocab_size * hidden_dim]
    const uint16_t* final_norm() const;       // [hidden_dim]

    Q4LayerWeights  layer_view(uint32_t layer_idx) const;
    Q4LinearView    lm_head_q4() const;       // valid when model_cfg.lm_head_quantized == 1
    const uint16_t* lm_head_fp16() const;     // valid when model_cfg.lm_head_quantized == 0

    // Helper: construct a Q4LinearView from a base pointer + byte offset
    static Q4LinearView make_q4_view(
        const uint8_t*  base_ptr,
        uint64_t        tensor_offset,
        const uint16_t* bias_ptr,
        uint32_t        out_features,
        uint32_t        in_features,
        uint32_t        group_size
    );

    // Helper: construct a Q4LayerWeights view from a contiguous layer block base pointer
    static Q4LayerWeights make_layer_view(
        const uint8_t*            layer_base,
        const Q4SteerModelConfig& cfg,
        uint32_t                  group_size,
        const Q4SteerLayerLayout& layout
    );

private:
    Q4SteerHeader        header_{};
    Q4SteerLayerLayout   layer_layout_{};
    std::vector<uint8_t> raw_bytes_;
};

#ifndef Q4STEER_CPU_ONLY

// Contiguous GPU weight container populated from a .q4steer file.
struct Q4SteerModelWeights {
    Q4SteerHeader               header{};
    Q4SteerLayerLayout          layer_layout{};
    uint8_t*                    d_arena            = nullptr; // Single contiguous device buffer
    size_t                      arena_bytes        = 0;

    const float*                d_tau_table        = nullptr; // [L][4]
    const float*                d_layer_gain_table = nullptr; // [L][4]
    const uint16_t*             d_steer_vectors    = nullptr; // [L][rank_k][d]
    const uint16_t*             d_embed_tokens     = nullptr; // [vocab][d]
    std::vector<Q4LayerWeights> layers;                       // [L]
    const uint16_t*             d_final_norm       = nullptr; // [d]
    Q4LinearView                lm_head_q4{};
    const uint16_t*             d_lm_head_fp16     = nullptr;
};

bool load_q4steer_to_gpu(
    const std::string&   path,
    Q4SteerModelWeights& out_weights,
    std::string*         err_msg = nullptr
);

void free_q4steer_gpu(Q4SteerModelWeights& weights);

// End-to-end single-token autoregressive decode runtime for Qwen2.5-style W4A16 models.
class Q4SteerRuntime {
public:
    Q4SteerRuntime() = default;
    ~Q4SteerRuntime();

    Q4SteerRuntime(const Q4SteerRuntime&) = delete;
    Q4SteerRuntime& operator=(const Q4SteerRuntime&) = delete;

    // Loads .q4steer weights to GPU and allocates KV cache, scratch activations, and telemetry ring.
    // Pass max_seq_len == 0 or telemetry_capacity == 0 to use config defaults.
    bool init(
        const std::string& model_path,
        uint32_t           max_seq_len        = 0,
        uint32_t           telemetry_capacity = 0,
        std::string*       err_msg            = nullptr
    );

    void destroy();
    void reset_kv_cache();

    // Runs one full forward pass for token_id at sequence position pos.
    // Writes greedy argmax next token to *out_next_token (if non-null).
    // Optionally copies FP32 logits [vocab_size] to *out_logits_host (if non-null).
    bool forward_token(
        int                 token_id,
        int                 pos,
        const SteerParams&  steer,
        int*                out_next_token,
        std::vector<float>* out_logits_host = nullptr,
        cudaStream_t        stream          = nullptr
    );

    // Copies one telemetry slot [num_layers * 4] floats from GPU to host.
    bool read_telemetry_slot(int token_pos, std::vector<float>& out_proj) const;

    const Q4SteerHeader&       header() const { return weights_.header; }
    const Q4SteerModelWeights& weights() const { return weights_; }
    const KVCache&             kv_cache() const { return kv_cache_; }
    const TelemetryRingBuffer& telemetry() const { return telemetry_; }

private:
    Q4SteerModelWeights weights_{};
    KVCache             kv_cache_{};
    TelemetryRingBuffer telemetry_{};

    // Device activation scratch buffers (FP16)
    __half* d_x_          = nullptr; // [hidden_dim]
    __half* d_dx_         = nullptr; // [hidden_dim]
    __half* d_norm_       = nullptr; // [hidden_dim]
    __half* d_q_          = nullptr; // [hidden_dim]
    __half* d_k_          = nullptr; // [kv_dim]
    __half* d_v_          = nullptr; // [kv_dim]
    __half* d_attn_out_   = nullptr; // [hidden_dim]
    __half* d_gate_       = nullptr; // [intermediate_dim]
    __half* d_up_         = nullptr; // [intermediate_dim]
    __half* d_swiglu_     = nullptr; // [intermediate_dim]
    __half* d_logits_     = nullptr; // [vocab_size]
    int*    d_next_token_ = nullptr; // [1]

    bool initialized_ = false;
};

#endif // Q4STEER_CPU_ONLY

} // namespace q4steer
