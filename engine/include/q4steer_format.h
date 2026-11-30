#pragma once

#include "config.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace q4steer {

// ============================================================================
// Custom Zero-Dependency Binary Format: .q4steer (Version 1)
//
// File layout (all section offsets 64-byte aligned for clean mmap & DMA):
//   [0] Q4SteerHeader (256 bytes)
//   [1] Subspace metadata tables:
//         - tau[num_layers][MAX_STEER_RANK]        (float32)
//         - layer_gain[num_layers][MAX_STEER_RANK] (float32)
//   [2] Orthonormal steering subspace basis:
//         - U[num_layers][rank_k][hidden_dim]      (FP16 / uint16_t, row-major)
//   [3] Token embeddings (untied, FP16):
//         - embed_tokens[vocab_size][hidden_dim]   (FP16 / uint16_t)
//   [4] Contiguous per-layer weights (layer 0 .. num_layers - 1):
//         - input_layernorm_gamma     [hidden_dim] FP16
//         - post_attn_layernorm_gamma [hidden_dim] FP16
//         - q_proj  W4A16 (out=hidden_dim,       in=hidden_dim)
//         - q_bias  [hidden_dim]                 FP16 (if qkv_has_bias)
//         - k_proj  W4A16 (out=kv_dim,           in=hidden_dim)
//         - k_bias  [kv_dim]                     FP16 (if qkv_has_bias)
//         - v_proj  W4A16 (out=kv_dim,           in=hidden_dim)
//         - v_bias  [kv_dim]                     FP16 (if qkv_has_bias)
//         - o_proj  W4A16 (out=hidden_dim,       in=hidden_dim)
//         - gate_proj W4A16 (out=intermediate,   in=hidden_dim)
//         - up_proj   W4A16 (out=intermediate,   in=hidden_dim)
//         - down_proj W4A16 (out=hidden_dim,     in=intermediate)
//   [5] Final RMSNorm weight:
//         - final_norm_gamma [hidden_dim] FP16
//   [6] LM Head (untied, W4A16 asymmetric RTN):
//         - lm_head W4A16 (out=vocab_size, in=hidden_dim)
//
// Each W4A16 tensor is stored contiguously as 3 sub-arrays:
//   1. qweight: uint32_t[out_features][in_features / 8]
//      8 unsigned 4-bit nibbles q in [0..15] packed LSB-first per uint32_t:
//      q_i = (word >> (4 * i)) & 0xF, for i in 0..7 along in_features.
//   2. scales:  uint16_t(FP16)[out_features][in_features / group_size]
//   3. zeros:   uint16_t(FP16)[out_features][in_features / group_size]
// Dequantization formula:
//   w = (float(q) - float(zero_point)) * float(scale)
// ============================================================================

static constexpr char     kQ4SteerMagic[4]    = {'Q', '4', 'S', 'T'};
static constexpr uint32_t kQ4SteerVersion     = 1;
static constexpr uint64_t kQ4SteerAlignment   = 64;

enum class SteerAxisMode : uint32_t {
    OFF              = 0, // c_j = 0
    CLAMPED_SUPPRESS = 1, // c_j = (p_j > tau_j) ? (-eff_alpha_j * p_j) : 0
    AMPLIFY          = 2, // c_j = +eff_alpha_j
    CLAMPED_AMPLIFY  = 3, // c_j = (p_j < tau_j) ? (+eff_alpha_j) : 0
};

enum class QuantScheme : uint32_t {
    W4A16_ASYM_RTN = 1, // Unsigned INT4 [0..15], FP16 scale & FP16 zero-point
};

enum class SubspaceExtractionMode : uint32_t {
    NONE  = 0,
    FP16  = 1,
    W4A16 = 2,
};

enum class SteeringSiteMode : uint32_t {
    POST_MLP_LAYER_BOUNDARY = 0, // Fused into layer l+1 input_layernorm & final model.norm
};

struct Q4SteerModelConfig {
    uint32_t num_layers;         // 28
    uint32_t hidden_dim;         // 3584
    uint32_t num_q_heads;        // 28
    uint32_t num_kv_heads;       // 4
    uint32_t head_dim;           // 128
    uint32_t intermediate_dim;   // 18944
    uint32_t vocab_size;         // 152064
    uint32_t qkv_has_bias;       // 1 = true
    float    rope_theta;         // 1000000.0f
    float    rms_norm_eps;       // 1e-6f
    uint32_t embed_dtype;        // 0 = FP16
    uint32_t lm_head_quantized;  // 1 = W4A16, 0 = FP16
    uint32_t reserved[4];
};
static_assert(sizeof(Q4SteerModelConfig) == 64, "Q4SteerModelConfig must be 64 bytes");

struct Q4SteerQuantMeta {
    uint32_t scheme;       // static_cast<uint32_t>(QuantScheme::W4A16_ASYM_RTN)
    uint32_t group_size;   // 128
    uint32_t bits;         // 4
    uint32_t nibble_order; // 0 = LSB-first along K (8 elements per uint32)
    uint32_t scale_dtype;  // 0 = FP16
    uint32_t zp_dtype;     // 0 = FP16
    uint32_t reserved[2];
};
static_assert(sizeof(Q4SteerQuantMeta) == 32, "Q4SteerQuantMeta must be 32 bytes");

struct Q4SteerSubspaceMeta {
    uint32_t rank_k;               // Active steering axes in file (0..4)
    uint32_t max_rank;             // Always 4
    uint32_t site_mode;            // SteeringSiteMode::POST_MLP_LAYER_BOUNDARY
    uint32_t orthonormal_verified; // 1 if Gram-Schmidt checked ||U^T U - I|| < 1e-5
    uint32_t extraction_mode;      // SubspaceExtractionMode (FP16 vs W4A16)
    uint8_t  default_modes[4];     // Default SteerAxisMode per axis
    uint32_t reserved[2];
};
static_assert(sizeof(Q4SteerSubspaceMeta) == 32, "Q4SteerSubspaceMeta must be 32 bytes");

struct Q4SteerHeader {
    char                magic[4];                 // "Q4ST"
    uint32_t            version;                  // kQ4SteerVersion (1)
    uint32_t            header_bytes;             // sizeof(Q4SteerHeader) == 256
    uint32_t            flags;                    // Reserved feature bitmask
    uint64_t            total_file_bytes;         // Expected exact file length

    Q4SteerModelConfig  model_cfg;                // 64 bytes
    Q4SteerQuantMeta    quant_meta;               // 32 bytes
    Q4SteerSubspaceMeta subspace_meta;            // 32 bytes

    // 64-byte aligned section offsets from byte 0 of file
    uint64_t            offset_steer_meta_tables; // tau[L][4] + layer_gain[L][4]
    uint64_t            offset_steer_vectors;     // U[L][k][d] (FP16)
    uint64_t            offset_embed_tokens;      // [vocab, d] (FP16)
    uint64_t            offset_layers;            // Contiguous layers 0..L-1
    uint64_t            offset_final_norm;        // [d] (FP16)
    uint64_t            offset_lm_head;           // [vocab, d] (W4A16 or FP16)
    uint64_t            layer_stride_bytes;       // Exact aligned byte stride of one layer
    uint64_t            reserved_offsets[6];
};
static_assert(sizeof(Q4SteerHeader) == 256, "Q4SteerHeader must be exactly 256 bytes");

// ---- Alignment & Tensor Byte-Size Helpers ----

constexpr uint64_t align64(uint64_t v) {
    return (v + (kQ4SteerAlignment - 1)) & ~(kQ4SteerAlignment - 1);
}

constexpr uint64_t q4_qweight_bytes(uint64_t out_features, uint64_t in_features) {
    return out_features * (in_features / 8) * sizeof(uint32_t);
}

constexpr uint64_t q4_scales_bytes(uint64_t out_features, uint64_t in_features, uint64_t group_size) {
    return out_features * (in_features / group_size) * sizeof(uint16_t);
}

constexpr uint64_t q4_zeros_bytes(uint64_t out_features, uint64_t in_features, uint64_t group_size) {
    return out_features * (in_features / group_size) * sizeof(uint16_t);
}

constexpr uint64_t q4_tensor_bytes(uint64_t out_features, uint64_t in_features, uint64_t group_size) {
    return align64(q4_qweight_bytes(out_features, in_features)) +
           align64(q4_scales_bytes(out_features, in_features, group_size)) +
           align64(q4_zeros_bytes(out_features, in_features, group_size));
}

// Per-layer relative byte offsets inside one contiguous layer block
struct Q4SteerLayerLayout {
    uint64_t off_input_ln;
    uint64_t off_post_attn_ln;
    uint64_t off_q_proj;
    uint64_t off_q_bias;
    uint64_t off_k_proj;
    uint64_t off_k_bias;
    uint64_t off_v_proj;
    uint64_t off_v_bias;
    uint64_t off_o_proj;
    uint64_t off_gate_proj;
    uint64_t off_up_proj;
    uint64_t off_down_proj;
    uint64_t total_layer_bytes;
};

inline Q4SteerLayerLayout compute_layer_layout(const Q4SteerModelConfig& cfg, uint32_t group_size) {
    Q4SteerLayerLayout l{};
    uint64_t cur = 0;
    const uint64_t d   = cfg.hidden_dim;
    const uint64_t kv  = static_cast<uint64_t>(cfg.num_kv_heads) * cfg.head_dim;
    const uint64_t mlp = cfg.intermediate_dim;

    l.off_input_ln = cur;
    cur += align64(d * sizeof(uint16_t));

    l.off_post_attn_ln = cur;
    cur += align64(d * sizeof(uint16_t));

    l.off_q_proj = cur;
    cur += q4_tensor_bytes(d, d, group_size);

    l.off_q_bias = cur;
    if (cfg.qkv_has_bias) cur += align64(d * sizeof(uint16_t));

    l.off_k_proj = cur;
    cur += q4_tensor_bytes(kv, d, group_size);

    l.off_k_bias = cur;
    if (cfg.qkv_has_bias) cur += align64(kv * sizeof(uint16_t));

    l.off_v_proj = cur;
    cur += q4_tensor_bytes(kv, d, group_size);

    l.off_v_bias = cur;
    if (cfg.qkv_has_bias) cur += align64(kv * sizeof(uint16_t));

    l.off_o_proj = cur;
    cur += q4_tensor_bytes(d, d, group_size);

    l.off_gate_proj = cur;
    cur += q4_tensor_bytes(mlp, d, group_size);

    l.off_up_proj = cur;
    cur += q4_tensor_bytes(mlp, d, group_size);

    l.off_down_proj = cur;
    cur += q4_tensor_bytes(d, mlp, group_size);

    l.total_layer_bytes = align64(cur);
    return l;
}

inline Q4SteerHeader make_default_qwen25_header(uint32_t rank_k, SubspaceExtractionMode ext_mode) {
    Q4SteerHeader h{};
    std::memcpy(h.magic, kQ4SteerMagic, 4);
    h.version      = kQ4SteerVersion;
    h.header_bytes = sizeof(Q4SteerHeader);
    h.flags        = 0;

    h.model_cfg.num_layers        = Qwen25Coder7BConfig::kNumLayers;
    h.model_cfg.hidden_dim        = Qwen25Coder7BConfig::kHiddenDim;
    h.model_cfg.num_q_heads       = Qwen25Coder7BConfig::kNumQHeads;
    h.model_cfg.num_kv_heads      = Qwen25Coder7BConfig::kNumKVHeads;
    h.model_cfg.head_dim          = Qwen25Coder7BConfig::kHeadDim;
    h.model_cfg.intermediate_dim  = Qwen25Coder7BConfig::kIntermediateDim;
    h.model_cfg.vocab_size        = Qwen25Coder7BConfig::kVocabSize;
    h.model_cfg.qkv_has_bias      = Qwen25Coder7BConfig::kQkvHasBias ? 1u : 0u;
    h.model_cfg.rope_theta        = Qwen25Coder7BConfig::kRopeTheta;
    h.model_cfg.rms_norm_eps      = Qwen25Coder7BConfig::kRmsNormEps;
    h.model_cfg.embed_dtype       = 0; // FP16
    h.model_cfg.lm_head_quantized = 1; // W4A16

    h.quant_meta.scheme       = static_cast<uint32_t>(QuantScheme::W4A16_ASYM_RTN);
    h.quant_meta.group_size   = Qwen25Coder7BConfig::kQuantGroupSize;
    h.quant_meta.bits         = 4;
    h.quant_meta.nibble_order = 0;
    h.quant_meta.scale_dtype  = 0;
    h.quant_meta.zp_dtype     = 0;

    h.subspace_meta.rank_k               = rank_k;
    h.subspace_meta.max_rank             = Qwen25Coder7BConfig::kMaxSteerRank;
    h.subspace_meta.site_mode            = static_cast<uint32_t>(SteeringSiteMode::POST_MLP_LAYER_BOUNDARY);
    h.subspace_meta.orthonormal_verified = (rank_k > 0) ? 1u : 0u;
    h.subspace_meta.extraction_mode      = static_cast<uint32_t>(ext_mode);
    h.subspace_meta.default_modes[0]     = static_cast<uint8_t>(SteerAxisMode::CLAMPED_SUPPRESS);
    h.subspace_meta.default_modes[1]     = static_cast<uint8_t>(SteerAxisMode::AMPLIFY);
    h.subspace_meta.default_modes[2]     = static_cast<uint8_t>(SteerAxisMode::AMPLIFY);
    h.subspace_meta.default_modes[3]     = static_cast<uint8_t>(SteerAxisMode::OFF);

    // Compute exact 64-byte aligned section offsets
    uint64_t cur = align64(sizeof(Q4SteerHeader));

    // [1] tau[L][4] + layer_gain[L][4]
    h.offset_steer_meta_tables = cur;
    const uint64_t meta_table_bytes =
        2ULL * h.model_cfg.num_layers * Qwen25Coder7BConfig::kMaxSteerRank * sizeof(float);
    cur += align64(meta_table_bytes);

    // [2] U[L][rank_k][d] in FP16
    h.offset_steer_vectors = cur;
    const uint64_t u_bytes =
        static_cast<uint64_t>(h.model_cfg.num_layers) * rank_k * h.model_cfg.hidden_dim * sizeof(uint16_t);
    cur += align64(u_bytes);

    // [3] embed_tokens[vocab][d] in FP16
    h.offset_embed_tokens = cur;
    const uint64_t embed_bytes =
        static_cast<uint64_t>(h.model_cfg.vocab_size) * h.model_cfg.hidden_dim * sizeof(uint16_t);
    cur += align64(embed_bytes);

    // [4] Contiguous layers
    const Q4SteerLayerLayout ll = compute_layer_layout(h.model_cfg, h.quant_meta.group_size);
    h.offset_layers      = cur;
    h.layer_stride_bytes = ll.total_layer_bytes;
    cur += static_cast<uint64_t>(h.model_cfg.num_layers) * ll.total_layer_bytes;

    // [5] Final RMSNorm
    h.offset_final_norm = cur;
    cur += align64(static_cast<uint64_t>(h.model_cfg.hidden_dim) * sizeof(uint16_t));

    // [6] LM Head (W4A16)
    h.offset_lm_head = cur;
    const uint64_t lm_head_bytes = h.model_cfg.lm_head_quantized
        ? q4_tensor_bytes(h.model_cfg.vocab_size, h.model_cfg.hidden_dim, h.quant_meta.group_size)
        : align64(static_cast<uint64_t>(h.model_cfg.vocab_size) * h.model_cfg.hidden_dim * sizeof(uint16_t));
    cur += lm_head_bytes;

    h.total_file_bytes = cur;
    return h;
}

inline bool validate_header(const Q4SteerHeader& h) {
    if (std::memcmp(h.magic, kQ4SteerMagic, 4) != 0) return false;
    if (h.version != kQ4SteerVersion) return false;
    if (h.header_bytes != sizeof(Q4SteerHeader)) return false;
    if (h.quant_meta.group_size == 0 || (h.model_cfg.hidden_dim % h.quant_meta.group_size) != 0) return false;
    if (h.quant_meta.bits != 4) return false;
    if (h.subspace_meta.rank_k > Qwen25Coder7BConfig::kMaxSteerRank) return false;
    if (h.subspace_meta.max_rank != Qwen25Coder7BConfig::kMaxSteerRank) return false;
    if (h.model_cfg.num_layers == 0 || h.model_cfg.hidden_dim == 0) return false;
    if (h.offset_lm_head >= h.total_file_bytes) return false;
    return true;
}

} // namespace q4steer
