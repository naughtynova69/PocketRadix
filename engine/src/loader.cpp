#include "model.h"

#include <cstring>
#include <fstream>
#include <sstream>

namespace q4steer {

namespace {

void set_err(std::string* err_msg, const std::string& msg) {
    if (err_msg) {
        *err_msg = msg;
    }
}

bool validate_full_layout(
    const Q4SteerHeader& hdr,
    uint64_t             actual_file_size,
    Q4SteerLayerLayout&  out_layout,
    std::string*         err_msg
) {
    if (!validate_header(hdr)) {
        set_err(err_msg, "Q4SteerHeader failed validate_header()");
        return false;
    }
    if (actual_file_size != hdr.total_file_bytes) {
        std::ostringstream oss;
        oss << "File size mismatch: actual=" << actual_file_size
            << " bytes, header.total_file_bytes=" << hdr.total_file_bytes << " bytes";
        set_err(err_msg, oss.str());
        return false;
    }

    const auto& cfg = hdr.model_cfg;
    const uint32_t gs = hdr.quant_meta.group_size;
    if ((cfg.intermediate_dim % gs) != 0) {
        set_err(err_msg, "intermediate_dim is not divisible by group_size");
        return false;
    }
    const uint64_t kv_dim = static_cast<uint64_t>(cfg.num_kv_heads) * cfg.head_dim;
    if (kv_dim == 0 || (kv_dim % gs) != 0) {
        set_err(err_msg, "kv_dim is zero or not divisible by group_size");
        return false;
    }
    if (static_cast<uint64_t>(cfg.num_q_heads) * cfg.head_dim != cfg.hidden_dim) {
        set_err(err_msg, "num_q_heads * head_dim != hidden_dim");
        return false;
    }

    // Check 64-byte alignment of all section offsets
    const bool aligned =
        (hdr.offset_steer_meta_tables % kQ4SteerAlignment == 0) &&
        (hdr.offset_steer_vectors % kQ4SteerAlignment == 0) &&
        (hdr.offset_embed_tokens % kQ4SteerAlignment == 0) &&
        (hdr.offset_layers % kQ4SteerAlignment == 0) &&
        (hdr.offset_final_norm % kQ4SteerAlignment == 0) &&
        (hdr.offset_lm_head % kQ4SteerAlignment == 0) &&
        (hdr.layer_stride_bytes % kQ4SteerAlignment == 0);
    if (!aligned) {
        set_err(err_msg, "One or more section offsets are not 64-byte aligned");
        return false;
    }

    out_layout = compute_layer_layout(cfg, gs);
    if (hdr.layer_stride_bytes != out_layout.total_layer_bytes) {
        std::ostringstream oss;
        oss << "layer_stride_bytes mismatch: header=" << hdr.layer_stride_bytes
            << ", computed=" << out_layout.total_layer_bytes;
        set_err(err_msg, oss.str());
        return false;
    }

    // Verify section bounds & non-overlap
    const uint64_t meta_bytes =
        align64(2ULL * cfg.num_layers * Qwen25Coder7BConfig::kMaxSteerRank * sizeof(float));
    const uint64_t u_bytes =
        align64(static_cast<uint64_t>(cfg.num_layers) * hdr.subspace_meta.rank_k * cfg.hidden_dim * sizeof(uint16_t));
    const uint64_t embed_bytes =
        align64(static_cast<uint64_t>(cfg.vocab_size) * cfg.hidden_dim * sizeof(uint16_t));
    const uint64_t layers_bytes =
        static_cast<uint64_t>(cfg.num_layers) * out_layout.total_layer_bytes;
    const uint64_t final_norm_bytes =
        align64(static_cast<uint64_t>(cfg.hidden_dim) * sizeof(uint16_t));
    const uint64_t lm_head_bytes = cfg.lm_head_quantized
        ? q4_tensor_bytes(cfg.vocab_size, cfg.hidden_dim, gs)
        : align64(static_cast<uint64_t>(cfg.vocab_size) * cfg.hidden_dim * sizeof(uint16_t));

    if (hdr.offset_steer_meta_tables < sizeof(Q4SteerHeader) ||
        hdr.offset_steer_meta_tables + meta_bytes > hdr.offset_steer_vectors ||
        hdr.offset_steer_vectors + u_bytes > hdr.offset_embed_tokens ||
        hdr.offset_embed_tokens + embed_bytes > hdr.offset_layers ||
        hdr.offset_layers + layers_bytes > hdr.offset_final_norm ||
        hdr.offset_final_norm + final_norm_bytes > hdr.offset_lm_head ||
        hdr.offset_lm_head + lm_head_bytes > hdr.total_file_bytes) {
        set_err(err_msg, "Section offsets/sizes overlap or exceed total_file_bytes");
        return false;
    }

    return true;
}

} // namespace

Q4LinearView Q4SteerHostFile::make_q4_view(
    const uint8_t*  base_ptr,
    uint64_t        tensor_offset,
    const uint16_t* bias_ptr,
    uint32_t        out_features,
    uint32_t        in_features,
    uint32_t        group_size
) {
    Q4LinearView v{};
    const uint8_t* p = base_ptr + tensor_offset;
    const uint64_t qw_bytes = align64(q4_qweight_bytes(out_features, in_features));
    const uint64_t sc_bytes = align64(q4_scales_bytes(out_features, in_features, group_size));

    v.qweight      = reinterpret_cast<const uint32_t*>(p);
    v.scales       = reinterpret_cast<const uint16_t*>(p + qw_bytes);
    v.zeros        = reinterpret_cast<const uint16_t*>(p + qw_bytes + sc_bytes);
    v.bias         = bias_ptr;
    v.out_features = out_features;
    v.in_features  = in_features;
    v.group_size   = group_size;
    return v;
}

Q4LayerWeights Q4SteerHostFile::make_layer_view(
    const uint8_t*            layer_base,
    const Q4SteerModelConfig& cfg,
    uint32_t                  group_size,
    const Q4SteerLayerLayout& layout
) {
    Q4LayerWeights lw{};
    const uint32_t d   = cfg.hidden_dim;
    const uint32_t kv  = cfg.num_kv_heads * cfg.head_dim;
    const uint32_t mlp = cfg.intermediate_dim;

    lw.input_ln     = reinterpret_cast<const uint16_t*>(layer_base + layout.off_input_ln);
    lw.post_attn_ln = reinterpret_cast<const uint16_t*>(layer_base + layout.off_post_attn_ln);

    const uint16_t* q_bias = cfg.qkv_has_bias
        ? reinterpret_cast<const uint16_t*>(layer_base + layout.off_q_bias)
        : nullptr;
    const uint16_t* k_bias = cfg.qkv_has_bias
        ? reinterpret_cast<const uint16_t*>(layer_base + layout.off_k_bias)
        : nullptr;
    const uint16_t* v_bias = cfg.qkv_has_bias
        ? reinterpret_cast<const uint16_t*>(layer_base + layout.off_v_bias)
        : nullptr;

    lw.q_proj    = make_q4_view(layer_base, layout.off_q_proj,    q_bias,  d,   d,   group_size);
    lw.k_proj    = make_q4_view(layer_base, layout.off_k_proj,    k_bias,  kv,  d,   group_size);
    lw.v_proj    = make_q4_view(layer_base, layout.off_v_proj,    v_bias,  kv,  d,   group_size);
    lw.o_proj    = make_q4_view(layer_base, layout.off_o_proj,    nullptr, d,   d,   group_size);
    lw.gate_proj = make_q4_view(layer_base, layout.off_gate_proj, nullptr, mlp, d,   group_size);
    lw.up_proj   = make_q4_view(layer_base, layout.off_up_proj,   nullptr, mlp, d,   group_size);
    lw.down_proj = make_q4_view(layer_base, layout.off_down_proj, nullptr, d,   mlp, group_size);
    return lw;
}

bool Q4SteerHostFile::load(const std::string& path, std::string* err_msg) {
    raw_bytes_.clear();
    header_ = Q4SteerHeader{};
    layer_layout_ = Q4SteerLayerLayout{};

    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        set_err(err_msg, "Failed to open .q4steer file: " + path);
        return false;
    }

    const std::streamoff file_size = f.tellg();
    if (file_size < static_cast<std::streamoff>(sizeof(Q4SteerHeader))) {
        set_err(err_msg, "File is smaller than 256-byte Q4SteerHeader");
        return false;
    }

    f.seekg(0, std::ios::beg);
    Q4SteerHeader hdr{};
    if (!f.read(reinterpret_cast<char*>(&hdr), sizeof(Q4SteerHeader))) {
        set_err(err_msg, "Failed to read Q4SteerHeader");
        return false;
    }

    Q4SteerLayerLayout layout{};
    if (!validate_full_layout(hdr, static_cast<uint64_t>(file_size), layout, err_msg)) {
        return false;
    }

    raw_bytes_.resize(static_cast<size_t>(file_size));
    std::memcpy(raw_bytes_.data(), &hdr, sizeof(Q4SteerHeader));
    const size_t remaining = static_cast<size_t>(file_size) - sizeof(Q4SteerHeader);
    if (remaining > 0) {
        if (!f.read(reinterpret_cast<char*>(raw_bytes_.data() + sizeof(Q4SteerHeader)),
                    static_cast<std::streamsize>(remaining))) {
            raw_bytes_.clear();
            set_err(err_msg, "Failed to read .q4steer payload bytes");
            return false;
        }
    }

    header_ = hdr;
    layer_layout_ = layout;
    return true;
}

const float* Q4SteerHostFile::tau_table() const {
    return reinterpret_cast<const float*>(raw_bytes_.data() + header_.offset_steer_meta_tables);
}

const float* Q4SteerHostFile::layer_gain_table() const {
    const size_t tau_elems =
        static_cast<size_t>(header_.model_cfg.num_layers) * Qwen25Coder7BConfig::kMaxSteerRank;
    return tau_table() + tau_elems;
}

const uint16_t* Q4SteerHostFile::steer_vectors() const {
    if (header_.subspace_meta.rank_k == 0) return nullptr;
    return reinterpret_cast<const uint16_t*>(raw_bytes_.data() + header_.offset_steer_vectors);
}

const uint16_t* Q4SteerHostFile::embed_tokens() const {
    return reinterpret_cast<const uint16_t*>(raw_bytes_.data() + header_.offset_embed_tokens);
}

const uint16_t* Q4SteerHostFile::final_norm() const {
    return reinterpret_cast<const uint16_t*>(raw_bytes_.data() + header_.offset_final_norm);
}

Q4LayerWeights Q4SteerHostFile::layer_view(uint32_t layer_idx) const {
    const uint8_t* layer_base =
        raw_bytes_.data() + header_.offset_layers +
        static_cast<uint64_t>(layer_idx) * header_.layer_stride_bytes;
    return make_layer_view(layer_base, header_.model_cfg, header_.quant_meta.group_size, layer_layout_);
}

Q4LinearView Q4SteerHostFile::lm_head_q4() const {
    return make_q4_view(
        raw_bytes_.data(),
        header_.offset_lm_head,
        nullptr,
        header_.model_cfg.vocab_size,
        header_.model_cfg.hidden_dim,
        header_.quant_meta.group_size
    );
}

const uint16_t* Q4SteerHostFile::lm_head_fp16() const {
    return reinterpret_cast<const uint16_t*>(raw_bytes_.data() + header_.offset_lm_head);
}

#ifndef Q4STEER_CPU_ONLY

bool load_q4steer_to_gpu(
    const std::string&   path,
    Q4SteerModelWeights& out_weights,
    std::string*         err_msg
) {
    free_q4steer_gpu(out_weights);

    Q4SteerHostFile host_file;
    if (!host_file.load(path, err_msg)) {
        return false;
    }

    const Q4SteerHeader& hdr = host_file.header();
    const size_t total_bytes = host_file.raw_size();

    uint8_t* d_arena = nullptr;
    cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&d_arena), total_bytes);
    if (err != cudaSuccess) {
        set_err(err_msg, std::string("cudaMalloc failed for .q4steer weights: ") + cudaGetErrorString(err));
        return false;
    }

    err = cudaMemcpy(d_arena, host_file.raw_data(), total_bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_arena);
        set_err(err_msg, std::string("cudaMemcpy H2D failed for .q4steer weights: ") + cudaGetErrorString(err));
        return false;
    }

    out_weights.header       = hdr;
    out_weights.layer_layout = compute_layer_layout(hdr.model_cfg, hdr.quant_meta.group_size);
    out_weights.d_arena      = d_arena;
    out_weights.arena_bytes  = total_bytes;

    out_weights.d_tau_table =
        reinterpret_cast<const float*>(d_arena + hdr.offset_steer_meta_tables);
    const size_t tau_elems =
        static_cast<size_t>(hdr.model_cfg.num_layers) * Qwen25Coder7BConfig::kMaxSteerRank;
    out_weights.d_layer_gain_table = out_weights.d_tau_table + tau_elems;

    out_weights.d_steer_vectors = (hdr.subspace_meta.rank_k > 0)
        ? reinterpret_cast<const uint16_t*>(d_arena + hdr.offset_steer_vectors)
        : nullptr;
    out_weights.d_embed_tokens =
        reinterpret_cast<const uint16_t*>(d_arena + hdr.offset_embed_tokens);
    out_weights.d_final_norm =
        reinterpret_cast<const uint16_t*>(d_arena + hdr.offset_final_norm);

    out_weights.layers.resize(hdr.model_cfg.num_layers);
    for (uint32_t l = 0; l < hdr.model_cfg.num_layers; ++l) {
        const uint8_t* d_layer_base =
            d_arena + hdr.offset_layers + static_cast<uint64_t>(l) * hdr.layer_stride_bytes;
        out_weights.layers[l] = Q4SteerHostFile::make_layer_view(
            d_layer_base, hdr.model_cfg, hdr.quant_meta.group_size, out_weights.layer_layout);
    }

    if (hdr.model_cfg.lm_head_quantized) {
        out_weights.lm_head_q4 = Q4SteerHostFile::make_q4_view(
            d_arena,
            hdr.offset_lm_head,
            nullptr,
            hdr.model_cfg.vocab_size,
            hdr.model_cfg.hidden_dim,
            hdr.quant_meta.group_size
        );
        out_weights.d_lm_head_fp16 = nullptr;
    } else {
        out_weights.lm_head_q4     = Q4LinearView{};
        out_weights.d_lm_head_fp16 = reinterpret_cast<const uint16_t*>(d_arena + hdr.offset_lm_head);
    }

    return true;
}

void free_q4steer_gpu(Q4SteerModelWeights& weights) {
    if (weights.d_arena != nullptr) {
        cudaFree(weights.d_arena);
    }
    weights = Q4SteerModelWeights{};
}

#endif // Q4STEER_CPU_ONLY

} // namespace q4steer
