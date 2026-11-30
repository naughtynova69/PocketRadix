#pragma once

#include "config.h"

#include <cstddef>
#include <cstdint>

namespace q4steer {

// Contiguous FP16 KV cache layout:
//   k_cache, v_cache: [num_layers, max_seq_len, num_kv_heads, head_dim]
// For Qwen2.5-Coder-7B (L=28, kv_heads=4, head_dim=128):
//   57,344 bytes/token (~56 KB/tok) -> 8192 tokens = ~448 MB VRAM.
struct KVCache {
    uint16_t* d_k_cache    = nullptr;
    uint16_t* d_v_cache    = nullptr;
    uint32_t  num_layers   = Qwen25Coder7BConfig::kNumLayers;
    uint32_t  max_seq_len  = Qwen25Coder7BConfig::kDefaultMaxSeqLen;
    uint32_t  num_kv_heads = Qwen25Coder7BConfig::kNumKVHeads;
    uint32_t  head_dim     = Qwen25Coder7BConfig::kHeadDim;
    uint32_t  cur_seq_len  = 0;

    size_t total_elements() const {
        return static_cast<size_t>(num_layers) * max_seq_len * num_kv_heads * head_dim;
    }

    size_t bytes_per_buffer() const {
        return total_elements() * sizeof(uint16_t);
    }
};

} // namespace q4steer
