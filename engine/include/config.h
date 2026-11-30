#pragma once

#include <cstddef>
#include <cstdint>

namespace q4steer {

// Exact geometry for Qwen2.5-Coder-7B-Instruct (and drop-in compatible checkpoints:
// Qwen2.5-Coder-7B-Abliterated, DeepHat V2 / WhiteRabbitNeo 7B).
struct Qwen25Coder7BConfig {
    static constexpr uint32_t kNumLayers        = 28;
    static constexpr uint32_t kHiddenDim        = 3584;
    static constexpr uint32_t kNumQHeads        = 28;
    static constexpr uint32_t kNumKVHeads       = 4;
    static constexpr uint32_t kGQARatio         = kNumQHeads / kNumKVHeads; // 7:1
    static constexpr uint32_t kHeadDim          = 128;
    static constexpr uint32_t kIntermediateDim  = 18944;
    static constexpr uint32_t kVocabSize        = 152064;
    static constexpr float    kRopeTheta        = 1000000.0f;
    static constexpr float    kRmsNormEps       = 1e-6f;
    static constexpr bool     kQkvHasBias       = true;

    // Quantization & steering invariants
    static constexpr uint32_t kQuantGroupSize   = 128;
    static constexpr uint32_t kMaxSteerRank     = 4;

    // Default runtime allocations
    static constexpr uint32_t kDefaultMaxSeqLen         = 8192;
    static constexpr uint32_t kDefaultTelemetryCapacity = 4096;

    // Sanity checks on exact model geometry
    static_assert(kHiddenDim == kNumQHeads * kHeadDim, "hidden_dim must equal num_q_heads * head_dim");
    static_assert(kNumQHeads % kNumKVHeads == 0, "num_q_heads must be divisible by num_kv_heads");
    static_assert(kHiddenDim % kQuantGroupSize == 0, "hidden_dim must be divisible by quant group_size");
    static_assert(kIntermediateDim % kQuantGroupSize == 0, "intermediate_dim must be divisible by quant group_size");
    static_assert((kNumKVHeads * kHeadDim) % kQuantGroupSize == 0, "kv_dim must be divisible by quant group_size");
    static_assert(kHiddenDim % 2 == 0, "hidden_dim must be even for half2 vectorization");
};

} // namespace q4steer
