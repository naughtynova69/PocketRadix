#pragma once

#include <cstddef>
#include <cstdint>

namespace q4steer {

// Lightweight non-owning device view for W4A16 quantized linear weights.
struct Q4LinearView {
    const uint32_t* qweight;     // [out_features, in_features / 8]
    const uint16_t* scales;      // [out_features, in_features / group_size] (FP16)
    const uint16_t* zeros;       // [out_features, in_features / group_size] (FP16)
    const uint16_t* bias;        // [out_features] (FP16) or nullptr
    uint32_t        out_features;
    uint32_t        in_features;
    uint32_t        group_size;
};

// Lightweight non-owning view for FP16 1D/2D buffers.
struct HalfView {
    uint16_t* data;
    size_t    rows;
    size_t    cols;
};

} // namespace q4steer
