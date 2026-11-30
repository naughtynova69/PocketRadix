#include "kernels.cuh"

// Milestone 3: In-place Rotary Positional Embeddings (theta = 1,000,000) + FP16 KV-cache append.

namespace q4steer {

cudaError_t launch_rope_kv_cache(
    __half*      /*q*/,
    __half*      /*k*/,
    __half*      /*v*/,
    __half*      /*k_cache*/,
    __half*      /*v_cache*/,
    int          /*pos*/,
    int          /*num_q_heads*/,
    int          /*num_kv_heads*/,
    int          /*head_dim*/,
    float        /*rope_theta*/,
    cudaStream_t /*stream*/
) {
    return cudaErrorNotYetImplemented;
}

} // namespace q4steer
