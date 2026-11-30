#include "kernels.cuh"

// Milestone 3: Single-query Grouped-Query Attention (28 Q heads, 4 KV heads, 7:1 ratio, head_dim=128).

namespace q4steer {

cudaError_t launch_gqa_flash_decode(
    const __half* /*q*/,
    const __half* /*k_cache*/,
    const __half* /*v_cache*/,
    __half*       /*attn_out*/,
    int           /*seq_len*/,
    int           /*num_q_heads*/,
    int           /*num_kv_heads*/,
    int           /*head_dim*/,
    cudaStream_t  /*stream*/
) {
    return cudaErrorNotYetImplemented;
}

} // namespace q4steer
