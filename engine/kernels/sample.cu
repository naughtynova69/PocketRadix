#include "kernels.cuh"

// Milestone 3: Greedy argmax (benchmarking/parity gate) and top-p sampling (live demo).

namespace q4steer {

cudaError_t launch_sample_argmax(
    const __half* /*logits*/,
    int*          /*out_token_id*/,
    int           /*vocab_size*/,
    cudaStream_t  /*stream*/
) {
    return cudaErrorNotYetImplemented;
}

} // namespace q4steer
