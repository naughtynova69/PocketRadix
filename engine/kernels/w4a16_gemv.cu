#include "kernels.cuh"

// Milestone 3: W4A16 asymmetric RTN group-wise (group_size=128) GEMV kernel.
// Primary decode bottleneck (~85% of decode latency) and primary target for
// autonomous kernel evolution in optimizer/evolve_kernels.py (RQ4).

namespace q4steer {

cudaError_t launch_w4a16_gemv(
    const uint32_t* /*qweight*/,
    const __half*   /*scales*/,
    const __half*   /*zeros*/,
    const __half*   /*bias*/,
    const __half*   /*x*/,
    __half*         /*y*/,
    int             /*out_features*/,
    int             /*in_features*/,
    int             /*group_size*/,
    cudaStream_t    /*stream*/
) {
    return cudaErrorNotYetImplemented;
}

} // namespace q4steer
