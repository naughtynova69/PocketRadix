#include "kernels.cuh"

// Milestone 3: Elementwise fused SwiGLU: out[i] = SiLU(gate[i]) * up[i] (FP16 IO, FP32 accumulation).

namespace q4steer {

cudaError_t launch_fused_swiglu(
    const __half* /*gate*/,
    const __half* /*up*/,
    __half*       /*out*/,
    int           /*n*/,
    cudaStream_t  /*stream*/
) {
    return cudaErrorNotYetImplemented;
}

} // namespace q4steer
