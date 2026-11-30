#include "config.h"
#include "kernels.cuh"
#include "kv_cache.h"
#include "q4steer_format.h"

// Milestone 3: Full 28-layer Qwen2.5-Coder-7B W4A16 forward pass using the 6 modular CUDA kernels.
// Token-by-token prefill reusing w4a16_gemv.cu; post-MLP fused steering + RMSNorm at layer boundaries.
