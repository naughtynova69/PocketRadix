# Optimization Prompt — NVIDIA Tesla T4 (`sm_75`, Turing)

## Hardware Profile
- Architecture: Turing (`sm_75`), 40 SMs, 16 GB GDDR6 VRAM, **300 GB/s HBM**, **4 MB L2 cache**
- NO native BF16 hardware Tensor Cores — use `FP16` (`__half` / `__half2`) storage with `FP32` accumulation.
- 65,536 32-bit registers per SM; 64 KB shared memory per SM.

## Optimization Priorities for W4A16 GEMV & Fused Steering
1. Coalesced 128-bit (`uint4` / `int4`) vectorized loads of packed INT4 nibbles.
2. Fast bitfield extraction + `__half2` FMA accumulation (`__hfma2` or FP32 FMA for strict `< 1e-2` accuracy).
3. Minimize register spills (0 bytes local spill) to maintain >= 50% occupancy across 40 SMs.
4. Keep steering basis `U_l` (~802 KB total) L2-resident; never add a second global read pass.
