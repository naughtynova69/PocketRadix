# Optimization Prompt — NVIDIA L4 (`sm_89`, Ada Lovelace)

## Hardware Profile
- Architecture: Ada Lovelace (`sm_89`), 58 SMs, 24 GB GDDR6 VRAM, **300 GB/s HBM**, **48 MB L2 cache**
- Keep `FP16` (`__half` / `__half2`) storage + `FP32` accumulation for cross-architecture parity with `sm_75`.
- Massive 48 MB L2 cache allows keeping activations, KV cache, and all 28 steering subspaces permanently L2-hot.

## Optimization Priorities for W4A16 GEMV & Fused Steering
1. Maximize effective HBM bandwidth utilization toward the 300 GB/s roof via `uint4` loads and warp-specialized row reduction.
2. Exploit L2 persistence hints (`__ldg` / cache streaming) so weight matrices do not evict hot activations or `U_l`.
3. Maintain strict FP32 accumulation to guarantee 0% Top-1 greedy token flip rate.
