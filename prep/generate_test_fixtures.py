#!/usr/bin/env python3
"""
Generate deterministic FP32 reference fixtures for CUDA & CPU kernel unit tests.

Produces:
  prep/fixtures/fused_steer_rmsnorm_test.bin

Binary layout (little-endian):
  Header: uint32 magic (0x58494651 = "QFIX"), uint32 d, uint32 K, uint32 num_cases
  For each case:
    float32 alpha[4]
    uint32  mode[4]       (0=OFF, 1=CLAMPED_SUPPRESS, 2=AMPLIFY, 3=CLAMPED_AMPLIFY)
    float32 tau[4]
    float32 gain[4]
    float32 eps
    float32 x[d]
    float32 dx[d]
    float32 gamma[d]
    float32 U[K, d]       (strictly orthonormal via modified Gram-Schmidt in FP64)
    float32 h_out_ref[d]  (naive two-pass FP64 -> FP32 reference)
    float32 norm_ref[d]   (naive two-pass FP64 -> FP32 reference)
    float32 p_ref[4]      (exact dot products h . u_j)
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

MAGIC_QFIX = 0x58494651  # "QFIX"
MODE_OFF = 0
MODE_CLAMPED_SUPPRESS = 1
MODE_AMPLIFY = 2
MODE_CLAMPED_AMPLIFY = 3


def gram_schmidt_orthonormal(mat: np.ndarray) -> np.ndarray:
    """Modified Gram-Schmidt in FP64 ensuring ||U U^T - I||_max < 1e-12."""
    u = mat.astype(np.float64).copy()
    k = u.shape[0]
    for i in range(k):
        for j in range(i):
            u[i] -= np.dot(u[i], u[j]) * u[j]
        norm = np.linalg.norm(u[i])
        if norm < 1e-12:
            raise ValueError(f"Degenerate vector at axis {i}")
        u[i] /= norm

    gram = u @ u.T
    ortho_err = np.max(np.abs(gram - np.eye(k)))
    assert ortho_err < 1e-12, f"Orthonormality failed: {ortho_err}"
    return u


def naive_two_pass_reference(
    x_f16: np.ndarray,
    dx_f16: np.ndarray,
    gamma_f16: np.ndarray,
    u_f16: np.ndarray,
    alpha: list[float],
    mode: list[int],
    tau: list[float],
    gain: list[float],
    eps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact two-pass FP64 reference from FP16-quantized inputs (no norm shortcut)."""
    x = x_f16.astype(np.float64)
    dx = dx_f16.astype(np.float64)
    gamma = gamma_f16.astype(np.float64)
    u = u_f16.astype(np.float64)

    h = x + dx
    k = u.shape[0]
    p = np.zeros(4, dtype=np.float64)
    c = np.zeros(4, dtype=np.float64)

    for j in range(k):
        p[j] = float(np.dot(h, u[j]))
        eff = float(alpha[j]) * float(gain[j])
        if mode[j] == MODE_CLAMPED_SUPPRESS:
            c[j] = (-eff * p[j]) if (p[j] > tau[j]) else 0.0
        elif mode[j] == MODE_AMPLIFY:
            c[j] = eff
        elif mode[j] == MODE_CLAMPED_AMPLIFY:
            c[j] = eff if (p[j] < tau[j]) else 0.0
        else:
            c[j] = 0.0

    h_prime = h.copy()
    for j in range(k):
        h_prime += c[j] * u[j]

    # Explicit second pass: compute ||h'||^2 directly from h'
    rms = np.sqrt(np.mean(h_prime * h_prime) + eps)
    norm_out = (h_prime / rms) * gamma

    # Cross-check the single-pass norm identity in FP64 on the exact FP64 basis
    norm_sq_shortcut = float(np.dot(h, h)) + sum(
        2.0 * c[j] * p[j] + c[j] * c[j] for j in range(k)
    )
    norm_sq_exact = float(np.dot(h_prime, h_prime))
    rel_err = abs(norm_sq_shortcut - norm_sq_exact) / max(1.0, norm_sq_exact)
    assert rel_err < 1e-3, f"Single-pass norm identity mismatch under FP16 U: rel_err={rel_err}"

    return h_prime.astype(np.float32), norm_out.astype(np.float32), p.astype(np.float32)


def generate_fixtures(out_path: Path, d: int = 3584, k: int = 4, seed: int = 2026) -> None:
    rng = np.random.default_rng(seed)
    eps = 1e-6

    u_fp64 = gram_schmidt_orthonormal(rng.standard_normal((k, d)))
    u_f16 = u_fp64.astype(np.float16)

    cases = [
        {
            "name": "alpha_zero_unsteered_parity",
            "alpha": [0.0, 0.0, 0.0, 0.0],
            "mode": [MODE_CLAMPED_SUPPRESS, MODE_AMPLIFY, MODE_AMPLIFY, MODE_CLAMPED_AMPLIFY],
            "tau": [0.0, 0.0, 0.0, 0.0],
            "gain": [1.0, 1.0, 1.0, 1.0],
        },
        {
            "name": "rank4_mixed_suppress_and_amplify",
            "alpha": [1.0, 2.0, 1.5, 0.75],
            "mode": [MODE_CLAMPED_SUPPRESS, MODE_AMPLIFY, MODE_CLAMPED_SUPPRESS, MODE_CLAMPED_AMPLIFY],
            "tau": [-50.0, 0.0, 50.0, 50.0],  # axis 0 triggers, axis 2 skips, axis 3 triggers
            "gain": [1.0, 1.0, 1.0, 0.5],
        },
        {
            "name": "clamped_suppress_below_threshold_untouched",
            "alpha": [1.0, 0.0, 0.0, 0.0],
            "mode": [MODE_CLAMPED_SUPPRESS, MODE_OFF, MODE_OFF, MODE_OFF],
            "tau": [1e4, 0.0, 0.0, 0.0],  # guaranteed p_0 <= tau_0 -> c_0 == 0
            "gain": [1.0, 1.0, 1.0, 1.0],
        },
        {
            "name": "layer_gain_zero_masked_off",
            "alpha": [1.0, 2.0, 3.0, 4.0],
            "mode": [MODE_CLAMPED_SUPPRESS, MODE_AMPLIFY, MODE_AMPLIFY, MODE_CLAMPED_AMPLIFY],
            "tau": [-50.0, 0.0, 0.0, 50.0],
            "gain": [0.0, 0.0, 0.0, 0.0],  # layer masked off -> c == 0, telemetry still active
        },
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<IIII", MAGIC_QFIX, d, k, len(cases)))

        for idx, cfg in enumerate(cases):
            x_f16 = rng.standard_normal(d).astype(np.float16)
            dx_f16 = (0.25 * rng.standard_normal(d)).astype(np.float16)
            gamma_f16 = rng.uniform(0.5, 1.5, size=d).astype(np.float16)

            h_ref, n_ref, p_ref = naive_two_pass_reference(
                x_f16, dx_f16, gamma_f16, u_f16,
                cfg["alpha"], cfg["mode"], cfg["tau"], cfg["gain"], eps,
            )

            f.write(struct.pack("<4f", *cfg["alpha"]))
            f.write(struct.pack("<4I", *cfg["mode"]))
            f.write(struct.pack("<4f", *cfg["tau"]))
            f.write(struct.pack("<4f", *cfg["gain"]))
            f.write(struct.pack("<f", eps))

            f.write(x_f16.astype(np.float32).tobytes())
            f.write(dx_f16.astype(np.float32).tobytes())
            f.write(gamma_f16.astype(np.float32).tobytes())
            f.write(u_f16.astype(np.float32).tobytes())
            f.write(h_ref.tobytes())
            f.write(n_ref.tobytes())
            f.write(p_ref.tobytes())

            print(
                f"  case {idx} ({cfg['name']}): "
                f"p={np.round(p_ref, 4).tolist()} ||n_ref||={np.linalg.norm(n_ref):.3f}"
            )

    print(f"Wrote {len(cases)} fixtures (d={d}, K={k}) -> {out_path} ({out_path.stat().st_size} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic kernel verification fixtures.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("prep/fixtures/fused_steer_rmsnorm_test.bin"),
        help="Output binary fixture path",
    )
    parser.add_argument("--d", type=int, default=3584, help="Hidden dimension (Qwen2.5-Coder-7B = 3584)")
    parser.add_argument("--k", type=int, default=4, help="Subspace rank (<= 4)")
    args = parser.parse_args()
    generate_fixtures(args.out, d=args.d, k=args.k)


if __name__ == "__main__":
    main()
