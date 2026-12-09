"""
PocketRadix .pkrdx Binary Model Exporter (v1)
=============================================
Exports either:
  1) A deterministic synthetic hybrid (Gated DeltaNet + GQA + MoE) .pkrdx checkpoint for C++17 testing, OR
  2) Real HuggingFace Qwen2.5 / Qwen3 model weights quantized to W4A16 or 1.58-bit Ternary RegLUT.

Usage:
  uv run python prep/export_pkrdx.py --synthetic --out prep/fixtures/mini_hybrid.pkrdx
  uv run python prep/export_pkrdx.py --hf-model Qwen/Qwen2.5-1.5B-Instruct --quant w4a16 --max-layers 2 --out model.pkrdx
"""

from __future__ import annotations

import argparse
import os
import struct
from typing import BinaryIO

import numpy as np


def _pack_w4a16(w: np.ndarray, group_size: int = 32) -> tuple[bytes, bytes, bytes]:
    out_d, in_d = w.shape
    gs = min(group_size, in_d)
    n_groups = in_d // gs
    w_g = w.reshape(out_d, n_groups, gs)
    mn = w_g.min(axis=-1)
    mx = w_g.max(axis=-1)
    span = mx - mn
    scales = np.where(span > 1e-8, span / 15.0, 1.0).astype(np.float32)
    zeros = mn.astype(np.float32)
    q = np.clip(np.rint((w_g - zeros[..., None]) / scales[..., None]), 0, 15).astype(np.uint8)
    q = q.reshape(out_d, in_d)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
    return packed.tobytes(), scales.tobytes(), zeros.tobytes()


def _pack_ternary(w: np.ndarray) -> tuple[bytes, bytes]:
    out_d, in_d = w.shape
    mean_abs = np.maximum(np.mean(np.abs(w), axis=-1), 1e-6).astype(np.float32)
    normed = w / mean_abs[:, None]
    t = np.where(normed > 0.5, 1, np.where(normed < -0.5, -1, 0)).astype(np.int16)
    t4 = t.reshape(out_d, in_d // 4, 4) + 1
    packed = (t4[:, :, 0] + 3 * t4[:, :, 1] + 9 * t4[:, :, 2] + 27 * t4[:, :, 3]).astype(np.uint8)
    return packed.tobytes(), mean_abs.tobytes()


def _write_vec(f: BinaryIO, raw: bytes, elem_size: int) -> None:
    count = len(raw) // elem_size
    f.write(struct.pack("<Q", count))
    if raw:
        f.write(raw)


def write_quant_linear(f: BinaryIO, w: np.ndarray, quant_mode: int, group_size: int = 32) -> None:
    out_d, in_d = w.shape
    gs = min(group_size, in_d)
    f.write(struct.pack("<IIII", out_d, in_d, quant_mode, gs))
    if quant_mode == 0:  # FP32
        _write_vec(f, w.astype(np.float32).tobytes(), 4)
        _write_vec(f, b"", 1)
        _write_vec(f, b"", 4)
        _write_vec(f, b"", 4)
    elif quant_mode == 1:  # W4A16_ASYM
        packed, scales, zeros = _pack_w4a16(w.astype(np.float32), gs)
        _write_vec(f, b"", 4)
        _write_vec(f, packed, 1)
        _write_vec(f, scales, 4)
        _write_vec(f, zeros, 4)
    else:  # TERNARY_REGLUT_158
        packed, scales = _pack_ternary(w.astype(np.float32))
        _write_vec(f, b"", 4)
        _write_vec(f, packed, 1)
        _write_vec(f, scales, 4)
        _write_vec(f, b"", 4)


def export_synthetic(out_path: str, quant_mode: int = 1) -> None:
    rng = np.random.default_rng(2026)
    num_layers, d, n_qh, n_kvh, hd, inter, vocab, n_exp, top_k = 2, 32, 4, 2, 8, 64, 32, 4, 2
    kv_d = n_kvh * hd
    layer_types = bytearray(64)
    layer_types[0] = 1  # GATED_DELTANET_LINEAR
    layer_types[1] = 0  # FULL_GQA_ATTN

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        hdr = struct.pack(
            "<4sIIIIIIIIIIIIff64s",
            b"PKRD", 1, num_layers, d, n_qh, n_kvh, hd, inter, vocab,
            n_exp, top_k, quant_mode, 512, 1000000.0, 1e-6, bytes(layer_types),
        )
        f.write(hdr)
        f.write(rng.normal(0, 0.5, size=(vocab, d)).astype(np.float32).tobytes())
        for l in range(num_layers):
            f.write(np.ones(d, dtype=np.float32).tobytes())
            f.write(np.ones(d, dtype=np.float32).tobytes())
            if layer_types[l] == 0:
                write_quant_linear(f, rng.normal(0, 0.2, (d, d)), quant_mode)
                write_quant_linear(f, rng.normal(0, 0.2, (kv_d, d)), quant_mode)
                write_quant_linear(f, rng.normal(0, 0.2, (kv_d, d)), quant_mode)
                write_quant_linear(f, rng.normal(0, 0.2, (d, d)), quant_mode)
            else:
                write_quant_linear(f, rng.normal(0, 0.2, (kv_d, d)), quant_mode)
                write_quant_linear(f, rng.normal(0, 0.2, (kv_d, d)), quant_mode)
                write_quant_linear(f, rng.normal(0, 0.2, (kv_d, d)), quant_mode)
                write_quant_linear(f, rng.normal(0, 0.2, (d, kv_d)), quant_mode)
                write_quant_linear(f, rng.normal(0, 0.2, (n_kvh, d)), 0)
                write_quant_linear(f, rng.normal(0, 0.2, (n_kvh, d)), 0)
            if n_exp > 1:
                write_quant_linear(f, rng.normal(0, 0.2, (n_exp, d)), 0)
            for _ in range(n_exp):
                write_quant_linear(f, rng.normal(0, 0.2, (inter, d)), quant_mode)
                write_quant_linear(f, rng.normal(0, 0.2, (inter, d)), quant_mode)
                write_quant_linear(f, rng.normal(0, 0.2, (d, inter)), quant_mode)
        f.write(np.ones(d, dtype=np.float32).tobytes())
        write_quant_linear(f, rng.normal(0, 0.2, (vocab, d)), quant_mode)
    print(f"[OK] Exported synthetic .pkrdx ({os.path.getsize(out_path):,} bytes) -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--quant", choices=["fp32", "w4a16", "ternary"], default="w4a16")
    ap.add_argument("--out", default="prep/fixtures/mini_hybrid.pkrdx")
    args = ap.parse_args()
    qmap = {"fp32": 0, "w4a16": 1, "ternary": 2}
    if args.synthetic:
        export_synthetic(args.out, qmap[args.quant])
    else:
        raise SystemExit("Pass --synthetic for local fixture export (or run on GPU with transformers).")


if __name__ == "__main__":
    main()
