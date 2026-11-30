#!/usr/bin/env python3
"""
Unit tests for prep/export_q4steer.py:
  1. 256-byte Q4SteerHeader packing & unpacking exactness
  2. align64 offsets vs engine/include/q4steer_format.h formulas
     (including exact Qwen2.5-Coder-7B layer_stride=123,829,248 & ~4.514 GB total size)
  3. Nibble pack/unpack exactness (LSB-first 8 nibbles per uint32)
  4. --dry-run-synthetic full round-trip + ref.bin sanity check
"""

from __future__ import annotations

import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

_PREP_DIR = Path(__file__).resolve().parent
if str(_PREP_DIR) not in sys.path:
    sys.path.insert(0, str(_PREP_DIR))

from export_q4steer import (  # noqa: E402
    EXT_MODE_W4A16,
    HEADER_STRUCT,
    MAX_STEER_RANK,
    Q4STEER_ALIGNMENT,
    Q4STEER_HEADER_BYTES,
    Q4STEER_MAGIC,
    Q4STEER_VERSION,
    REF_BIN_MAGIC,
    ModelConfig,
    align64,
    compute_file_offsets,
    compute_layer_layout,
    dequantize_w4a16_numpy,
    pack_header,
    q4_tensor_bytes,
    quantize_w4a16_rtn_numpy,
)


def test_header_packing_256b() -> None:
    cfg = ModelConfig(
        num_layers=28,
        hidden_dim=3584,
        num_q_heads=28,
        num_kv_heads=4,
        head_dim=128,
        intermediate_dim=18944,
        vocab_size=152064,
        qkv_has_bias=1,
        rope_theta=1000000.0,
        rms_norm_eps=1e-6,
        embed_dtype=0,
        lm_head_quantized=1,
        group_size=128,
    )
    raw, offsets = pack_header(cfg, rank_k=3, extraction_mode=EXT_MODE_W4A16)
    assert len(raw) == Q4STEER_HEADER_BYTES == 256

    fields = HEADER_STRUCT.unpack(raw)
    assert fields[0] == Q4STEER_MAGIC
    assert fields[1] == Q4STEER_VERSION
    assert fields[2] == 256
    assert fields[4] == offsets["total_file_bytes"]
    # ModelConfig checks
    assert fields[5] == 28       # num_layers
    assert fields[6] == 3584     # hidden_dim
    assert fields[7] == 28       # num_q_heads
    assert fields[8] == 4        # num_kv_heads
    assert fields[9] == 128      # head_dim
    assert fields[10] == 18944   # intermediate_dim
    assert fields[11] == 152064  # vocab_size
    assert fields[12] == 1       # qkv_has_bias
    assert abs(fields[13] - 1000000.0) < 1e-3
    assert abs(fields[14] - 1e-6) < 1e-12
    assert fields[16] == 1       # lm_head_quantized
    # Offsets are all 64-byte aligned
    for k, v in offsets.items():
        assert v % Q4STEER_ALIGNMENT == 0, f"{k}={v} is not 64-byte aligned"


def test_qwen25_7b_exact_offsets() -> None:
    cfg = ModelConfig(
        num_layers=28,
        hidden_dim=3584,
        num_q_heads=28,
        num_kv_heads=4,
        head_dim=128,
        intermediate_dim=18944,
        vocab_size=152064,
        qkv_has_bias=1,
        rope_theta=1000000.0,
        rms_norm_eps=1e-6,
        embed_dtype=0,
        lm_head_quantized=1,
        group_size=128,
    )
    ll = compute_layer_layout(cfg)
    assert ll.total_layer_bytes == 123_829_248, f"Unexpected layer_stride: {ll.total_layer_bytes}"

    offsets = compute_file_offsets(cfg, rank_k=3)
    assert offsets["layer_stride_bytes"] == 123_829_248
    total_gib = offsets["total_file_bytes"] / (1024**3)
    assert abs(total_gib - 4.514) < 0.01, f"Unexpected total_file_bytes: {offsets['total_file_bytes']} ({total_gib:.4f} GiB)"
    print(f"  [OK] Qwen2.5-7B layout: layer_stride={ll.total_layer_bytes:,} B, total={total_gib:.4f} GiB")


def test_nibble_pack_unpack_exactness() -> None:
    rng = np.random.default_rng(12345)
    # 1. Exact integer grid [0..15] with scale=1, zp=0
    w_grid = np.tile(np.arange(16, dtype=np.float32), (4, 16))  # [4, 256]
    qw, sc, zp = quantize_w4a16_rtn_numpy(w_grid, group_size=128)
    assert qw.shape == (4, 32) and qw.dtype == np.uint32
    assert sc.shape == (4, 2) and sc.dtype == np.float16
    assert zp.shape == (4, 2) and zp.dtype == np.float16
    # Verify LSB-first packing: word 0 has nibbles 0..7 => 0x76543210, word 1 has 8..15 => 0xFEDCBA98
    assert int(qw[0, 0]) == 0x76543210, f"Got {hex(int(qw[0, 0]))}"
    assert int(qw[0, 1]) == 0xFEDCBA98, f"Got {hex(int(qw[0, 1]))}"
    deq = dequantize_w4a16_numpy(qw, sc, zp, group_size=128)
    assert np.max(np.abs(deq - w_grid)) == 0.0

    # 2. Random Gaussian weights round-trip
    w_rand = (rng.standard_normal((16, 256)) * 0.1).astype(np.float32)
    qw2, sc2, zp2 = quantize_w4a16_rtn_numpy(w_rand, group_size=128)
    deq2 = dequantize_w4a16_numpy(qw2, sc2, zp2, group_size=128)
    # Max error bounded by half a quantization step
    max_step = float(np.max(sc2.astype(np.float32)))
    max_err = float(np.max(np.abs(deq2 - w_rand)))
    assert max_err <= max_step * 0.55 + 1e-5, f"max_err={max_err}, max_step={max_step}"
    print(f"  [OK] Nibble pack/unpack exactness (LSB-first verified, random max_err={max_err:.5f})")


def test_dry_run_synthetic_roundtrip() -> None:
    script = _PREP_DIR / "export_q4steer.py"
    with tempfile.TemporaryDirectory() as td:
        out_q4 = Path(td) / "mini.q4steer"
        out_ref = Path(td) / "mini_ref.bin"
        subprocess.run(
            [
                sys.executable,
                str(script),
                "--dry-run-synthetic",
                "--out",
                str(out_q4),
                "--ref-out",
                str(out_ref),
            ],
            check=True,
        )

        assert out_q4.exists()
        raw_hdr = out_q4.read_bytes()[:256]
        fields = HEADER_STRUCT.unpack(raw_hdr)
        total_bytes = fields[4]
        assert out_q4.stat().st_size == total_bytes, (
            f"File size {out_q4.stat().st_size} != header total_file_bytes {total_bytes}"
        )
        assert fields[0] == Q4STEER_MAGIC
        assert fields[5] == 2    # num_layers
        assert fields[6] == 256  # hidden_dim
        assert fields[7] == 4    # num_q_heads
        assert fields[8] == 2    # num_kv_heads
        assert fields[9] == 64   # head_dim
        assert fields[10] == 512 # intermediate_dim
        assert fields[11] == 512 # vocab_size
        assert fields[29] == 3   # rank_k

        # Verify ref.bin format and contents
        assert out_ref.exists()
        ref_bytes = out_ref.read_bytes()
        magic, n_prompt, vocab_size, hidden_dim = struct.unpack_from("<4I", ref_bytes, 0)
        assert magic == REF_BIN_MAGIC
        assert n_prompt == 4
        assert vocab_size == 512
        assert hidden_dim == 256

        prompt_toks = list(struct.unpack_from("<4i", ref_bytes, 16))
        assert prompt_toks == [1, 17, 42, 7]

        next_unsteered, next_steered = struct.unpack_from("<2i", ref_bytes, 32)
        logits_unsteered = np.frombuffer(ref_bytes, dtype="<f4", count=vocab_size, offset=40)
        logits_steered = np.frombuffer(ref_bytes, dtype="<f4", count=vocab_size, offset=40 + vocab_size * 4)

        assert np.all(np.isfinite(logits_unsteered))
        assert np.all(np.isfinite(logits_steered))
        assert int(np.argmax(logits_unsteered)) == next_unsteered
        assert int(np.argmax(logits_steered)) == next_steered
        diff = float(np.max(np.abs(logits_steered - logits_unsteered)))
        assert diff > 1e-3, f"Steering had negligible effect on logits (max_diff={diff})"
        print(
            f"  [OK] Synthetic round-trip: {total_bytes:,} B, "
            f"unsteered_tok={next_unsteered}, steered_tok={next_steered}, max_logit_diff={diff:.4f}"
        )


def main() -> None:
    test_header_packing_256b()
    test_qwen25_7b_exact_offsets()
    test_nibble_pack_unpack_exactness()
    test_dry_run_synthetic_roundtrip()
    print("ALL EXPORT_Q4STEER TESTS PASSED.")


if __name__ == "__main__":
    main()
