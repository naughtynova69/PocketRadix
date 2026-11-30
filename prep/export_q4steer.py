#!/usr/bin/env python3
"""
Export HuggingFace Qwen2.5-Coder-7B (or synthetic mini model) to .q4steer (Version 1).

Matches engine/include/q4steer_format.h byte-for-byte:
  - 256-byte little-endian Q4SteerHeader (magic "Q4ST", version 1)
  - 64-byte aligned sections and 64-byte aligned sub-arrays inside each W4A16 tensor
  - Exact asymmetric RTN W4A16 (group_size=128) matching prep/extract_subspace.py
  - Streaming shard-by-shard safetensors reader for low CPU RAM on Kaggle T4

Usage:
  # Synthetic mini model + FP32 reference forward pass for engine unit tests:
  python prep/export_q4steer.py --dry-run-synthetic --out tmp_mini.q4steer --ref-out tmp_ref.bin

  # Full Qwen2.5-Coder-7B-Instruct export with W4A16-matched steering subspace:
  python prep/export_q4steer.py \
      --model Qwen/Qwen2.5-Coder-7B-Instruct \
      --subspace results/subspace/subspace_w4a16.npz \
      --out model.q4steer
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

Q4STEER_MAGIC = b"Q4ST"
Q4STEER_VERSION = 1
Q4STEER_HEADER_BYTES = 256
Q4STEER_ALIGNMENT = 64
MAX_STEER_RANK = 4
DEFAULT_GROUP_SIZE = 128

REF_BIN_MAGIC = 0x52454633  # "REF3"

# Enums matching engine/include/q4steer_format.h
STEER_MODE_OFF = 0
STEER_MODE_CLAMPED_SUPPRESS = 1
STEER_MODE_AMPLIFY = 2
STEER_MODE_CLAMPED_AMPLIFY = 3

QUANT_SCHEME_W4A16_ASYM_RTN = 1

EXT_MODE_NONE = 0
EXT_MODE_FP16 = 1
EXT_MODE_W4A16 = 2

SITE_MODE_POST_MLP_LAYER_BOUNDARY = 0

# Struct format for Q4SteerHeader (256 bytes, little-endian)
# Prefix: 4s I I I Q (24 bytes)
# ModelConfig: 8I 2f 2I 4I (64 bytes)
# QuantMeta: 6I 2I (32 bytes)
# SubspaceMeta: 5I 4B 2I (32 bytes)
# Offsets: 7Q 6Q (104 bytes)
HEADER_STRUCT = struct.Struct("<4sIIIQ8I2f2I4I6I2I5I4B2I7Q6Q")
assert HEADER_STRUCT.size == Q4STEER_HEADER_BYTES


def align64(v: int) -> int:
    return (v + (Q4STEER_ALIGNMENT - 1)) & ~(Q4STEER_ALIGNMENT - 1)


def q4_qweight_bytes(out_features: int, in_features: int) -> int:
    return out_features * (in_features // 8) * 4


def q4_scales_bytes(out_features: int, in_features: int, group_size: int) -> int:
    return out_features * (in_features // group_size) * 2


def q4_zeros_bytes(out_features: int, in_features: int, group_size: int) -> int:
    return out_features * (in_features // group_size) * 2


def q4_tensor_bytes(out_features: int, in_features: int, group_size: int) -> int:
    return (
        align64(q4_qweight_bytes(out_features, in_features))
        + align64(q4_scales_bytes(out_features, in_features, group_size))
        + align64(q4_zeros_bytes(out_features, in_features, group_size))
    )


@dataclass
class ModelConfig:
    num_layers: int
    hidden_dim: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_dim: int
    vocab_size: int
    qkv_has_bias: int = 1
    rope_theta: float = 1000000.0
    rms_norm_eps: float = 1e-6
    embed_dtype: int = 0
    lm_head_quantized: int = 1
    group_size: int = DEFAULT_GROUP_SIZE


@dataclass
class LayerLayout:
    off_input_ln: int
    off_post_attn_ln: int
    off_q_proj: int
    off_q_bias: int
    off_k_proj: int
    off_k_bias: int
    off_v_proj: int
    off_v_bias: int
    off_o_proj: int
    off_gate_proj: int
    off_up_proj: int
    off_down_proj: int
    total_layer_bytes: int


def compute_layer_layout(cfg: ModelConfig) -> LayerLayout:
    cur = 0
    d = cfg.hidden_dim
    kv = cfg.num_kv_heads * cfg.head_dim
    mlp = cfg.intermediate_dim
    g = cfg.group_size

    off_input_ln = cur
    cur += align64(d * 2)

    off_post_attn_ln = cur
    cur += align64(d * 2)

    off_q_proj = cur
    cur += q4_tensor_bytes(d, d, g)

    off_q_bias = cur
    if cfg.qkv_has_bias:
        cur += align64(d * 2)

    off_k_proj = cur
    cur += q4_tensor_bytes(kv, d, g)

    off_k_bias = cur
    if cfg.qkv_has_bias:
        cur += align64(kv * 2)

    off_v_proj = cur
    cur += q4_tensor_bytes(kv, d, g)

    off_v_bias = cur
    if cfg.qkv_has_bias:
        cur += align64(kv * 2)

    off_o_proj = cur
    cur += q4_tensor_bytes(d, d, g)

    off_gate_proj = cur
    cur += q4_tensor_bytes(mlp, d, g)

    off_up_proj = cur
    cur += q4_tensor_bytes(mlp, d, g)

    off_down_proj = cur
    cur += q4_tensor_bytes(d, mlp, g)

    return LayerLayout(
        off_input_ln=off_input_ln,
        off_post_attn_ln=off_post_attn_ln,
        off_q_proj=off_q_proj,
        off_q_bias=off_q_bias,
        off_k_proj=off_k_proj,
        off_k_bias=off_k_bias,
        off_v_proj=off_v_proj,
        off_v_bias=off_v_bias,
        off_o_proj=off_o_proj,
        off_gate_proj=off_gate_proj,
        off_up_proj=off_up_proj,
        off_down_proj=off_down_proj,
        total_layer_bytes=align64(cur),
    )


def compute_file_offsets(cfg: ModelConfig, rank_k: int) -> dict[str, int]:
    cur = align64(Q4STEER_HEADER_BYTES)

    offset_steer_meta_tables = cur
    meta_table_bytes = 2 * cfg.num_layers * MAX_STEER_RANK * 4
    cur += align64(meta_table_bytes)

    offset_steer_vectors = cur
    u_bytes = cfg.num_layers * rank_k * cfg.hidden_dim * 2
    cur += align64(u_bytes)

    offset_embed_tokens = cur
    embed_bytes = cfg.vocab_size * cfg.hidden_dim * 2
    cur += align64(embed_bytes)

    ll = compute_layer_layout(cfg)
    offset_layers = cur
    layer_stride_bytes = ll.total_layer_bytes
    cur += cfg.num_layers * layer_stride_bytes

    offset_final_norm = cur
    cur += align64(cfg.hidden_dim * 2)

    offset_lm_head = cur
    if cfg.lm_head_quantized:
        lm_head_bytes = q4_tensor_bytes(cfg.vocab_size, cfg.hidden_dim, cfg.group_size)
    else:
        lm_head_bytes = align64(cfg.vocab_size * cfg.hidden_dim * 2)
    cur += lm_head_bytes

    return {
        "offset_steer_meta_tables": offset_steer_meta_tables,
        "offset_steer_vectors": offset_steer_vectors,
        "offset_embed_tokens": offset_embed_tokens,
        "offset_layers": offset_layers,
        "offset_final_norm": offset_final_norm,
        "offset_lm_head": offset_lm_head,
        "layer_stride_bytes": layer_stride_bytes,
        "total_file_bytes": cur,
    }


def pack_header(
    cfg: ModelConfig,
    rank_k: int,
    extraction_mode: int,
    default_modes: tuple[int, int, int, int] = (
        STEER_MODE_CLAMPED_SUPPRESS,
        STEER_MODE_AMPLIFY,
        STEER_MODE_AMPLIFY,
        STEER_MODE_OFF,
    ),
    orthonormal_verified: int | None = None,
    flags: int = 0,
) -> tuple[bytes, dict[str, int]]:
    offsets = compute_file_offsets(cfg, rank_k)
    if orthonormal_verified is None:
        orthonormal_verified = 1 if rank_k > 0 else 0

    header_bytes = HEADER_STRUCT.pack(
        Q4STEER_MAGIC,
        Q4STEER_VERSION,
        Q4STEER_HEADER_BYTES,
        flags,
        offsets["total_file_bytes"],
        # ModelConfig (16 fields)
        cfg.num_layers,
        cfg.hidden_dim,
        cfg.num_q_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.intermediate_dim,
        cfg.vocab_size,
        cfg.qkv_has_bias,
        float(cfg.rope_theta),
        float(cfg.rms_norm_eps),
        cfg.embed_dtype,
        cfg.lm_head_quantized,
        0, 0, 0, 0,
        # QuantMeta (8 fields)
        QUANT_SCHEME_W4A16_ASYM_RTN,
        cfg.group_size,
        4,  # bits
        0,  # nibble_order (LSB-first)
        0,  # scale_dtype (FP16)
        0,  # zp_dtype (FP16)
        0, 0,
        # SubspaceMeta (11 fields: 5I 4B 2I)
        rank_k,
        MAX_STEER_RANK,
        SITE_MODE_POST_MLP_LAYER_BOUNDARY,
        orthonormal_verified,
        extraction_mode,
        default_modes[0],
        default_modes[1],
        default_modes[2],
        default_modes[3],
        0, 0,
        # Offsets (13 fields: 7Q 6Q)
        offsets["offset_steer_meta_tables"],
        offsets["offset_steer_vectors"],
        offsets["offset_embed_tokens"],
        offsets["offset_layers"],
        offsets["offset_final_norm"],
        offsets["offset_lm_head"],
        offsets["layer_stride_bytes"],
        0, 0, 0, 0, 0, 0,
    )
    return header_bytes, offsets


def quantize_w4a16_rtn_numpy(
    weight: np.ndarray,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact asymmetric RTN W4A16 quantization matching extract_subspace.py:
      w_min, w_max per group of `group_size` along in_features
      scale = fp16(clamp((w_max - w_min) / 15, min=1e-8))  (clamped >= 1e-7 in fp32)
      zp    = fp16(clamp(round(-w_min / scale_f16), 0, 15))
      q     = clamp(round(w / scale_f16 + zp_f16), 0, 15)
    Packs 8 unsigned 4-bit nibbles LSB-first per uint32 along in_features.
    Returns (qweight[out, in//8] uint32, scales[out, in//g] float16, zeros[out, in//g] float16).
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {weight.shape}")
    out_f, in_f = weight.shape
    if in_f % group_size != 0:
        raise ValueError(f"in_features={in_f} not divisible by group_size={group_size}")
    if in_f % 8 != 0:
        raise ValueError(f"in_features={in_f} not divisible by 8")

    w = np.ascontiguousarray(weight, dtype=np.float32).reshape(out_f, in_f // group_size, group_size)
    w_min = w.min(axis=-1, keepdims=True)
    w_max = w.max(axis=-1, keepdims=True)

    scale_f32 = np.maximum((w_max - w_min) / 15.0, 1e-8)
    scale_f16_f32 = np.maximum(scale_f32.astype(np.float16).astype(np.float32), 1e-7)
    scale_fp16 = scale_f16_f32.astype(np.float16)

    zp_f32 = np.clip(np.rint(-w_min / scale_f16_f32), 0.0, 15.0)
    zp_fp16 = zp_f32.astype(np.float16)
    zp_f16_f32 = zp_fp16.astype(np.float32)

    q = np.clip(np.rint(w / scale_f16_f32 + zp_f16_f32), 0.0, 15.0).astype(np.uint32)
    q_nibbles = q.reshape(out_f, in_f // 8, 8)
    shifts = np.arange(8, dtype=np.uint32) * 4
    qweight = np.bitwise_or.reduce(q_nibbles << shifts, axis=-1).astype(np.uint32)

    scales = np.ascontiguousarray(scale_fp16.reshape(out_f, in_f // group_size))
    zeros = np.ascontiguousarray(zp_fp16.reshape(out_f, in_f // group_size))
    return np.ascontiguousarray(qweight), scales, zeros


def dequantize_w4a16_numpy(
    qweight: np.ndarray,
    scales: np.ndarray,
    zeros: np.ndarray,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> np.ndarray:
    """Dequantize packed W4A16 (qweight, scales, zeros) to float32 [out_f, in_f]."""
    out_f, packed_in = qweight.shape
    in_f = packed_in * 8
    shifts = np.arange(8, dtype=np.uint32) * 4
    q = ((qweight[:, :, None] >> shifts[None, None, :]) & 0xF).reshape(out_f, in_f // group_size, group_size)
    s = scales.astype(np.float32)[:, :, None]
    z = zeros.astype(np.float32)[:, :, None]
    return ((q.astype(np.float32) - z) * s).reshape(out_f, in_f)


def _write_aligned(f, data: bytes) -> int:
    f.write(data)
    rem = len(data) % Q4STEER_ALIGNMENT
    if rem != 0:
        pad = Q4STEER_ALIGNMENT - rem
        f.write(b"\x00" * pad)
        return len(data) + pad
    return len(data)


def _write_fp16_tensor(f, arr: np.ndarray) -> int:
    raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
    return _write_aligned(f, raw)


def _write_q4_tensor(f, weight: np.ndarray, group_size: int) -> tuple[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    qw, sc, zp = quantize_w4a16_rtn_numpy(weight, group_size=group_size)
    written = 0
    written += _write_aligned(f, np.ascontiguousarray(qw, dtype="<u4").tobytes())
    written += _write_aligned(f, np.ascontiguousarray(sc, dtype="<f2").tobytes())
    written += _write_aligned(f, np.ascontiguousarray(zp, dtype="<f2").tobytes())
    return written, (qw, sc, zp)


def load_subspace_npz(
    subspace_path: Path | None,
    num_layers: int,
    hidden_dim: int,
) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load subspace .npz saved by extract_subspace.py.
    Returns (rank_k, extraction_mode, tau[L, 4] f32, layer_gain[L, 4] f32, U[L, k, d] f16).
    """
    if subspace_path is None:
        tau = np.zeros((num_layers, MAX_STEER_RANK), dtype=np.float32)
        layer_gain = np.zeros((num_layers, MAX_STEER_RANK), dtype=np.float32)
        u_fp16 = np.zeros((num_layers, 0, hidden_dim), dtype=np.float16)
        return 0, EXT_MODE_NONE, tau, layer_gain, u_fp16

    data = np.load(subspace_path)
    u_fp16 = np.ascontiguousarray(data["U_fp16"], dtype=np.float16)
    tau = np.ascontiguousarray(data["tau"], dtype=np.float32)
    layer_gain = np.ascontiguousarray(data["layer_gain"], dtype=np.float32)
    mode_arr = data["mode"] if "mode" in data else np.array(["w4a16"])
    mode_str = str(mode_arr[0]).lower()
    ext_mode = EXT_MODE_W4A16 if mode_str == "w4a16" else (EXT_MODE_FP16 if mode_str == "fp16" else EXT_MODE_NONE)

    if u_fp16.shape[0] != num_layers or u_fp16.shape[2] != hidden_dim:
        raise ValueError(
            f"Subspace U_fp16 shape {u_fp16.shape} does not match model (L={num_layers}, d={hidden_dim})"
        )
    rank_k = int(u_fp16.shape[1])
    if rank_k > MAX_STEER_RANK:
        raise ValueError(f"rank_k={rank_k} exceeds MAX_STEER_RANK={MAX_STEER_RANK}")
    if tau.shape != (num_layers, MAX_STEER_RANK) or layer_gain.shape != (num_layers, MAX_STEER_RANK):
        raise ValueError(f"tau/layer_gain shape mismatch: tau={tau.shape}, layer_gain={layer_gain.shape}")
    return rank_k, ext_mode, tau, layer_gain, u_fp16


def write_q4steer_file(
    out_path: Path,
    cfg: ModelConfig,
    rank_k: int,
    extraction_mode: int,
    tau: np.ndarray,
    layer_gain: np.ndarray,
    u_fp16: np.ndarray,
    get_tensor: Callable[[str], np.ndarray],
) -> dict[str, int]:
    """Stream tensors from `get_tensor(hf_name)` and write an exact .q4steer binary."""
    header_bytes, offsets = pack_header(cfg, rank_k=rank_k, extraction_mode=extraction_mode)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("wb") as f:
        # [0] Header (256 bytes, already 64-byte aligned)
        f.write(header_bytes)
        assert f.tell() == offsets["offset_steer_meta_tables"]

        # [1] Subspace metadata tables: tau[L][4] + layer_gain[L][4] (float32)
        meta_raw = (
            np.ascontiguousarray(tau, dtype="<f4").tobytes()
            + np.ascontiguousarray(layer_gain, dtype="<f4").tobytes()
        )
        _write_aligned(f, meta_raw)
        assert f.tell() == offsets["offset_steer_vectors"]

        # [2] Orthonormal steering subspace basis: U[L][rank_k][d] (FP16)
        if rank_k > 0:
            _write_fp16_tensor(f, u_fp16)
        assert f.tell() == offsets["offset_embed_tokens"]

        # [3] Token embeddings (FP16)
        _write_fp16_tensor(f, get_tensor("model.embed_tokens.weight"))
        assert f.tell() == offsets["offset_layers"]

        # [4] Contiguous per-layer weights
        g = cfg.group_size
        for l in range(cfg.num_layers):
            layer_start = f.tell()
            prefix = f"model.layers.{l}"

            _write_fp16_tensor(f, get_tensor(f"{prefix}.input_layernorm.weight"))
            _write_fp16_tensor(f, get_tensor(f"{prefix}.post_attention_layernorm.weight"))

            _write_q4_tensor(f, get_tensor(f"{prefix}.self_attn.q_proj.weight"), g)
            if cfg.qkv_has_bias:
                _write_fp16_tensor(f, get_tensor(f"{prefix}.self_attn.q_proj.bias"))

            _write_q4_tensor(f, get_tensor(f"{prefix}.self_attn.k_proj.weight"), g)
            if cfg.qkv_has_bias:
                _write_fp16_tensor(f, get_tensor(f"{prefix}.self_attn.k_proj.bias"))

            _write_q4_tensor(f, get_tensor(f"{prefix}.self_attn.v_proj.weight"), g)
            if cfg.qkv_has_bias:
                _write_fp16_tensor(f, get_tensor(f"{prefix}.self_attn.v_proj.bias"))

            _write_q4_tensor(f, get_tensor(f"{prefix}.self_attn.o_proj.weight"), g)
            _write_q4_tensor(f, get_tensor(f"{prefix}.mlp.gate_proj.weight"), g)
            _write_q4_tensor(f, get_tensor(f"{prefix}.mlp.up_proj.weight"), g)
            _write_q4_tensor(f, get_tensor(f"{prefix}.mlp.down_proj.weight"), g)

            layer_end = f.tell()
            assert layer_end - layer_start == offsets["layer_stride_bytes"], (
                f"Layer {l} stride mismatch: wrote {layer_end - layer_start}, expected {offsets['layer_stride_bytes']}"
            )

        assert f.tell() == offsets["offset_final_norm"]

        # [5] Final RMSNorm weight (FP16)
        _write_fp16_tensor(f, get_tensor("model.norm.weight"))
        assert f.tell() == offsets["offset_lm_head"]

        # [6] LM Head (W4A16 or FP16)
        lm_head_w = get_tensor("lm_head.weight")
        if cfg.lm_head_quantized:
            _write_q4_tensor(f, lm_head_w, g)
        else:
            _write_fp16_tensor(f, lm_head_w)

        assert f.tell() == offsets["total_file_bytes"], (
            f"Final size mismatch: wrote {f.tell()}, expected {offsets['total_file_bytes']}"
        )

    return offsets


# ============================================================================
# Streaming HuggingFace Safetensors Loader (low CPU RAM)
# ============================================================================

class StreamingHFWeightReader:
    """Reads tensors shard-by-shard via safetensors.safe_open with AutoModelForCausalLM fallback."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self._weight_map: dict[str, str] | None = None
        self._local_dir: Path | None = None
        self._open_shard_name: str | None = None
        self._open_shard_handle: Any = None
        self._fallback_state_dict: dict[str, Any] | None = None
        self.hf_config: Any = None
        self._init_reader()

    def _init_reader(self) -> None:
        from transformers import AutoConfig

        self.hf_config = AutoConfig.from_pretrained(self.model_id, trust_remote_code=False)

        try:
            from huggingface_hub import hf_hub_download, snapshot_download

            model_path = Path(self.model_id)
            if model_path.is_dir():
                self._local_dir = model_path
                index_file = model_path / "model.safetensors.index.json"
                single_file = model_path / "model.safetensors"
                if index_file.exists():
                    idx = json.loads(index_file.read_text(encoding="utf-8"))
                    self._weight_map = idx["weight_map"]
                    return
                if single_file.exists():
                    self._weight_map = {"__single__": "model.safetensors"}
                    return
            else:
                try:
                    index_path = Path(
                        hf_hub_download(repo_id=self.model_id, filename="model.safetensors.index.json")
                    )
                    idx = json.loads(index_path.read_text(encoding="utf-8"))
                    self._weight_map = idx["weight_map"]
                    self._local_dir = index_path.parent
                    return
                except Exception:
                    single_path = Path(
                        hf_hub_download(repo_id=self.model_id, filename="model.safetensors")
                    )
                    self._weight_map = {"__single__": single_path.name}
                    self._local_dir = single_path.parent
                    return
        except Exception:
            pass

        # Fallback: load via AutoModelForCausalLM
        import torch
        from transformers import AutoModelForCausalLM

        print("Falling back to AutoModelForCausalLM for weight loading...")
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map=None,
        )
        self._fallback_state_dict = model.state_dict()

    def _get_shard_path(self, shard_name: str) -> Path:
        assert self._local_dir is not None
        local_candidate = self._local_dir / shard_name
        if local_candidate.exists():
            return local_candidate
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo_id=self.model_id, filename=shard_name))

    def get_tensor(self, name: str) -> np.ndarray:
        if self._fallback_state_dict is not None:
            t = self._fallback_state_dict[name]
            return t.detach().to("cpu").float().numpy()

        from safetensors import safe_open

        assert self._weight_map is not None
        shard_name = self._weight_map.get(name, self._weight_map.get("__single__"))
        if shard_name is None:
            if name == "lm_head.weight" and "model.embed_tokens.weight" in self._weight_map:
                return self.get_tensor("model.embed_tokens.weight")
            raise KeyError(f"Tensor '{name}' not found in safetensors weight_map")

        if self._open_shard_name != shard_name:
            self._open_shard_handle = None
            gc.collect()
            shard_path = self._get_shard_path(shard_name)
            self._open_shard_handle = safe_open(str(shard_path), framework="pt", device="cpu")
            self._open_shard_name = shard_name

        t = self._open_shard_handle.get_tensor(name)
        return t.float().numpy()

    def close(self) -> None:
        self._open_shard_handle = None
        self._fallback_state_dict = None
        gc.collect()


# ============================================================================
# Synthetic Mini Model + Exact FP32 Reference Forward Pass
# ============================================================================

def _gram_schmidt(raw: np.ndarray) -> np.ndarray:
    k, d = raw.shape
    u = np.zeros((k, d), dtype=np.float64)
    for j in range(k):
        v = raw[j].astype(np.float64).copy()
        for prev in range(j):
            v -= np.dot(v, u[prev]) * u[prev]
        u[j] = v / np.linalg.norm(v)
    return u


def build_synthetic_mini_model(seed: int = 2026) -> tuple[
    ModelConfig, int, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]
]:
    rng = np.random.default_rng(seed)
    cfg = ModelConfig(
        num_layers=2,
        hidden_dim=256,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=64,
        intermediate_dim=512,
        vocab_size=512,
        qkv_has_bias=1,
        rope_theta=1000000.0,
        rms_norm_eps=1e-6,
        embed_dtype=0,
        lm_head_quantized=1,
        group_size=128,
    )
    rank_k = 3
    d = cfg.hidden_dim
    kv = cfg.num_kv_heads * cfg.head_dim
    mlp = cfg.intermediate_dim

    u_fp16 = np.zeros((cfg.num_layers, rank_k, d), dtype=np.float16)
    tau = np.zeros((cfg.num_layers, MAX_STEER_RANK), dtype=np.float32)
    layer_gain = np.ones((cfg.num_layers, MAX_STEER_RANK), dtype=np.float32)
    for l in range(cfg.num_layers):
        u_fp16[l] = _gram_schmidt(rng.standard_normal((rank_k, d))).astype(np.float16)
        tau[l, 0] = -0.5  # Low threshold so CLAMPED_SUPPRESS triggers cleanly
        layer_gain[l, 3] = 0.0

    weights: dict[str, np.ndarray] = {}
    weights["model.embed_tokens.weight"] = (rng.standard_normal((cfg.vocab_size, d)) * 0.08).astype(np.float16)
    weights["model.norm.weight"] = (1.0 + rng.standard_normal(d) * 0.05).astype(np.float16)
    weights["lm_head.weight"] = (rng.standard_normal((cfg.vocab_size, d)) * 0.08).astype(np.float32)

    for l in range(cfg.num_layers):
        p = f"model.layers.{l}"
        weights[f"{p}.input_layernorm.weight"] = (1.0 + rng.standard_normal(d) * 0.05).astype(np.float16)
        weights[f"{p}.post_attention_layernorm.weight"] = (1.0 + rng.standard_normal(d) * 0.05).astype(np.float16)
        weights[f"{p}.self_attn.q_proj.weight"] = (rng.standard_normal((d, d)) * 0.06).astype(np.float32)
        weights[f"{p}.self_attn.q_proj.bias"] = (rng.standard_normal(d) * 0.02).astype(np.float16)
        weights[f"{p}.self_attn.k_proj.weight"] = (rng.standard_normal((kv, d)) * 0.06).astype(np.float32)
        weights[f"{p}.self_attn.k_proj.bias"] = (rng.standard_normal(kv) * 0.02).astype(np.float16)
        weights[f"{p}.self_attn.v_proj.weight"] = (rng.standard_normal((kv, d)) * 0.06).astype(np.float32)
        weights[f"{p}.self_attn.v_proj.bias"] = (rng.standard_normal(kv) * 0.02).astype(np.float16)
        weights[f"{p}.self_attn.o_proj.weight"] = (rng.standard_normal((d, d)) * 0.06).astype(np.float32)
        weights[f"{p}.mlp.gate_proj.weight"] = (rng.standard_normal((mlp, d)) * 0.06).astype(np.float32)
        weights[f"{p}.mlp.up_proj.weight"] = (rng.standard_normal((mlp, d)) * 0.06).astype(np.float32)
        weights[f"{p}.mlp.down_proj.weight"] = (rng.standard_normal((d, mlp)) * 0.06).astype(np.float32)

    return cfg, rank_k, tau, layer_gain, u_fp16, weights


def _rms_norm(x: np.ndarray, gamma: np.ndarray, eps: float) -> np.ndarray:
    inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * inv_rms * gamma[None, :]


def _fused_steer_rmsnorm(
    h: np.ndarray,
    gamma: np.ndarray,
    u_l: np.ndarray,
    tau_l: np.ndarray,
    gain_l: np.ndarray,
    alpha: list[float],
    modes: list[int],
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact single-pass Rank-k orthonormal steering + RMSNorm.
    h: [S, d] float32. Returns (h_steered [S, d], norm_out [S, d]).
    """
    seq_len, d = h.shape
    rank_k = u_l.shape[0]
    u_f32 = u_l.astype(np.float32)
    h_steered = h.copy()
    norm_out = np.empty_like(h)

    for t in range(seq_len):
        ht = h[t]
        norm_sq = float(np.dot(ht, ht))
        delta = np.zeros(d, dtype=np.float32)
        norm_sq_delta = 0.0

        for j in range(rank_k):
            p_j = float(np.dot(ht, u_f32[j]))
            eff_alpha = float(alpha[j]) * float(gain_l[j])
            m = int(modes[j])
            if m == STEER_MODE_CLAMPED_SUPPRESS:
                c_j = (-eff_alpha * p_j) if (p_j > float(tau_l[j])) else 0.0
            elif m == STEER_MODE_AMPLIFY:
                c_j = eff_alpha
            elif m == STEER_MODE_CLAMPED_AMPLIFY:
                c_j = eff_alpha if (p_j < float(tau_l[j])) else 0.0
            else:
                c_j = 0.0

            if c_j != 0.0:
                delta += c_j * u_f32[j]
                norm_sq_delta += 2.0 * c_j * p_j + c_j * c_j

        h_prime = ht + delta
        h_steered[t] = h_prime
        inv_rms = 1.0 / math.sqrt(max(0.0, norm_sq + norm_sq_delta) / d + eps)
        norm_out[t] = h_prime * inv_rms * gamma

    return h_steered, norm_out


def _apply_rope_neox(x: np.ndarray, rope_theta: float) -> np.ndarray:
    """Apply Qwen2.5 NeoX half-split RoPE to x of shape [S, num_heads, head_dim]."""
    seq_len, _, head_dim = x.shape
    half = head_dim // 2
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, half, dtype=np.float64) * 2.0 / head_dim))
    positions = np.arange(seq_len, dtype=np.float64)[:, None]
    angles = positions * inv_freq[None, :]
    cos = np.cos(angles).astype(np.float32)[:, None, :]
    sin = np.sin(angles).astype(np.float32)[:, None, :]

    x1 = x[:, :, :half]
    x2 = x[:, :, half:]
    out = np.empty_like(x)
    out[:, :, :half] = x1 * cos - x2 * sin
    out[:, :, half:] = x2 * cos + x1 * sin
    return out


def run_reference_forward_numpy(
    cfg: ModelConfig,
    weights: dict[str, np.ndarray],
    u_fp16: np.ndarray,
    tau: np.ndarray,
    layer_gain: np.ndarray,
    prompt_tokens: list[int],
    alpha: list[float],
    modes: list[int],
) -> np.ndarray:
    """Exact FP32 reference forward pass over W4A16-dequantized weights. Returns final-token logits [vocab]."""
    g = cfg.group_size
    d = cfg.hidden_dim
    gqa_ratio = cfg.num_q_heads // cfg.num_kv_heads

    def deq(name: str) -> np.ndarray:
        qw, sc, zp = quantize_w4a16_rtn_numpy(weights[name], group_size=g)
        return dequantize_w4a16_numpy(qw, sc, zp, group_size=g)

    embed = weights["model.embed_tokens.weight"].astype(np.float16).astype(np.float32)
    h = embed[np.array(prompt_tokens, dtype=np.int64)]  # [S, d]
    seq_len = h.shape[0]

    for l in range(cfg.num_layers):
        p = f"model.layers.{l}"
        in_ln = weights[f"{p}.input_layernorm.weight"].astype(np.float16).astype(np.float32)
        if l == 0:
            x_norm = _rms_norm(h, in_ln, cfg.rms_norm_eps)
        else:
            h, x_norm = _fused_steer_rmsnorm(
                h, in_ln, u_fp16[l - 1], tau[l - 1], layer_gain[l - 1], alpha, modes, cfg.rms_norm_eps
            )

        q = x_norm @ deq(f"{p}.self_attn.q_proj.weight").T
        k = x_norm @ deq(f"{p}.self_attn.k_proj.weight").T
        v = x_norm @ deq(f"{p}.self_attn.v_proj.weight").T
        if cfg.qkv_has_bias:
            q += weights[f"{p}.self_attn.q_proj.bias"].astype(np.float16).astype(np.float32)[None, :]
            k += weights[f"{p}.self_attn.k_proj.bias"].astype(np.float16).astype(np.float32)[None, :]
            v += weights[f"{p}.self_attn.v_proj.bias"].astype(np.float16).astype(np.float32)[None, :]

        q = _apply_rope_neox(q.reshape(seq_len, cfg.num_q_heads, cfg.head_dim), cfg.rope_theta)
        k = _apply_rope_neox(k.reshape(seq_len, cfg.num_kv_heads, cfg.head_dim), cfg.rope_theta)
        v = v.reshape(seq_len, cfg.num_kv_heads, cfg.head_dim)

        attn_out = np.zeros((seq_len, cfg.num_q_heads, cfg.head_dim), dtype=np.float32)
        scale = 1.0 / math.sqrt(cfg.head_dim)
        for qh in range(cfg.num_q_heads):
            kh = qh // gqa_ratio
            for t in range(seq_len):
                scores = (k[: t + 1, kh, :] @ q[t, qh, :]) * scale
                scores -= np.max(scores)
                probs = np.exp(scores)
                probs /= np.sum(probs)
                attn_out[t, qh, :] = probs @ v[: t + 1, kh, :]

        o_out = attn_out.reshape(seq_len, d) @ deq(f"{p}.self_attn.o_proj.weight").T
        h = h + o_out

        post_ln = weights[f"{p}.post_attention_layernorm.weight"].astype(np.float16).astype(np.float32)
        m_in = _rms_norm(h, post_ln, cfg.rms_norm_eps)
        gate = m_in @ deq(f"{p}.mlp.gate_proj.weight").T
        up = m_in @ deq(f"{p}.mlp.up_proj.weight").T
        silu = gate / (1.0 + np.exp(-gate))
        mlp_out = (silu * up) @ deq(f"{p}.mlp.down_proj.weight").T
        h = h + mlp_out

    final_ln = weights["model.norm.weight"].astype(np.float16).astype(np.float32)
    h, final_out = _fused_steer_rmsnorm(
        h,
        final_ln,
        u_fp16[cfg.num_layers - 1],
        tau[cfg.num_layers - 1],
        layer_gain[cfg.num_layers - 1],
        alpha,
        modes,
        cfg.rms_norm_eps,
    )

    if cfg.lm_head_quantized:
        lm_w = deq("lm_head.weight")
    else:
        lm_w = weights["lm_head.weight"].astype(np.float16).astype(np.float32)
    return final_out[-1] @ lm_w.T


def write_ref_bin(
    ref_path: Path,
    prompt_tokens: list[int],
    hidden_dim: int,
    logits_unsteered: np.ndarray,
    logits_steered: np.ndarray,
) -> None:
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    vocab_size = int(logits_unsteered.shape[0])
    next_unsteered = int(np.argmax(logits_unsteered))
    next_steered = int(np.argmax(logits_steered))

    with ref_path.open("wb") as f:
        f.write(struct.pack("<4I", REF_BIN_MAGIC, len(prompt_tokens), vocab_size, hidden_dim))
        f.write(struct.pack(f"<{len(prompt_tokens)}i", *prompt_tokens))
        f.write(struct.pack("<2i", next_unsteered, next_steered))
        f.write(np.ascontiguousarray(logits_unsteered, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(logits_steered, dtype="<f4").tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Qwen2.5-Coder-7B (or synthetic mini model) to .q4steer.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--subspace", type=Path, default=None, help="Optional subspace .npz from extract_subspace.py")
    parser.add_argument("--lm-head-fp16", action="store_true", help="Keep lm_head in FP16 instead of W4A16")
    parser.add_argument("--out", type=Path, required=True, help="Output .q4steer file path")
    parser.add_argument("--dry-run-synthetic", action="store_true", help="Export deterministic mini 2-layer model")
    parser.add_argument("--ref-out", type=Path, default=None, help="Write FP32 reference forward pass ref.bin (synthetic)")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if args.dry_run_synthetic:
        cfg, rank_k, tau, layer_gain, u_fp16, weights = build_synthetic_mini_model(seed=args.seed)
        if args.lm_head_fp16:
            cfg.lm_head_quantized = 0
        offsets = write_q4steer_file(
            out_path=args.out,
            cfg=cfg,
            rank_k=rank_k,
            extraction_mode=EXT_MODE_W4A16,
            tau=tau,
            layer_gain=layer_gain,
            u_fp16=u_fp16,
            get_tensor=lambda name: weights[name],
        )
        print(f"Exported synthetic .q4steer -> {args.out} ({offsets['total_file_bytes']:,} bytes)")

        if args.ref_out is not None:
            prompt_tokens = [1, 17, 42, 7]
            logits_unsteered = run_reference_forward_numpy(
                cfg, weights, u_fp16, tau, layer_gain,
                prompt_tokens=prompt_tokens,
                alpha=[0.0, 0.0, 0.0, 0.0],
                modes=[0, 0, 0, 0],
            )
            logits_steered = run_reference_forward_numpy(
                cfg, weights, u_fp16, tau, layer_gain,
                prompt_tokens=prompt_tokens,
                alpha=[1.0, 0.5, 0.25, 0.0],
                modes=[1, 2, 2, 0],
            )
            write_ref_bin(args.ref_out, prompt_tokens, cfg.hidden_dim, logits_unsteered, logits_steered)
            print(
                f"Wrote reference -> {args.ref_out} "
                f"(unsteered_next={int(np.argmax(logits_unsteered))}, "
                f"steered_next={int(np.argmax(logits_steered))})"
            )
        return

    reader = StreamingHFWeightReader(args.model)
    try:
        hc = reader.hf_config
        cfg = ModelConfig(
            num_layers=int(hc.num_hidden_layers),
            hidden_dim=int(hc.hidden_size),
            num_q_heads=int(hc.num_attention_heads),
            num_kv_heads=int(hc.num_key_value_heads),
            head_dim=int(hc.hidden_size // hc.num_attention_heads),
            intermediate_dim=int(hc.intermediate_size),
            vocab_size=int(hc.vocab_size),
            qkv_has_bias=1 if getattr(hc, "attention_bias", True) else 0,
            rope_theta=float(getattr(hc, "rope_theta", 1000000.0)),
            rms_norm_eps=float(getattr(hc, "rms_norm_eps", 1e-6)),
            embed_dtype=0,
            lm_head_quantized=0 if args.lm_head_fp16 else 1,
            group_size=DEFAULT_GROUP_SIZE,
        )
        rank_k, ext_mode, tau, layer_gain, u_fp16 = load_subspace_npz(
            args.subspace, cfg.num_layers, cfg.hidden_dim
        )
        offsets = write_q4steer_file(
            out_path=args.out,
            cfg=cfg,
            rank_k=rank_k,
            extraction_mode=ext_mode,
            tau=tau,
            layer_gain=layer_gain,
            u_fp16=u_fp16,
            get_tensor=reader.get_tensor,
        )
        print(
            f"Exported {args.model} -> {args.out} "
            f"({offsets['total_file_bytes'] / (1024**3):.3f} GiB, rank_k={rank_k})"
        )
    finally:
        reader.close()


if __name__ == "__main__":
    main()
