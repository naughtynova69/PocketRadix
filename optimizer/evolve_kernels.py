#!/usr/bin/env python3
"""
Milestone 4 (RQ4): Verified Autonomous LLM Kernel Evolution Harness.

Multi-provider LLM adapter (Gemini default + OpenAI / OpenRouter / Anthropic via env vars,
plus `builtin-mutations` for deterministic zero-API-key Kaggle/Colab runs and `--dry-run-cpu`
for local Windows/Linux CPU verification).

4-Stage Verification Pipeline per candidate kernel:
  1. Propose CUDA optimization for `engine/kernels/w4a16_gemv.cu` (targeting `sm_75` or `sm_89`)
  2. Stage 1 Gate: `nvcc` compile (0 errors) + `ptxas` register/smem/spill telemetry
  3. Stage 2 Gate: `max_abs_err < 1e-2` across 50 randomized FP32 reference vectors
  4. Stage 3 Gate: End-to-end Logit KL-divergence & Top-1 greedy token flip rate (when `--q4steer` + `--ref-cache` provided)
  5. Stage 4 Gate: 100 warmup + 1,000 `cudaEvent` iterations strictly faster than current best
  6. Log EVERY candidate (compile errors, drift violations, slower kernels, winners) to JSONL
     for the Speed-vs-Drift Pareto plot while ONLY promoting strict-gate winners (0% flip rate
     + <1e-2 err + strictly faster) as the active parent.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGET_KERNEL_REL = Path("engine/kernels/w4a16_gemv.cu")
GATE_HARNESS_REL = Path("engine/tests/bench_w4a16_gemv_gate.cu")
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

# Allow importing compare_parity & run_engine_cli from prep/verify_logit_parity.py
_PREP_DIR = REPO_ROOT / "prep"
if str(_PREP_DIR) not in sys.path:
    sys.path.insert(0, str(_PREP_DIR))

FORBIDDEN_TOKENS = [
    ("cuda_bf16.h", "BF16 header forbidden for sm_75 compatibility"),
    ("__nv_bfloat16", "BF16 type forbidden for sm_75 compatibility"),
    ("cublas", "cuBLAS forbidden (zero external deps invariant)"),
    ("cudnn", "cuDNN forbidden (zero external deps invariant)"),
    ("torch/", "PyTorch/LibTorch forbidden (zero external deps invariant)"),
    ("ATen/", "ATen forbidden (zero external deps invariant)"),
    ("thrust/", "Thrust forbidden (zero external deps invariant)"),
    ("boost/", "Boost forbidden (zero external deps invariant)"),
]


@dataclass
class PtxasStats:
    registers: int = 0
    smem_bytes: int = 0
    stack_bytes: int = 0
    spill_stores: int = 0
    spill_loads: int = 0


@dataclass
class CandidateRecord:
    iteration: int
    arch: str
    provider: str
    model: str
    mutation_name: str
    timestamp_unix: float
    # Stage 0: static safety
    static_ok: bool = False
    # Stage 1: nvcc compile
    compile_ok: bool = False
    compile_time_s: float = 0.0
    ptxas: dict[str, int] = field(default_factory=dict)
    # Stage 2: 50-vector FP32 accuracy
    accuracy_ok: bool = False
    max_abs_err: float | None = None
    mean_abs_err: float | None = None
    has_nan_inf: bool = False
    # Stage 3: End-to-end logit parity
    stage3_ran: bool = False
    parity_ok: bool = True
    exact_matches: int | None = None
    parity_tokens: int | None = None
    flip_rate: float | None = None
    max_logit_err: float | None = None
    mean_kl_div: float | None = None
    decode_tok_s: float | None = None
    # Stage 4: cudaEvent weighted GEMV benchmark
    weighted_gemv_ms: float | None = None
    achieved_gbps: float | None = None
    shapes: dict[str, dict[str, float]] = field(default_factory=dict)
    # Promotion decision
    accepted: bool = False
    reject_reason: str = ""
    candidate_path: str = ""
    error_excerpt: str = ""


# ============================================================================
# Static Sanitizer, Code Extraction, and ptxas Parser
# ============================================================================

def extract_cuda_code(llm_text: str) -> str:
    """Extract CUDA C++ source from a markdown fenced code block or raw response."""
    fence_re = re.compile(r"```(?:cuda|cu|cpp|c\+\+|c)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
    matches = fence_re.findall(llm_text)
    if matches:
        # Pick the longest code block (in case the model included a small snippet first)
        return max(matches, key=len).strip() + "\n"
    return llm_text.strip() + "\n"


def static_safety_check(code: str) -> tuple[bool, str]:
    """Verify hard AGENTS.md invariants before invoking nvcc."""
    lower = code.lower()
    for token, reason in FORBIDDEN_TOKENS:
        if token.lower() in lower:
            return False, f"forbidden token '{token}': {reason}"
    if "launch_w4a16_gemv" not in code:
        return False, "missing required symbol 'launch_w4a16_gemv'"
    if '#include "kernels.cuh"' not in code and "#include <kernels.cuh>" not in code:
        return False, 'missing required #include "kernels.cuh"'
    return True, ""


def parse_ptxas_output(stderr: str) -> PtxasStats:
    """Parse max register/smem/spill usage across all kernels reported by --ptxas-options=-v."""
    stats = PtxasStats()
    for m in re.finditer(r"Used\s+(\d+)\s+registers", stderr):
        stats.registers = max(stats.registers, int(m.group(1)))
    for m in re.finditer(r"(\d+)\s+bytes\s+smem", stderr):
        stats.smem_bytes = max(stats.smem_bytes, int(m.group(1)))
    for m in re.finditer(
        r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads",
        stderr,
    ):
        stats.stack_bytes = max(stats.stack_bytes, int(m.group(1)))
        stats.spill_stores = max(stats.spill_stores, int(m.group(2)))
        stats.spill_loads = max(stats.spill_loads, int(m.group(3)))
    return stats


def parse_gate_json(stdout: str) -> dict[str, Any] | None:
    """Extract the GATE_JSON:{...} line emitted by bench_w4a16_gemv_gate."""
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("GATE_JSON:"):
            try:
                return json.loads(line[len("GATE_JSON:") :])
            except json.JSONDecodeError:
                return None
    return None


def parse_bench_decode_tok_s(stderr: str) -> float | None:
    """Parse decode tok/s from engine/src/main.cpp --bench stderr output."""
    m = re.search(r"decode:\s+\d+\s+tok\s+in\s+[\d.]+\s+s\s+\(([\d.]+)\s+tok/s\)", stderr)
    return float(m.group(1)) if m else None


# ============================================================================
# Prompt Construction & Multi-Provider LLM Adapter
# ============================================================================

def load_arch_prompt(arch: str) -> str:
    prompt_path = PROMPTS_DIR / f"{arch}_prompt.md"
    if not prompt_path.exists():
        raise FileNotFoundError(f"Architecture prompt not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8")


def build_evolution_prompt(
    arch: str,
    best_code: str,
    best_record: CandidateRecord,
    history: list[CandidateRecord],
    iteration: int,
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for the LLM optimizer."""
    system_prompt = load_arch_prompt(arch)

    hist_lines = []
    for rec in history[-6:]:
        status = "ACCEPTED" if rec.accepted else f"REJECTED ({rec.reject_reason})"
        ms_s = f"{rec.weighted_gemv_ms:.3f}ms" if rec.weighted_gemv_ms is not None else "N/A"
        gb_s = f"{rec.achieved_gbps:.1f}GB/s" if rec.achieved_gbps is not None else "N/A"
        err_s = f"{rec.max_abs_err:.5f}" if rec.max_abs_err is not None else "N/A"
        flip_s = f"{rec.flip_rate*100:.1f}%" if rec.flip_rate is not None else "N/A"
        regs = rec.ptxas.get("registers", 0)
        spills = rec.ptxas.get("spill_stores", 0) + rec.ptxas.get("spill_loads", 0)
        hist_lines.append(
            f"- iter {rec.iteration} [{rec.mutation_name}]: {status} | gemv={ms_s} ({gb_s}) | "
            f"err={err_s} | flip={flip_s} | regs={regs}, spills={spills}"
            + (f" | note={rec.error_excerpt[:140]}" if rec.error_excerpt else "")
        )

    best_shapes = json.dumps(best_record.shapes, indent=2) if best_record.shapes else "{}"
    user_prompt = (
        f"## Evolution Iteration {iteration} (Target: `{arch}`)\n\n"
        f"### Current Best Kernel Performance\n"
        f"- Weighted full-token GEMV latency: `{best_record.weighted_gemv_ms:.4f} ms`\n"
        f"- Effective HBM bandwidth: `{best_record.achieved_gbps:.2f} GB/s` (Roofline: 300 GB/s)\n"
        f"- Max FP32 error (50 vectors): `{best_record.max_abs_err:.6f}` (Gate: < 0.01)\n"
        f"- ptxas: `{best_record.ptxas}`\n"
        f"- Per-shape breakdown:\n```json\n{best_shapes}\n```\n\n"
        f"### Recent Evolution History\n"
        + ("\n".join(hist_lines) if hist_lines else "(baseline only)")
        + "\n\n### Current Best `engine/kernels/w4a16_gemv.cu`\n"
        f"```cuda\n{best_code}\n```\n\n"
        "Propose ONE concrete, high-impact CUDA optimization that strictly reduces `weighted_gemv_ms` "
        "on this GPU while keeping `max_abs_err < 1e-2`, `flip_rate == 0%`, and `0` register spills. "
        "Return ONLY the complete drop-in `engine/kernels/w4a16_gemv.cu` inside a single ```cuda code block."
    )
    return system_prompt, user_prompt


def resolve_provider(provider: str, model: str | None) -> tuple[str, str]:
    """Resolve provider name and default model from CLI args + environment."""
    if provider == "auto":
        if os.environ.get("GEMINI_API_KEY"):
            return "gemini", model or "gemini-3-flash-preview"
        if os.environ.get("OPENAI_API_KEY"):
            return "openai", model or "gpt-4.1"
        if os.environ.get("OPENROUTER_API_KEY"):
            return "openrouter", model or "google/gemini-2.5-pro"
        if os.environ.get("ANTHROPIC_API_KEY"):
            return "anthropic", model or "claude-sonnet-4-20250514"
        raise RuntimeError(
            "No LLM API key found in environment (checked GEMINI_API_KEY, OPENAI_API_KEY, "
            "OPENROUTER_API_KEY, ANTHROPIC_API_KEY). Set one, or pass `--provider builtin-mutations` "
            "or `--dry-run-cpu`."
        )

    defaults = {
        "gemini": "gemini-3-flash-preview",
        "openai": "gpt-4.1",
        "openrouter": "google/gemini-2.5-pro",
        "anthropic": "claude-sonnet-4-20250514",
        "builtin-mutations": "builtin-v1",
        "mock": "mock-cpu",
    }
    return provider, model or defaults.get(provider, "default")


def extract_gemini_response_text(data: dict[str, Any]) -> str:
    """Extract non-thought text from Gemini multi-part responses (e.g. Gemini 3 / 2.5 thinking models)."""
    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    non_thought = [p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought") and p.get("text")]
    if non_thought:
        return "\n".join(non_thought)
    return "\n".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text"))


def call_llm_api(
    provider: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    api_base: str | None = None,
    timeout_s: int = 120,
) -> str:
    """Zero-extra-dependency HTTP adapter for Gemini, OpenAI, OpenRouter, and Anthropic."""
    if provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        url = (
            api_base
            or f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        )
        headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
        gen_cfg: dict[str, Any] = {"temperature": 0.4, "maxOutputTokens": 8192}
        if "gemini-3" in model:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": "LOW"}
        elif "gemini-2.5" in model:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 1024}

        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_cfg,
        }
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
                if resp.status_code in (429, 503) and attempt < 2:
                    time.sleep(3.0 * (2 ** attempt))
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"Gemini HTTP {resp.status_code}: {resp.text[:250]}")
                return extract_gemini_response_text(resp.json())
            except (requests.exceptions.Timeout, requests.exceptions.RequestException) as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(3.0 * (2 ** attempt))
                    continue
                raise
        raise RuntimeError(f"Gemini API failed after retries: {last_err}")

    if provider in ("openai", "openrouter"):
        key_env = "OPENROUTER_API_KEY" if provider == "openrouter" else "OPENAI_API_KEY"
        api_key = os.environ.get(key_env, "")
        if not api_key:
            raise RuntimeError(f"{key_env} is not set.")
        base = api_base or (
            "https://openrouter.ai/api/v1" if provider == "openrouter" else "https://api.openai.com/v1"
        )
        url = f"{base.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": model,
            "temperature": 0.4,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    if provider == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")
        url = api_base or "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "max_tokens": 8192,
            "temperature": 0.4,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
        resp.raise_for_status()
        return resp.json()["content"][0]["text"]

    raise ValueError(f"Unsupported LLM provider: {provider}")


# ============================================================================
# Curated Built-in CUDA Mutations (Zero-API-Key Ablation & Kaggle Smoke Suite)
# ============================================================================

MUTATION_UINT4_VEC128 = r'''#include "kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace q4steer {
namespace {

constexpr int kWarpSize      = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kBlockSize     = kWarpsPerBlock * kWarpSize;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = kWarpSize >> 1; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float dot_word_x4(uint32_t word, float zp, const __half2* __restrict__ x_h2) {
    const float2 x01 = __half22float2(__ldg(x_h2 + 0));
    const float2 x23 = __half22float2(__ldg(x_h2 + 1));
    const float2 x45 = __half22float2(__ldg(x_h2 + 2));
    const float2 x67 = __half22float2(__ldg(x_h2 + 3));
    float d = 0.0f;
    d = fmaf(static_cast<float>((word >>  0) & 0xFu) - zp, x01.x, d);
    d = fmaf(static_cast<float>((word >>  4) & 0xFu) - zp, x01.y, d);
    d = fmaf(static_cast<float>((word >>  8) & 0xFu) - zp, x23.x, d);
    d = fmaf(static_cast<float>((word >> 12) & 0xFu) - zp, x23.y, d);
    d = fmaf(static_cast<float>((word >> 16) & 0xFu) - zp, x45.x, d);
    d = fmaf(static_cast<float>((word >> 20) & 0xFu) - zp, x45.y, d);
    d = fmaf(static_cast<float>((word >> 24) & 0xFu) - zp, x67.x, d);
    d = fmaf(static_cast<float>((word >> 28) & 0xFu) - zp, x67.y, d);
    return d;
}

// 128-bit uint4 coalesced weight loads: each thread loads 4 uint32 words = 32 INT4 weights
// (1/4 of a 128-element group), reading scale & zero-point ONCE per 32 weights.
__global__ void w4a16_gemv_uint4_g128_kernel(
    const uint32_t* __restrict__ qweight,
    const __half*   __restrict__ scales,
    const __half*   __restrict__ zeros,
    const __half*   __restrict__ bias,
    const __half*   __restrict__ x,
    __half*         __restrict__ y,
    int                          out_features,
    int                          in_features
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row     = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= out_features) return;

    const int num_u4     = in_features >> 5; // in_features / 32
    const int num_groups = in_features >> 7; // in_features / 128

    const uint4*  row_q4 = reinterpret_cast<const uint4*>(qweight + static_cast<size_t>(row) * (in_features >> 3));
    const __half* row_s  = scales + static_cast<size_t>(row) * num_groups;
    const __half* row_z  = zeros  + static_cast<size_t>(row) * num_groups;
    const __half2* x_h2  = reinterpret_cast<const __half2*>(x);

    float acc = 0.0f;
    for (int u4_idx = lane_id; u4_idx < num_u4; u4_idx += kWarpSize) {
        const uint4 qw = __ldg(row_q4 + u4_idx);
        const int g = u4_idx >> 2; // 4 uint4s per 128-element group
        const float sc = __half2float(__ldg(row_s + g));
        const float zp = __half2float(__ldg(row_z + g));
        const int h2_base = u4_idx << 4; // 32 FP16s = 16 half2s

        float dot32 = dot_word_x4(qw.x, zp, x_h2 + h2_base + 0);
        dot32      += dot_word_x4(qw.y, zp, x_h2 + h2_base + 4);
        dot32      += dot_word_x4(qw.z, zp, x_h2 + h2_base + 8);
        dot32      += dot_word_x4(qw.w, zp, x_h2 + h2_base + 12);
        acc = fmaf(dot32, sc, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane_id == 0) {
        if (bias != nullptr) acc += __half2float(bias[row]);
        y[row] = __float2half(acc);
    }
}

__global__ void w4a16_gemv_generic_kernel(
    const uint32_t* __restrict__ qweight,
    const __half*   __restrict__ scales,
    const __half*   __restrict__ zeros,
    const __half*   __restrict__ bias,
    const __half*   __restrict__ x,
    __half*         __restrict__ y,
    int                          out_features,
    int                          in_features,
    int                          group_size
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row     = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= out_features) return;

    const int num_words       = in_features >> 3;
    const int words_per_group = group_size >> 3;
    const int num_groups      = in_features / group_size;

    const uint32_t* row_q = qweight + static_cast<size_t>(row) * num_words;
    const __half*   row_s = scales  + static_cast<size_t>(row) * num_groups;
    const __half*   row_z = zeros   + static_cast<size_t>(row) * num_groups;
    const __half2*  x_h2  = reinterpret_cast<const __half2*>(x);

    float acc = 0.0f;
    for (int w_idx = lane_id; w_idx < num_words; w_idx += kWarpSize) {
        const uint32_t word = __ldg(row_q + w_idx);
        const int g = w_idx / words_per_group;
        const float sc = __half2float(__ldg(row_s + g));
        const float zp = __half2float(__ldg(row_z + g));
        acc = fmaf(dot_word_x4(word, zp, x_h2 + (w_idx << 2)), sc, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane_id == 0) {
        if (bias != nullptr) acc += __half2float(bias[row]);
        y[row] = __float2half(acc);
    }
}

} // namespace

cudaError_t launch_w4a16_gemv(
    const uint32_t* qweight,
    const __half*   scales,
    const __half*   zeros,
    const __half*   bias,
    const __half*   x,
    __half*         y,
    int             out_features,
    int             in_features,
    int             group_size,
    cudaStream_t    stream
) {
    if (out_features <= 0 || in_features <= 0 || group_size <= 0) return cudaErrorInvalidValue;
    if ((in_features & 7) != 0 || (group_size & 7) != 0 || (in_features % group_size) != 0) return cudaErrorInvalidValue;
    if (!qweight || !scales || !zeros || !x || !y) return cudaErrorInvalidValue;

    const int grid = (out_features + kWarpsPerBlock - 1) / kWarpsPerBlock;
    if (group_size == 128 && (in_features & 31) == 0) {
        w4a16_gemv_uint4_g128_kernel<<<grid, kBlockSize, 0, stream>>>(
            qweight, scales, zeros, bias, x, y, out_features, in_features
        );
    } else {
        w4a16_gemv_generic_kernel<<<grid, kBlockSize, 0, stream>>>(
            qweight, scales, zeros, bias, x, y, out_features, in_features, group_size
        );
    }
    return cudaGetLastError();
}

} // namespace q4steer
'''

MUTATION_UINT4_HALF_WARP_8ROWS = r'''#include "kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace q4steer {
namespace {

constexpr int kSubWarp       = 16; // 16 threads per row -> 2x concurrency on small M (512, 3584)
constexpr int kRowsPerBlock  = 8;  // 128 threads/block (4 warps, 8 half-warps)
constexpr int kBlockSize     = kRowsPerBlock * kSubWarp;

__device__ __forceinline__ float subwarp16_reduce_sum(float val) {
    #pragma unroll
    for (int offset = kSubWarp >> 1; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset, kSubWarp);
    }
    return val;
}

__device__ __forceinline__ float dot_word_x4(uint32_t word, float zp, const __half2* __restrict__ x_h2) {
    const float2 x01 = __half22float2(__ldg(x_h2 + 0));
    const float2 x23 = __half22float2(__ldg(x_h2 + 1));
    const float2 x45 = __half22float2(__ldg(x_h2 + 2));
    const float2 x67 = __half22float2(__ldg(x_h2 + 3));
    float d = 0.0f;
    d = fmaf(static_cast<float>((word >>  0) & 0xFu) - zp, x01.x, d);
    d = fmaf(static_cast<float>((word >>  4) & 0xFu) - zp, x01.y, d);
    d = fmaf(static_cast<float>((word >>  8) & 0xFu) - zp, x23.x, d);
    d = fmaf(static_cast<float>((word >> 12) & 0xFu) - zp, x23.y, d);
    d = fmaf(static_cast<float>((word >> 16) & 0xFu) - zp, x45.x, d);
    d = fmaf(static_cast<float>((word >> 20) & 0xFu) - zp, x45.y, d);
    d = fmaf(static_cast<float>((word >> 24) & 0xFu) - zp, x67.x, d);
    d = fmaf(static_cast<float>((word >> 28) & 0xFu) - zp, x67.y, d);
    return d;
}

// Half-warp (16 threads) per row with uint4 (128-bit) loads:
// Every step processes 16 * 32 = 512 elements = 4 exact 128-element groups per row.
__global__ void w4a16_gemv_hw16_uint4_g128_kernel(
    const uint32_t* __restrict__ qweight,
    const __half*   __restrict__ scales,
    const __half*   __restrict__ zeros,
    const __half*   __restrict__ bias,
    const __half*   __restrict__ x,
    __half*         __restrict__ y,
    int                          out_features,
    int                          in_features
) {
    const int sub_id  = threadIdx.x >> 4;
    const int lane_id = threadIdx.x & 15;
    const int row     = blockIdx.x * kRowsPerBlock + sub_id;
    if (row >= out_features) return;

    const int num_u4     = in_features >> 5;
    const int num_groups = in_features >> 7;

    const uint4*   row_q4 = reinterpret_cast<const uint4*>(qweight + static_cast<size_t>(row) * (in_features >> 3));
    const __half*  row_s  = scales + static_cast<size_t>(row) * num_groups;
    const __half*  row_z  = zeros  + static_cast<size_t>(row) * num_groups;
    const __half2* x_h2   = reinterpret_cast<const __half2*>(x);

    float acc = 0.0f;
    for (int u4_idx = lane_id; u4_idx < num_u4; u4_idx += kSubWarp) {
        const uint4 qw = __ldg(row_q4 + u4_idx);
        const int g    = u4_idx >> 2;
        const float sc = __half2float(__ldg(row_s + g));
        const float zp = __half2float(__ldg(row_z + g));
        const int h2_base = u4_idx << 4;

        float dot32 = dot_word_x4(qw.x, zp, x_h2 + h2_base + 0);
        dot32      += dot_word_x4(qw.y, zp, x_h2 + h2_base + 4);
        dot32      += dot_word_x4(qw.z, zp, x_h2 + h2_base + 8);
        dot32      += dot_word_x4(qw.w, zp, x_h2 + h2_base + 12);
        acc = fmaf(dot32, sc, acc);
    }

    acc = subwarp16_reduce_sum(acc);
    if (lane_id == 0) {
        if (bias != nullptr) acc += __half2float(bias[row]);
        y[row] = __float2half(acc);
    }
}

__global__ void w4a16_gemv_generic_kernel(
    const uint32_t* __restrict__ qweight,
    const __half*   __restrict__ scales,
    const __half*   __restrict__ zeros,
    const __half*   __restrict__ bias,
    const __half*   __restrict__ x,
    __half*         __restrict__ y,
    int                          out_features,
    int                          in_features,
    int                          group_size
) {
    const int sub_id  = threadIdx.x >> 4;
    const int lane_id = threadIdx.x & 15;
    const int row     = blockIdx.x * kRowsPerBlock + sub_id;
    if (row >= out_features) return;

    const int num_words       = in_features >> 3;
    const int words_per_group = group_size >> 3;
    const int num_groups      = in_features / group_size;

    const uint32_t* row_q = qweight + static_cast<size_t>(row) * num_words;
    const __half*   row_s = scales  + static_cast<size_t>(row) * num_groups;
    const __half*   row_z = zeros   + static_cast<size_t>(row) * num_groups;
    const __half2*  x_h2  = reinterpret_cast<const __half2*>(x);

    float acc = 0.0f;
    for (int w_idx = lane_id; w_idx < num_words; w_idx += kSubWarp) {
        const uint32_t word = __ldg(row_q + w_idx);
        const int g = w_idx / words_per_group;
        const float sc = __half2float(__ldg(row_s + g));
        const float zp = __half2float(__ldg(row_z + g));
        acc = fmaf(dot_word_x4(word, zp, x_h2 + (w_idx << 2)), sc, acc);
    }
    acc = subwarp16_reduce_sum(acc);
    if (lane_id == 0) {
        if (bias != nullptr) acc += __half2float(bias[row]);
        y[row] = __float2half(acc);
    }
}

} // namespace

cudaError_t launch_w4a16_gemv(
    const uint32_t* qweight,
    const __half*   scales,
    const __half*   zeros,
    const __half*   bias,
    const __half*   x,
    __half*         y,
    int             out_features,
    int             in_features,
    int             group_size,
    cudaStream_t    stream
) {
    if (out_features <= 0 || in_features <= 0 || group_size <= 0) return cudaErrorInvalidValue;
    if ((in_features & 7) != 0 || (group_size & 7) != 0 || (in_features % group_size) != 0) return cudaErrorInvalidValue;
    if (!qweight || !scales || !zeros || !x || !y) return cudaErrorInvalidValue;

    const int grid = (out_features + kRowsPerBlock - 1) / kRowsPerBlock;
    if (group_size == 128 && (in_features & 31) == 0) {
        w4a16_gemv_hw16_uint4_g128_kernel<<<grid, kBlockSize, 0, stream>>>(
            qweight, scales, zeros, bias, x, y, out_features, in_features
        );
    } else {
        w4a16_gemv_generic_kernel<<<grid, kBlockSize, 0, stream>>>(
            qweight, scales, zeros, bias, x, y, out_features, in_features, group_size
        );
    }
    return cudaGetLastError();
}

} // namespace q4steer
'''

MUTATION_UINT4_2ROWS_PER_WARP = r'''#include "kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace q4steer {
namespace {

constexpr int kWarpSize      = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kRowsPerWarp   = 2;
constexpr int kRowsPerBlock  = kWarpsPerBlock * kRowsPerWarp; // 8 rows/block
constexpr int kBlockSize     = kWarpsPerBlock * kWarpSize;    // 128 threads/block

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = kWarpSize >> 1; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float dot_word_xreg(
    uint32_t word, float zp,
    float2 x01, float2 x23, float2 x45, float2 x67
) {
    float d = 0.0f;
    d = fmaf(static_cast<float>((word >>  0) & 0xFu) - zp, x01.x, d);
    d = fmaf(static_cast<float>((word >>  4) & 0xFu) - zp, x01.y, d);
    d = fmaf(static_cast<float>((word >>  8) & 0xFu) - zp, x23.x, d);
    d = fmaf(static_cast<float>((word >> 12) & 0xFu) - zp, x23.y, d);
    d = fmaf(static_cast<float>((word >> 16) & 0xFu) - zp, x45.x, d);
    d = fmaf(static_cast<float>((word >> 20) & 0xFu) - zp, x45.y, d);
    d = fmaf(static_cast<float>((word >> 24) & 0xFu) - zp, x67.x, d);
    d = fmaf(static_cast<float>((word >> 28) & 0xFu) - zp, x67.y, d);
    return d;
}

// 2 output rows per warp: amortizes activation vector x loads across 2 rows in registers
// while issuing coalesced 128-bit uint4 weight loads.
__global__ void w4a16_gemv_2rows_uint4_g128_kernel(
    const uint32_t* __restrict__ qweight,
    const __half*   __restrict__ scales,
    const __half*   __restrict__ zeros,
    const __half*   __restrict__ bias,
    const __half*   __restrict__ x,
    __half*         __restrict__ y,
    int                          out_features,
    int                          in_features
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row0    = blockIdx.x * kRowsPerBlock + warp_id * kRowsPerWarp;
    const int row1    = row0 + 1;
    if (row0 >= out_features) return;
    const bool has_row1 = (row1 < out_features);

    const int num_u4     = in_features >> 5;
    const int num_groups = in_features >> 7;
    const size_t row_words = static_cast<size_t>(in_features >> 3);

    const uint4*  rq0 = reinterpret_cast<const uint4*>(qweight + static_cast<size_t>(row0) * row_words);
    const uint4*  rq1 = has_row1 ? reinterpret_cast<const uint4*>(qweight + static_cast<size_t>(row1) * row_words) : rq0;
    const __half* rs0 = scales + static_cast<size_t>(row0) * num_groups;
    const __half* rz0 = zeros  + static_cast<size_t>(row0) * num_groups;
    const __half* rs1 = has_row1 ? (scales + static_cast<size_t>(row1) * num_groups) : rs0;
    const __half* rz1 = has_row1 ? (zeros  + static_cast<size_t>(row1) * num_groups) : rz0;
    const __half2* x_h2 = reinterpret_cast<const __half2*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int u4_idx = lane_id; u4_idx < num_u4; u4_idx += kWarpSize) {
        const uint4 qw0 = __ldg(rq0 + u4_idx);
        const uint4 qw1 = has_row1 ? __ldg(rq1 + u4_idx) : make_uint4(0, 0, 0, 0);
        const int g = u4_idx >> 2;
        const float sc0 = __half2float(__ldg(rs0 + g));
        const float zp0 = __half2float(__ldg(rz0 + g));
        const float sc1 = has_row1 ? __half2float(__ldg(rs1 + g)) : 0.0f;
        const float zp1 = has_row1 ? __half2float(__ldg(rz1 + g)) : 0.0f;

        const int h2_base = u4_idx << 4;
        float d0 = 0.0f, d1 = 0.0f;

        // Word 0
        {
            const float2 x01 = __half22float2(__ldg(x_h2 + h2_base + 0));
            const float2 x23 = __half22float2(__ldg(x_h2 + h2_base + 1));
            const float2 x45 = __half22float2(__ldg(x_h2 + h2_base + 2));
            const float2 x67 = __half22float2(__ldg(x_h2 + h2_base + 3));
            d0 += dot_word_xreg(qw0.x, zp0, x01, x23, x45, x67);
            if (has_row1) d1 += dot_word_xreg(qw1.x, zp1, x01, x23, x45, x67);
        }
        // Word 1
        {
            const float2 x01 = __half22float2(__ldg(x_h2 + h2_base + 4));
            const float2 x23 = __half22float2(__ldg(x_h2 + h2_base + 5));
            const float2 x45 = __half22float2(__ldg(x_h2 + h2_base + 6));
            const float2 x67 = __half22float2(__ldg(x_h2 + h2_base + 7));
            d0 += dot_word_xreg(qw0.y, zp0, x01, x23, x45, x67);
            if (has_row1) d1 += dot_word_xreg(qw1.y, zp1, x01, x23, x45, x67);
        }
        // Word 2
        {
            const float2 x01 = __half22float2(__ldg(x_h2 + h2_base + 8));
            const float2 x23 = __half22float2(__ldg(x_h2 + h2_base + 9));
            const float2 x45 = __half22float2(__ldg(x_h2 + h2_base + 10));
            const float2 x67 = __half22float2(__ldg(x_h2 + h2_base + 11));
            d0 += dot_word_xreg(qw0.z, zp0, x01, x23, x45, x67);
            if (has_row1) d1 += dot_word_xreg(qw1.z, zp1, x01, x23, x45, x67);
        }
        // Word 3
        {
            const float2 x01 = __half22float2(__ldg(x_h2 + h2_base + 12));
            const float2 x23 = __half22float2(__ldg(x_h2 + h2_base + 13));
            const float2 x45 = __half22float2(__ldg(x_h2 + h2_base + 14));
            const float2 x67 = __half22float2(__ldg(x_h2 + h2_base + 15));
            d0 += dot_word_xreg(qw0.w, zp0, x01, x23, x45, x67);
            if (has_row1) d1 += dot_word_xreg(qw1.w, zp1, x01, x23, x45, x67);
        }

        acc0 = fmaf(d0, sc0, acc0);
        if (has_row1) acc1 = fmaf(d1, sc1, acc1);
    }

    acc0 = warp_reduce_sum(acc0);
    if (has_row1) acc1 = warp_reduce_sum(acc1);

    if (lane_id == 0) {
        if (bias != nullptr) acc0 += __half2float(bias[row0]);
        y[row0] = __float2half(acc0);
        if (has_row1) {
            if (bias != nullptr) acc1 += __half2float(bias[row1]);
            y[row1] = __float2half(acc1);
        }
    }
}

__global__ void w4a16_gemv_generic_kernel(
    const uint32_t* __restrict__ qweight,
    const __half*   __restrict__ scales,
    const __half*   __restrict__ zeros,
    const __half*   __restrict__ bias,
    const __half*   __restrict__ x,
    __half*         __restrict__ y,
    int                          out_features,
    int                          in_features,
    int                          group_size
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row     = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= out_features) return;

    const int num_words       = in_features >> 3;
    const int words_per_group = group_size >> 3;
    const int num_groups      = in_features / group_size;

    const uint32_t* row_q = qweight + static_cast<size_t>(row) * num_words;
    const __half*   row_s = scales  + static_cast<size_t>(row) * num_groups;
    const __half*   row_z = zeros   + static_cast<size_t>(row) * num_groups;
    const __half2*  x_h2  = reinterpret_cast<const __half2*>(x);

    float acc = 0.0f;
    for (int w_idx = lane_id; w_idx < num_words; w_idx += kWarpSize) {
        const uint32_t word = __ldg(row_q + w_idx);
        const int g = w_idx / words_per_group;
        const float sc = __half2float(__ldg(row_s + g));
        const float zp = __half2float(__ldg(row_z + g));
        const int h2_base = w_idx << 2;
        const float2 x01 = __half22float2(__ldg(x_h2 + h2_base + 0));
        const float2 x23 = __half22float2(__ldg(x_h2 + h2_base + 1));
        const float2 x45 = __half22float2(__ldg(x_h2 + h2_base + 2));
        const float2 x67 = __half22float2(__ldg(x_h2 + h2_base + 3));
        acc = fmaf(dot_word_xreg(word, zp, x01, x23, x45, x67), sc, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane_id == 0) {
        if (bias != nullptr) acc += __half2float(bias[row]);
        y[row] = __float2half(acc);
    }
}

} // namespace

cudaError_t launch_w4a16_gemv(
    const uint32_t* qweight,
    const __half*   scales,
    const __half*   zeros,
    const __half*   bias,
    const __half*   x,
    __half*         y,
    int             out_features,
    int             in_features,
    int             group_size,
    cudaStream_t    stream
) {
    if (out_features <= 0 || in_features <= 0 || group_size <= 0) return cudaErrorInvalidValue;
    if ((in_features & 7) != 0 || (group_size & 7) != 0 || (in_features % group_size) != 0) return cudaErrorInvalidValue;
    if (!qweight || !scales || !zeros || !x || !y) return cudaErrorInvalidValue;

    if (group_size == 128 && (in_features & 31) == 0) {
        const int grid = (out_features + kRowsPerBlock - 1) / kRowsPerBlock;
        w4a16_gemv_2rows_uint4_g128_kernel<<<grid, kBlockSize, 0, stream>>>(
            qweight, scales, zeros, bias, x, y, out_features, in_features
        );
    } else {
        const int grid = (out_features + kWarpsPerBlock - 1) / kWarpsPerBlock;
        w4a16_gemv_generic_kernel<<<grid, kBlockSize, 0, stream>>>(
            qweight, scales, zeros, bias, x, y, out_features, in_features, group_size
        );
    }
    return cudaGetLastError();
}

} // namespace q4steer
'''

MUTATION_PARETO_PROBE_FP16_ACCUM = r'''#include "kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace q4steer {
namespace {

constexpr int kWarpSize      = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kBlockSize     = kWarpsPerBlock * kWarpSize;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = kWarpSize >> 1; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Pareto Speed-vs-Drift Probe: accumulates inner dot product in pure __half2 (__hfma2)
// to measure whether FP16 accumulation trades silent logit drift for speed.
__global__ void w4a16_gemv_fp16_accum_probe_kernel(
    const uint32_t* __restrict__ qweight,
    const __half*   __restrict__ scales,
    const __half*   __restrict__ zeros,
    const __half*   __restrict__ bias,
    const __half*   __restrict__ x,
    __half*         __restrict__ y,
    int                          out_features,
    int                          in_features,
    int                          group_size
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row     = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= out_features) return;

    const int num_words       = in_features >> 3;
    const int words_per_group = group_size >> 3;
    const int num_groups      = in_features / group_size;

    const uint32_t* row_q = qweight + static_cast<size_t>(row) * num_words;
    const __half*   row_s = scales  + static_cast<size_t>(row) * num_groups;
    const __half*   row_z = zeros   + static_cast<size_t>(row) * num_groups;
    const __half2*  x_h2  = reinterpret_cast<const __half2*>(x);

    __half2 acc_h2 = __float2half2_rn(0.0f);
    for (int w_idx = lane_id; w_idx < num_words; w_idx += kWarpSize) {
        const uint32_t word = __ldg(row_q + w_idx);
        const int g = (group_size == 128) ? (w_idx >> 4) : (w_idx / words_per_group);
        const __half2 sc2 = __half2half2(__ldg(row_s + g));
        const __half2 zp2 = __half2half2(__ldg(row_z + g));
        const int h2_base = w_idx << 2;

        const __half2 q01 = __floats2half2_rn(static_cast<float>((word >>  0) & 0xFu), static_cast<float>((word >>  4) & 0xFu));
        const __half2 q23 = __floats2half2_rn(static_cast<float>((word >>  8) & 0xFu), static_cast<float>((word >> 12) & 0xFu));
        const __half2 q45 = __floats2half2_rn(static_cast<float>((word >> 16) & 0xFu), static_cast<float>((word >> 20) & 0xFu));
        const __half2 q67 = __floats2half2_rn(static_cast<float>((word >> 24) & 0xFu), static_cast<float>((word >> 28) & 0xFu));

        acc_h2 = __hfma2(__hmul2(__hsub2(q01, zp2), sc2), __ldg(x_h2 + h2_base + 0), acc_h2);
        acc_h2 = __hfma2(__hmul2(__hsub2(q23, zp2), sc2), __ldg(x_h2 + h2_base + 1), acc_h2);
        acc_h2 = __hfma2(__hmul2(__hsub2(q45, zp2), sc2), __ldg(x_h2 + h2_base + 2), acc_h2);
        acc_h2 = __hfma2(__hmul2(__hsub2(q67, zp2), sc2), __ldg(x_h2 + h2_base + 3), acc_h2);
    }

    const float2 f2 = __half22float2(acc_h2);
    float acc = warp_reduce_sum(f2.x + f2.y);
    if (lane_id == 0) {
        if (bias != nullptr) acc += __half2float(bias[row]);
        y[row] = __float2half(acc);
    }
}

} // namespace

cudaError_t launch_w4a16_gemv(
    const uint32_t* qweight,
    const __half*   scales,
    const __half*   zeros,
    const __half*   bias,
    const __half*   x,
    __half*         y,
    int             out_features,
    int             in_features,
    int             group_size,
    cudaStream_t    stream
) {
    if (out_features <= 0 || in_features <= 0 || group_size <= 0) return cudaErrorInvalidValue;
    if ((in_features & 7) != 0 || (group_size & 7) != 0 || (in_features % group_size) != 0) return cudaErrorInvalidValue;
    if (!qweight || !scales || !zeros || !x || !y) return cudaErrorInvalidValue;

    const int grid = (out_features + kWarpsPerBlock - 1) / kWarpsPerBlock;
    w4a16_gemv_fp16_accum_probe_kernel<<<grid, kBlockSize, 0, stream>>>(
        qweight, scales, zeros, bias, x, y, out_features, in_features, group_size
    );
    return cudaGetLastError();
}

} // namespace q4steer
'''


def _make_vec_x128_kernel(
    rows_per_warp: int,
    warps_per_block: int,
    use_magic_unpack: bool,
    unroll_k: int = 1,
) -> str:
    """Generate a zero-barrier, 100%-coalesced W4A16 GEMV kernel with 128-bit uint4 x loads + sum_x factoring."""
    if use_magic_unpack:
        dot_fn = r'''
__device__ __forceinline__ float dot_qx_word(
    uint32_t word,
    float2 x01, float2 x23, float2 x45, float2 x67
) {
    // IEEE-754 binary16 magic-bias unpack: 0x6400 == 1024.0h (LSB step == 1.0)
    // Extracts 8 unsigned 4-bit nibbles [0..15] with ZERO I2F conversions!
    const __half2 bias_h2 = __float2half2_rn(1024.0f);
    const uint32_t p01 = 0x64006400u | (word & 0x000Fu) | ((word & 0x00F0u) << 12);
    const uint32_t p23 = 0x64006400u | ((word >> 8) & 0x000Fu) | (((word >> 8) & 0x00F0u) << 12);
    const uint32_t p45 = 0x64006400u | ((word >> 16) & 0x000Fu) | (((word >> 16) & 0x00F0u) << 12);
    const uint32_t p67 = 0x64006400u | ((word >> 24) & 0x000Fu) | (((word >> 24) & 0x00F0u) << 12);

    const float2 q01 = __half22float2(__hsub2(*reinterpret_cast<const __half2*>(&p01), bias_h2));
    const float2 q23 = __half22float2(__hsub2(*reinterpret_cast<const __half2*>(&p23), bias_h2));
    const float2 q45 = __half22float2(__hsub2(*reinterpret_cast<const __half2*>(&p45), bias_h2));
    const float2 q67 = __half22float2(__hsub2(*reinterpret_cast<const __half2*>(&p67), bias_h2));

    float d0 = fmaf(q01.x, x01.x, q01.y * x01.y);
    float d1 = fmaf(q23.x, x23.x, q23.y * x23.y);
    float d2 = fmaf(q45.x, x45.x, q45.y * x45.y);
    float d3 = fmaf(q67.x, x67.x, q67.y * x67.y);
    return (d0 + d1) + (d2 + d3);
}'''
    else:
        dot_fn = r'''
__device__ __forceinline__ float dot_qx_word(
    uint32_t word,
    float2 x01, float2 x23, float2 x45, float2 x67
) {
    float d0 = fmaf(static_cast<float>((word >>  0) & 0xFu), x01.x, static_cast<float>((word >>  4) & 0xFu) * x01.y);
    float d1 = fmaf(static_cast<float>((word >>  8) & 0xFu), x23.x, static_cast<float>((word >> 12) & 0xFu) * x23.y);
    float d2 = fmaf(static_cast<float>((word >> 16) & 0xFu), x45.x, static_cast<float>((word >> 20) & 0xFu) * x45.y);
    float d3 = fmaf(static_cast<float>((word >> 24) & 0xFu), x67.x, static_cast<float>((word >> 28) & 0xFu) * x67.y);
    return (d0 + d1) + (d2 + d3);
}'''

    unroll_pragma = f"#pragma unroll {unroll_k}" if unroll_k > 1 else ""
    return f'''#include "kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace q4steer {{
namespace {{

constexpr int kWarpSize      = 32;
constexpr int kWarpsPerBlock = {warps_per_block};
constexpr int kRowsPerWarp   = {rows_per_warp};
constexpr int kRowsPerBlock  = kWarpsPerBlock * kRowsPerWarp;
constexpr int kBlockSize     = kWarpsPerBlock * kWarpSize;

__device__ __forceinline__ float warp_reduce_sum(float val) {{
    #pragma unroll
    for (int offset = kWarpSize >> 1; offset > 0; offset >>= 1) {{
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }}
    return val;
}}
{dot_fn}

template <int kStaticGroupSize>
__global__ void w4a16_gemv_vecx128_kernel(
    const uint32_t* __restrict__ qweight,
    const __half*   __restrict__ scales,
    const __half*   __restrict__ zeros,
    const __half*   __restrict__ bias,
    const __half*   __restrict__ x,
    __half*         __restrict__ y,
    int                          out_features,
    int                          in_features,
    int                          group_size
) {{
    const int warp_id  = threadIdx.x >> 5;
    const int lane_id  = threadIdx.x & 31;
    const int row_base = blockIdx.x * kRowsPerBlock + warp_id * kRowsPerWarp;
    if (row_base >= out_features) return;

    const int num_words       = in_features >> 3;
    const int words_per_group = (kStaticGroupSize > 0) ? (kStaticGroupSize >> 3) : (group_size >> 3);
    const int num_groups      = (kStaticGroupSize > 0) ? (in_features / kStaticGroupSize) : (in_features / group_size);

    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

    const uint32_t* rq[kRowsPerWarp];
    const __half*   rs[kRowsPerWarp];
    const __half*   rz[kRowsPerWarp];
    float acc[kRowsPerWarp];

    #pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {{
        const int row = (row_base + r < out_features) ? (row_base + r) : (out_features - 1);
        rq[r] = qweight + static_cast<size_t>(row) * static_cast<size_t>(num_words);
        rs[r] = scales  + static_cast<size_t>(row) * static_cast<size_t>(num_groups);
        rz[r] = zeros   + static_cast<size_t>(row) * static_cast<size_t>(num_groups);
        acc[r] = 0.0f;
    }}

    {unroll_pragma}
    for (int w_idx = lane_id; w_idx < num_words; w_idx += kWarpSize) {{
        // Single 128-bit load for 8 FP16 activations shared across all kRowsPerWarp rows
        const uint4 xv = __ldg(x_u4 + w_idx);
        const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
        const float2 x45 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
        const float2 x67 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
        const float sum_x = (x01.x + x01.y) + (x23.x + x23.y) + (x45.x + x45.y) + (x67.x + x67.y);

        const int g = (kStaticGroupSize == 128) ? (w_idx >> 4) : (w_idx / words_per_group);

        // Issue all kRowsPerWarp coalesced weight loads in parallel (HBM MLP!)
        uint32_t words[kRowsPerWarp];
        #pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {{
            words[r] = __ldg(rq[r] + w_idx);
        }}

        #pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {{
            const float sc = __half2float(__ldg(rs[r] + g));
            const float zp = __half2float(__ldg(rz[r] + g));
            const float dot_qx = dot_qx_word(words[r], x01, x23, x45, x67);
            acc[r] = fmaf(fmaf(-zp, sum_x, dot_qx), sc, acc[r]);
        }}
    }}

    #pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {{
        acc[r] = warp_reduce_sum(acc[r]);
        if (lane_id == 0 && (row_base + r) < out_features) {{
            if (bias != nullptr) acc[r] += __half2float(bias[row_base + r]);
            y[row_base + r] = __float2half(acc[r]);
        }}
    }}
}}

}} // namespace

cudaError_t launch_w4a16_gemv(
    const uint32_t* qweight,
    const __half*   scales,
    const __half*   zeros,
    const __half*   bias,
    const __half*   x,
    __half*         y,
    int             out_features,
    int             in_features,
    int             group_size,
    cudaStream_t    stream
) {{
    if (out_features <= 0 || in_features <= 0 || group_size <= 0) return cudaErrorInvalidValue;
    if ((in_features & 7) != 0 || (group_size & 7) != 0 || (in_features % group_size) != 0) return cudaErrorInvalidValue;
    if (!qweight || !scales || !zeros || !x || !y) return cudaErrorInvalidValue;

    const int grid = (out_features + kRowsPerBlock - 1) / kRowsPerBlock;
    if (group_size == 128) {{
        w4a16_gemv_vecx128_kernel<128><<<grid, kBlockSize, 0, stream>>>(
            qweight, scales, zeros, bias, x, y, out_features, in_features, group_size
        );
    }} else {{
        w4a16_gemv_vecx128_kernel<0><<<grid, kBlockSize, 0, stream>>>(
            qweight, scales, zeros, bias, x, y, out_features, in_features, group_size
        );
    }}
    return cudaGetLastError();
}}

}} // namespace q4steer
'''


def get_builtin_mutations(include_drift_probe: bool = False) -> list[tuple[str, str]]:
    muts = [
        ("vec_x128_2rows_sumx", _make_vec_x128_kernel(2, 4, use_magic_unpack=False, unroll_k=1)),
        ("vec_x128_4rows_sumx", _make_vec_x128_kernel(4, 4, use_magic_unpack=False, unroll_k=1)),
        ("vec_x128_4rows_magic_fp16", _make_vec_x128_kernel(4, 4, use_magic_unpack=True, unroll_k=1)),
        ("vec_x128_4rows_magic_8w", _make_vec_x128_kernel(4, 8, use_magic_unpack=True, unroll_k=2)),
    ]
    if include_drift_probe:
        muts.append(("pareto_probe_fp16_accum", MUTATION_PARETO_PROBE_FP16_ACCUM))
    return muts


# ============================================================================
# Compilation, Benchmarking, and Stage-3 Parity Evaluation
# ============================================================================

def compile_gate_binary(
    kernel_path: Path,
    arch: str,
    out_bin: Path,
    nvcc: str = "nvcc",
) -> tuple[bool, float, PtxasStats, str]:
    """Stage 1: Compile candidate w4a16_gemv.cu + bench_w4a16_gemv_gate.cu."""
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        nvcc,
        "-std=c++17",
        "-O3",
        f"-arch={arch}",
        f"-I{REPO_ROOT / 'engine' / 'include'}",
        "--expt-relaxed-constexpr",
        "--ptxas-options=-v",
        str(kernel_path),
        str(REPO_ROOT / GATE_HARNESS_REL),
        "-o",
        str(out_bin),
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    except subprocess.TimeoutExpired:
        return False, time.perf_counter() - t0, PtxasStats(), "nvcc compile timed out after 90s"
    elapsed = time.perf_counter() - t0
    combined = (proc.stderr or "") + "\n" + (proc.stdout or "")
    stats = parse_ptxas_output(combined)
    return proc.returncode == 0, elapsed, stats, combined.strip()


def run_gate_binary(
    bin_path: Path,
    warmup: int = 100,
    iters: int = 1000,
) -> tuple[dict[str, Any] | None, str]:
    """Stage 2 + Stage 4: Run 50-vector FP32 accuracy gate and 1,000-iter cudaEvent benchmark."""
    cmd = [str(bin_path), "--warmup", str(warmup), "--iters", str(iters)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    except subprocess.TimeoutExpired:
        return None, "GPU gate binary timed out after 90s (likely __syncthreads() deadlock in candidate kernel)"
    data = parse_gate_json(proc.stdout or "")
    err = (proc.stderr or "").strip()
    return data, err


def run_stage3_parity_gate(
    arch: str,
    q4steer_path: Path,
    ref_cache_path: Path,
    num_tokens: int = 100,
    nvcc: str = "nvcc",
) -> dict[str, Any]:
    """
    Stage 3: Rebuild `q4steer` with current `engine/kernels/w4a16_gemv.cu` and compare
    against cached HuggingFace W4A16 reference tokens + logits.
    """
    from verify_logit_parity import compare_parity, run_engine_cli

    engine_dir = REPO_ROOT / "engine"
    engine_bin = engine_dir / "bin" / arch / "q4steer"
    try:
        build_proc = subprocess.run(
            ["make", "-C", str(engine_dir), f"bin/{arch}/q4steer", f"ARCH={arch}", f"NVCC={nvcc}"],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "Stage 3 make q4steer timed out after 120s"}
    if build_proc.returncode != 0:
        return {"ok": False, "error": (build_proc.stderr or build_proc.stdout)[-400:]}

    ref_data = np.load(ref_cache_path, allow_pickle=False)
    prompt_tokens = ref_data["prompt_tokens"].tolist()
    ref_tokens = ref_data["generated_tokens"].tolist()[:num_tokens]
    ref_logits = ref_data["logits"][:num_tokens]

    with tempfile.TemporaryDirectory() as td:
        dump_path = Path(td) / "cand_logits.bin"
        cmd = [
            str(engine_bin),
            "--model",
            str(q4steer_path),
            "--prompt-tokens",
            ",".join(str(t) for t in prompt_tokens),
            "--max-new-tokens",
            str(num_tokens),
            "--bench",
            "--dump-logits",
            str(dump_path),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "Stage 3 q4steer decode timed out after 120s"}
        if proc.returncode != 0:
            return {"ok": False, "error": (proc.stderr or proc.stdout)[-400:]}

        decode_tok_s = parse_bench_decode_tok_s(proc.stderr or "")
        # Parse comma-separated tokens from stdout
        cand_tokens: list[int] = []
        for line in (proc.stdout or "").splitlines():
            parts = [p.strip() for p in line.strip().split(",") if p.strip()]
            if parts and all(p.lstrip("-").isdigit() for p in parts):
                cand_tokens = [int(p) for p in parts]
                break

        cand_logits = None
        if dump_path.exists():
            raw = np.fromfile(dump_path, dtype="<f4")
            vocab = int(ref_logits.shape[-1])
            if raw.size % vocab == 0:
                cand_logits = raw.reshape(-1, vocab)

    summary = compare_parity(ref_tokens, cand_tokens[:num_tokens], ref_logits, cand_logits)
    summary["ok"] = True
    summary["decode_tok_s"] = decode_tok_s
    return summary


# ============================================================================
# Promotion Gate & Pareto Frontier Extraction
# ============================================================================

def evaluate_promotion(
    rec: CandidateRecord,
    best_weighted_gemv_ms: float | None,
    max_err_gate: float = 1e-2,
    best_decode_tok_s: float | None = None,
) -> tuple[bool, str]:
    """
    Strict AGENTS.md §4.3 acceptance gate:
      1. compile_ok
      2. max_abs_err < 1e-2 (and no NaN/Inf)
      3. flip_rate == 0.0 (when Stage 3 ran)
      4. weighted_gemv_ms strictly beats current best, OR real end-to-end decode_tok_s
         beats current best by >= 1% while weighted_gemv_ms is within 1.05x thermal jitter.
    """
    if not rec.static_ok:
        return False, "stage0_static_safety"
    if not rec.compile_ok:
        return False, "stage1_compile_error"
    if not rec.accuracy_ok or rec.max_abs_err is None or rec.max_abs_err >= max_err_gate or rec.has_nan_inf:
        return False, "stage2_accuracy_gate"
    if rec.stage3_ran and (not rec.parity_ok or (rec.flip_rate is not None and rec.flip_rate > 0.0)):
        return False, "stage3_flip_rate"
    if rec.weighted_gemv_ms is None:
        return False, "stage4_missing_bench"
    if best_weighted_gemv_ms is not None and rec.weighted_gemv_ms >= best_weighted_gemv_ms:
        e2e_win = (
            rec.stage3_ran
            and rec.decode_tok_s is not None
            and best_decode_tok_s is not None
            and rec.decode_tok_s > best_decode_tok_s * 1.01
            and rec.weighted_gemv_ms <= best_weighted_gemv_ms * 1.05
        )
        if not e2e_win:
            return False, "stage4_slower_than_best"
    return True, ""


def compute_pareto_frontier(records: list[CandidateRecord]) -> list[dict[str, Any]]:
    """
    Compute Speed-vs-Drift Pareto frontier across all compiling candidates:
      minimize weighted_gemv_ms AND minimize drift (flip_rate if Stage 3 ran, else max_abs_err).
    """
    valid = [r for r in records if r.compile_ok and r.weighted_gemv_ms is not None and r.max_abs_err is not None]
    frontier: list[dict[str, Any]] = []
    for a in valid:
        drift_a = a.flip_rate if a.flip_rate is not None else a.max_abs_err
        dominated = False
        for b in valid:
            if b.iteration == a.iteration:
                continue
            drift_b = b.flip_rate if b.flip_rate is not None else b.max_abs_err
            if (
                b.weighted_gemv_ms <= a.weighted_gemv_ms
                and drift_b <= drift_a
                and (b.weighted_gemv_ms < a.weighted_gemv_ms or drift_b < drift_a)
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(
                {
                    "iteration": a.iteration,
                    "mutation_name": a.mutation_name,
                    "weighted_gemv_ms": a.weighted_gemv_ms,
                    "achieved_gbps": a.achieved_gbps,
                    "max_abs_err": a.max_abs_err,
                    "flip_rate": a.flip_rate,
                    "decode_tok_s": a.decode_tok_s,
                    "accepted": a.accepted,
                }
            )
    frontier.sort(key=lambda x: x["weighted_gemv_ms"])
    return frontier


# ============================================================================
# Dry-Run CPU Simulator (for local Windows/Linux verification without nvcc)
# ============================================================================

def run_dry_run_cpu(args: argparse.Namespace) -> dict[str, Any]:
    """Deterministic CPU-only simulation exercising all 4 gates, Pareto logging, and rollback."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "evolution.jsonl"
    if log_path.exists():
        log_path.unlink()

    kernel_path = REPO_ROOT / TARGET_KERNEL_REL
    orig_code = kernel_path.read_text(encoding="utf-8")

    # Verify architecture prompt loads cleanly
    _ = load_arch_prompt(args.arch)

    simulated_steps = [
        # Baseline (iter 0)
        ("baseline", True, True, 0.001926, 0.0, 29.50, 160.2, 31.63, {"registers": 48, "spill_stores": 0, "spill_loads": 0}),
        # Iter 1: compile failure
        ("sim_compile_err", True, False, None, None, None, None, None, {}),
        # Iter 2: fast-but-drifting Pareto probe (MUST be logged, MUST NOT be promoted!)
        ("sim_fast_fp16_drift", True, True, 0.008500, 0.04, 19.20, 246.1, 46.80, {"registers": 44, "spill_stores": 0, "spill_loads": 0}),
        # Iter 3: accurate but slower than baseline
        ("sim_slower_accurate", True, True, 0.001800, 0.0, 31.10, 151.9, 30.10, {"registers": 56, "spill_stores": 0, "spill_loads": 0}),
        # Iter 4: strict-gate winner (0% flip rate, <1e-2 err, strictly faster)
        ("sim_uint4_winner", True, True, 0.001850, 0.0, 20.80, 227.2, 43.50, {"registers": 46, "spill_stores": 0, "spill_loads": 0}),
    ]

    records: list[CandidateRecord] = []
    best_ms: float | None = None
    best_iter = 0

    for idx, (name, st_ok, c_ok, err, flip, ms, gbps, toks, ptx) in enumerate(simulated_steps):
        rec = CandidateRecord(
            iteration=idx,
            arch=args.arch,
            provider="dry-run-cpu",
            model="simulator",
            mutation_name=name,
            timestamp_unix=time.time(),
            static_ok=st_ok,
            compile_ok=c_ok,
            ptxas=ptx,
            accuracy_ok=(err is not None and err < 1e-2),
            max_abs_err=err,
            stage3_ran=(flip is not None),
            parity_ok=(flip == 0.0) if flip is not None else True,
            exact_matches=int(round((1.0 - flip) * 100)) if flip is not None else None,
            parity_tokens=100 if flip is not None else None,
            flip_rate=flip,
            decode_tok_s=toks,
            weighted_gemv_ms=ms,
            achieved_gbps=gbps,
        )
        if idx == 0:
            rec.accepted = True
            best_ms = ms
            best_iter = 0
        else:
            ok, reason = evaluate_promotion(rec, best_ms)
            rec.accepted = ok
            rec.reject_reason = reason
            if ok:
                best_ms = ms
                best_iter = idx

        records.append(rec)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(rec)) + "\n")

    # Verify target kernel file was not mutated in dry-run
    assert kernel_path.read_text(encoding="utf-8") == orig_code

    pareto = compute_pareto_frontier(records)
    summary = {
        "arch": args.arch,
        "mode": "dry-run-cpu",
        "iterations": len(records) - 1,
        "best_iteration": best_iter,
        "baseline_gemv_ms": records[0].weighted_gemv_ms,
        "best_gemv_ms": best_ms,
        "speedup": (records[0].weighted_gemv_ms / best_ms) if (records[0].weighted_gemv_ms and best_ms) else 1.0,
        "pareto_frontier": pareto,
        "log_jsonl": str(log_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DRY-RUN CPU] Logged {len(records)} records -> {log_path}")
    print(
        f"[DRY-RUN CPU] Best iter={best_iter} ({best_ms:.2f} ms vs baseline {records[0].weighted_gemv_ms:.2f} ms, "
        f"{summary['speedup']:.2f}x) | Pareto points={len(pareto)}"
    )
    return summary


# ============================================================================
# Main Evolutionary Loop
# ============================================================================

def run_evolution(args: argparse.Namespace) -> dict[str, Any]:
    if args.dry_run_cpu:
        return run_dry_run_cpu(args)

    provider, model_name = resolve_provider(args.provider, args.model)
    out_dir = Path(args.out_dir)
    cand_dir = out_dir / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "evolution.jsonl"
    if log_path.exists():
        log_path.unlink()

    kernel_path = REPO_ROOT / TARGET_KERNEL_REL
    original_code = kernel_path.read_text(encoding="utf-8")
    best_code = original_code
    gate_bin = REPO_ROOT / "engine" / "build" / args.arch / "bench_w4a16_gemv_gate_cand"
    stage3_enabled = (args.q4steer is not None and args.ref_cache is not None)

    records: list[CandidateRecord] = []
    best_record: CandidateRecord | None = None

    def evaluate_candidate(iteration: int, mutation_name: str, code: str, is_baseline: bool = False) -> CandidateRecord:
        cand_file = cand_dir / f"iter_{iteration:03d}_{mutation_name}.cu"
        cand_file.write_text(code, encoding="utf-8")

        rec = CandidateRecord(
            iteration=iteration,
            arch=args.arch,
            provider=provider,
            model=model_name,
            mutation_name=mutation_name,
            timestamp_unix=time.time(),
            candidate_path=str(cand_file),
        )

        # Stage 0: Static safety
        st_ok, st_err = static_safety_check(code)
        rec.static_ok = st_ok
        if not st_ok:
            rec.reject_reason = "stage0_static_safety"
            rec.error_excerpt = st_err
            return rec

        # Stage 1: nvcc compile
        c_ok, c_time, ptx, c_log = compile_gate_binary(cand_file, args.arch, gate_bin, nvcc=args.nvcc)
        rec.compile_ok = c_ok
        rec.compile_time_s = round(c_time, 3)
        rec.ptxas = asdict(ptx)
        if not c_ok:
            rec.reject_reason = "stage1_compile_error"
            rec.error_excerpt = c_log[-400:]
            return rec

        # Stage 2 (50-vector FP32 accuracy) + Stage 4 (1000-iter cudaEvent)
        gate_data, gate_err = run_gate_binary(gate_bin, warmup=args.warmup, iters=args.iters)
        if gate_data is None:
            rec.reject_reason = "stage2_gate_runtime_error"
            rec.error_excerpt = gate_err[-400:]
            return rec

        rec.max_abs_err = float(gate_data["max_abs_err"])
        rec.mean_abs_err = float(gate_data["mean_abs_err"])
        rec.has_nan_inf = bool(gate_data["has_nan_inf"])
        rec.accuracy_ok = bool(gate_data["accuracy_passed"])
        rec.weighted_gemv_ms = float(gate_data["weighted_gemv_ms"])
        rec.achieved_gbps = float(gate_data["achieved_gbps"])
        rec.shapes = gate_data.get("shapes", {})

        # Stage 3: End-to-end 100-token logit parity
        # Run on baseline, any candidate within 1.05x of current best (including fast-but-drifting
        # Pareto points), or all candidates if --stage3-all is set.
        best_ms_now = best_record.weighted_gemv_ms if best_record else None
        should_run_stage3 = stage3_enabled and (
            is_baseline
            or getattr(args, "stage3_all", False)
            or best_ms_now is None
            or (rec.weighted_gemv_ms is not None and rec.weighted_gemv_ms <= best_ms_now * 1.05)
        )
        if should_run_stage3:
            kernel_path.write_text(code, encoding="utf-8")
            p_res = run_stage3_parity_gate(
                arch=args.arch,
                q4steer_path=Path(args.q4steer),
                ref_cache_path=Path(args.ref_cache),
                num_tokens=args.parity_tokens,
                nvcc=args.nvcc,
            )
            rec.stage3_ran = True
            if p_res.get("ok"):
                rec.parity_ok = bool(p_res["passed"])
                rec.exact_matches = int(p_res["exact_matches"])
                rec.parity_tokens = int(p_res["num_tokens"])
                rec.flip_rate = float(p_res["flip_rate"])
                rec.max_logit_err = p_res.get("max_logit_err")
                rec.mean_kl_div = p_res.get("mean_kl_div")
                rec.decode_tok_s = p_res.get("decode_tok_s")
            else:
                rec.parity_ok = False
                rec.flip_rate = 1.0
                rec.error_excerpt = str(p_res.get("error", "stage3 failed"))

        if is_baseline:
            rec.accepted = True
        else:
            best_ms = best_record.weighted_gemv_ms if best_record else None
            best_toks = best_record.decode_tok_s if best_record else None
            rec.accepted, rec.reject_reason = evaluate_promotion(rec, best_ms, best_decode_tok_s=best_toks)

        return rec

    try:
        # Iteration 0: Baseline
        print(f"=== Milestone 4 Autonomous Kernel Evolution ({args.arch}, provider={provider}/{model_name}) ===", flush=True)
        base_rec = evaluate_candidate(0, "baseline", original_code, is_baseline=True)
        records.append(base_rec)
        best_record = base_rec
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(base_rec)) + "\n")
        (out_dir / "best_w4a16_gemv.cu").write_text(best_code, encoding="utf-8")

        print(
            f"[iter 00 | baseline] gemv={base_rec.weighted_gemv_ms:.3f}ms ({base_rec.achieved_gbps:.1f} GB/s) "
            f"| err={base_rec.max_abs_err:.5f} | flip={base_rec.flip_rate} | tok/s={base_rec.decode_tok_s}",
            flush=True,
        )

        # Prepare iteration sequence
        if provider == "builtin-mutations":
            mutations = get_builtin_mutations(include_drift_probe=args.include_drift_probe)
            total_iters = min(args.iterations, len(mutations)) if args.iterations > 0 else len(mutations)
        else:
            mutations = []
            total_iters = args.iterations

        for it in range(1, total_iters + 1):
            if provider == "builtin-mutations":
                mut_name, cand_code = mutations[it - 1]
            else:
                sys_p, usr_p = build_evolution_prompt(args.arch, best_code, best_record, records, it)
                mut_name = f"llm_iter_{it:02d}"
                try:
                    raw_resp = call_llm_api(
                        provider=provider,
                        model=model_name,
                        system_prompt=sys_p,
                        user_prompt=usr_p,
                        api_base=args.api_base,
                    )
                    cand_code = extract_cuda_code(raw_resp)
                except Exception as exc:
                    err_rec = CandidateRecord(
                        iteration=it,
                        arch=args.arch,
                        provider=provider,
                        model=model_name,
                        mutation_name=mut_name,
                        timestamp_unix=time.time(),
                        reject_reason="stage0_llm_error",
                        error_excerpt=f"{type(exc).__name__}: {str(exc)[:300]}",
                    )
                    records.append(err_rec)
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(asdict(err_rec)) + "\n")
                    print(f"[iter {it:02d} | {mut_name:<24}] REJECTED (stage0_llm_error) | {err_rec.error_excerpt[:120]}", flush=True)
                    continue

            rec = evaluate_candidate(it, mut_name, cand_code, is_baseline=False)
            records.append(rec)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(rec)) + "\n")

            if rec.accepted:
                best_code = cand_code
                best_record = rec
                (out_dir / "best_w4a16_gemv.cu").write_text(best_code, encoding="utf-8")

            # Always restore active best kernel to workspace between iterations
            kernel_path.write_text(best_code if args.apply_best else original_code, encoding="utf-8")

            status = "ACCEPTED *" if rec.accepted else f"REJECTED ({rec.reject_reason})"
            ms_s = f"{rec.weighted_gemv_ms:.3f}ms" if rec.weighted_gemv_ms is not None else "N/A"
            gb_s = f"{rec.achieved_gbps:.1f} GB/s" if rec.achieved_gbps is not None else "N/A"
            err_s = f"{rec.max_abs_err:.5f}" if rec.max_abs_err is not None else "N/A"
            print(
                f"[iter {it:02d} | {mut_name:<24}] {status:<30} | gemv={ms_s} ({gb_s}) "
                f"| err={err_s} | flip={rec.flip_rate} | tok/s={rec.decode_tok_s}",
                flush=True,
            )
    finally:
        # Atomic rollback guarantee: never leave a rejected/broken candidate in engine/kernels/w4a16_gemv.cu
        kernel_path.write_text(best_code if args.apply_best else original_code, encoding="utf-8")

    pareto = compute_pareto_frontier(records)
    base_ms = records[0].weighted_gemv_ms
    best_ms = best_record.weighted_gemv_ms if best_record else base_ms
    summary = {
        "arch": args.arch,
        "provider": provider,
        "model": model_name,
        "iterations": len(records) - 1,
        "best_iteration": best_record.iteration if best_record else 0,
        "best_mutation": best_record.mutation_name if best_record else "baseline",
        "baseline_gemv_ms": base_ms,
        "best_gemv_ms": best_ms,
        "baseline_gbps": records[0].achieved_gbps,
        "best_gbps": best_record.achieved_gbps if best_record else records[0].achieved_gbps,
        "speedup": (base_ms / best_ms) if (base_ms and best_ms) else 1.0,
        "baseline_decode_tok_s": records[0].decode_tok_s,
        "best_decode_tok_s": best_record.decode_tok_s if best_record else records[0].decode_tok_s,
        "pareto_frontier": pareto,
        "log_jsonl": str(log_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n=== Evolution Complete ({args.arch}) ===\n"
        f"  Best: iter {summary['best_iteration']} ({summary['best_mutation']}) | "
        f"{summary['baseline_gemv_ms']:.3f}ms -> {summary['best_gemv_ms']:.3f}ms ({summary['speedup']:.2f}x) | "
        f"{summary['baseline_gbps']:.1f} -> {summary['best_gbps']:.1f} GB/s\n"
        f"  JSONL log: {log_path} | Pareto points: {len(pareto)}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 4: Verified Autonomous CUDA Kernel Evolution Harness")
    parser.add_argument("--arch", choices=["sm_75", "sm_89"], default="sm_75")
    parser.add_argument(
        "--provider",
        choices=["auto", "gemini", "openai", "openrouter", "anthropic", "builtin-mutations"],
        default="auto",
    )
    parser.add_argument("--model", type=str, default=None, help="Override LLM model name")
    parser.add_argument("--api-base", type=str, default=None, help="Optional custom HTTP API endpoint")
    parser.add_argument("--iterations", type=int, default=5, help="Number of evolutionary iterations")
    parser.add_argument("--warmup", type=int, default=100, help="cudaEvent warmup iterations")
    parser.add_argument("--iters", type=int, default=1000, help="cudaEvent timed iterations")
    parser.add_argument("--q4steer", type=Path, default=None, help="Optional .q4steer model for Stage 3 parity gate")
    parser.add_argument("--ref-cache", type=Path, default=None, help="Optional HF reference .npz for Stage 3 parity gate")
    parser.add_argument("--parity-tokens", type=int, default=100, help="Greedy tokens for Stage 3 parity gate")
    parser.add_argument("--nvcc", type=str, default="nvcc")
    parser.add_argument("--out-dir", type=Path, default=Path("results/evolve_sm75"))
    parser.add_argument("--include-drift-probe", action="store_true", help="Include FP16-accum Pareto drift probe in builtin-mutations")
    parser.add_argument("--stage3-all", action="store_true", help="Run Stage 3 parity even on candidates slower than 1.05x best")
    parser.add_argument("--apply-best", action="store_true", help="Write strictly verified best kernel back to engine/kernels/w4a16_gemv.cu")
    parser.add_argument("--dry-run-cpu", action="store_true", help="Run deterministic CPU-only simulation without nvcc/GPU")
    args = parser.parse_args()

    run_evolution(args)


if __name__ == "__main__":
    main()
