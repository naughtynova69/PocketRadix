#!/usr/bin/env python3
"""
Local CPU unit tests for Milestone 4 (optimizer/evolve_kernels.py).
Verifies prompt loading, CUDA extraction, static safety checks, ptxas parsing,
strict 4-stage promotion vs Pareto logging, rollback safety, and --dry-run-cpu.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

OPT_DIR = Path(__file__).resolve().parent
if str(OPT_DIR) not in sys.path:
    sys.path.insert(0, str(OPT_DIR))

import evolve_kernels as ek  # noqa: E402


def test_prompts_and_builtin_mutations() -> None:
    for arch in ("sm_75", "sm_89"):
        text = ek.load_arch_prompt(arch)
        assert "launch_w4a16_gemv" in text, f"{arch} prompt missing ABI"
        assert "300 GB/s" in text, f"{arch} prompt missing HBM roofline"

    muts = ek.get_builtin_mutations(include_drift_probe=True)
    assert len(muts) == 4
    for name, code in muts:
        ok, err = ek.static_safety_check(code)
        assert ok, f"builtin mutation '{name}' failed static safety: {err}"
    print("[PASS] Prompts (sm_75, sm_89) & 4 builtin CUDA mutations passed static safety")


def test_extract_and_sanitizer() -> None:
    raw = 'Here is the optimized kernel:\n```cuda\n#include "kernels.cuh"\nvoid launch_w4a16_gemv() {}\n```\nDone.'
    code = ek.extract_cuda_code(raw)
    assert code.startswith('#include "kernels.cuh"')
    ok, _ = ek.static_safety_check(code)
    assert ok

    bad_bf16 = '#include "kernels.cuh"\n#include <cuda_bf16.h>\nvoid launch_w4a16_gemv() {}\n'
    ok, reason = ek.static_safety_check(bad_bf16)
    assert not ok and "bf16" in reason.lower()

    bad_cublas = '#include "kernels.cuh"\n#include <cublas_v2.h>\nvoid launch_w4a16_gemv() {}\n'
    ok, reason = ek.static_safety_check(bad_cublas)
    assert not ok and "cublas" in reason.lower()

    bad_missing = '#include "kernels.cuh"\nvoid foo() {}\n'
    ok, reason = ek.static_safety_check(bad_missing)
    assert not ok and "launch_w4a16_gemv" in reason

    # Gemini 3 multi-part response extraction (ignores thought parts)
    mock_g3 = {
        "candidates": [{
            "content": {
                "parts": [
                    {"thought": True, "text": "internal reasoning..."},
                    {"text": '```cuda\n#include "kernels.cuh"\nvoid launch_w4a16_gemv() {}\n```'},
                ]
            }
        }]
    }
    extracted = ek.extract_cuda_code(ek.extract_gemini_response_text(mock_g3))
    assert "internal reasoning" not in extracted and "launch_w4a16_gemv" in extracted
    print("[PASS] CUDA fence extraction, Gemini 3 multi-part parser & static sanitizer")


def test_ptxas_and_gate_parsers() -> None:
    sample_stderr = (
        "ptxas info : Function properties for k1\n"
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info : Used 48 registers, used 1 barriers, 180 bytes smem, 412 bytes cmem[0]\n"
        "ptxas info : Used 32 registers, used 0 barriers, 64 bytes smem, 380 bytes cmem[0]\n"
    )
    ptx = ek.parse_ptxas_output(sample_stderr)
    assert ptx.registers == 48
    assert ptx.smem_bytes == 180
    assert ptx.spill_stores == 0 and ptx.spill_loads == 0

    sample_stdout = 'GATE_JSON:{"max_abs_err":0.001926,"weighted_gemv_ms":24.5,"achieved_gbps":192.4}\n'
    parsed = ek.parse_gate_json(sample_stdout)
    assert parsed is not None and abs(parsed["weighted_gemv_ms"] - 24.5) < 1e-6

    toks = ek.parse_bench_decode_tok_s("[BENCH] prefill: 62 tok in 1.930 s (32.12 tok/s) | decode: 99 tok in 3.130 s (31.63 tok/s)")
    assert toks is not None and abs(toks - 31.63) < 1e-6
    print("[PASS] ptxas, GATE_JSON, and --bench parsers")


def test_promotion_and_pareto() -> None:
    base_ms = 29.5
    # Fast but drifting -> MUST be rejected (stage3_flip_rate)
    drifting = ek.CandidateRecord(
        iteration=1, arch="sm_75", provider="test", model="test", mutation_name="drift",
        timestamp_unix=0.0, static_ok=True, compile_ok=True, accuracy_ok=True,
        max_abs_err=0.008, stage3_ran=True, parity_ok=False, flip_rate=0.04,
        weighted_gemv_ms=19.2, achieved_gbps=246.0,
    )
    ok, reason = ek.evaluate_promotion(drifting, base_ms)
    assert not ok and reason == "stage3_flip_rate"

    # Accurate, 0% flip, strictly faster -> MUST be accepted
    winner = ek.CandidateRecord(
        iteration=2, arch="sm_75", provider="test", model="test", mutation_name="winner",
        timestamp_unix=0.0, static_ok=True, compile_ok=True, accuracy_ok=True,
        max_abs_err=0.0018, stage3_ran=True, parity_ok=True, flip_rate=0.0,
        weighted_gemv_ms=20.8, achieved_gbps=227.2,
    )
    ok, reason = ek.evaluate_promotion(winner, base_ms)
    assert ok and reason == ""

    # Pareto frontier should contain BOTH drifting (fastest) and winner (zero-drift)
    pareto = ek.compute_pareto_frontier([drifting, winner])
    assert len(pareto) == 2
    assert pareto[0]["mutation_name"] == "drift"
    assert pareto[1]["mutation_name"] == "winner"
    print("[PASS] Strict 4-stage promotion gate & Speed-vs-Drift Pareto frontier")


def test_dry_run_cpu() -> None:
    with tempfile.TemporaryDirectory() as td:
        args = argparse.Namespace(arch="sm_75", out_dir=Path(td), dry_run_cpu=True)
        summary = ek.run_dry_run_cpu(args)
        assert summary["best_iteration"] == 4
        assert summary["speedup"] > 1.3
        assert len(summary["pareto_frontier"]) == 2
        lines = (Path(td) / "evolution.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 5
        recs = [json.loads(l) for l in lines]
        assert recs[2]["accepted"] is False and recs[2]["reject_reason"] == "stage3_flip_rate"
        assert recs[4]["accepted"] is True
    print("[PASS] Full --dry-run-cpu pipeline & JSONL telemetry")


def main() -> None:
    test_prompts_and_builtin_mutations()
    test_extract_and_sanitizer()
    test_ptxas_and_gate_parsers()
    test_promotion_and_pareto()
    test_dry_run_cpu()
    print("\nALL MILESTONE 4 CPU TESTS PASSED.")


if __name__ == "__main__":
    main()
