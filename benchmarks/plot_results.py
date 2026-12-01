#!/usr/bin/env python3
"""
Milestone 5: Publication-Ready Paper Figure Generator (300 DPI).

Generates 4 figures in `--out-dir` (default `results/figures/`):
  1. fig1_roofline.png               - Tesla T4 HBM bandwidth & tok/s progression vs 300 GB/s roof
  2. fig2_fusion_overhead.png        - Fused K=0 vs Fused K=4 (+Telemetry) vs Unfused 2-Pass latency
  3. fig3_evolution_convergence.png  - Autonomous kernel evolution convergence curve
  4. fig4_speed_vs_drift_pareto.png  - Speed-vs-Drift Pareto frontier with Stage 2/3 verification gates
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_data(systems_json: Path | None, evolve_jsonl: Path | None) -> dict[str, Any]:
    if systems_json is not None and systems_json.exists():
        data = json.loads(systems_json.read_text(encoding="utf-8"))
    else:
        from run_systems_bench import make_measured_sm75_report
        data = make_measured_sm75_report()

    if evolve_jsonl is not None and evolve_jsonl.exists():
        trace = []
        for line in evolve_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("compile_ok") and r.get("achieved_gbps") is not None:
                trace.append({
                    "iter": r["iteration"],
                    "name": r.get("mutation_name", f"iter_{r['iteration']}"),
                    "tok_s": r.get("decode_tok_s") or 0.0,
                    "gbps": r.get("achieved_gbps") or 0.0,
                    "err": r.get("max_abs_err") or 0.0,
                    "flip": r.get("flip_rate") if r.get("flip_rate") is not None else 0.0,
                    "accepted": bool(r.get("accepted")),
                })
        if trace:
            data["evolution_trace_sm75"] = trace
    return data


def plot_fig1_roofline(data: dict[str, Any], out_dir: Path) -> Path:
    variants = data["variants"]
    labels = ["Milestone 3\nBaseline", "Hand-Tuned\n(2-row/warp)", "LLM-Optimized\n(Fused K=0)", "LLM-Optimized\n(Fused K=3+Tel)"]
    keys = ["baseline_w4a16_m3", "hand_tuned_vec_x128_2rows", "llm_optimized_fused_k0", "llm_optimized_fused_k3_steered"]
    gbps = [variants[k].get("effective_decode_gbps", variants[k]["achieved_gbps"]) for k in keys]
    toks = [variants[k]["decode_tok_s"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)
    colors = ["#6C757D", "#1F77B4", "#2CA02C", "#17BECF"]

    bars1 = ax1.bar(labels, gbps, color=colors, width=0.55, edgecolor="black", linewidth=0.7)
    ax1.axhline(300.0, color="#D62728", linestyle="--", linewidth=1.6, label="T4 Theoretical Peak (300 GB/s)")
    ax1.axhline(240.0, color="#FF7F0E", linestyle=":", linewidth=1.6, label="T4 Practical STREAM Ceiling (~240 GB/s)")
    ax1.set_ylabel("Effective End-to-End HBM Bandwidth (GB/s)", fontweight="bold")
    ax1.set_title("Tesla T4 (sm_75) HBM Bandwidth Utilization", fontweight="bold")
    ax1.set_ylim(0, 330)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=8.5, loc="upper left")
    for b, v in zip(bars1, gbps):
        ax1.text(b.get_x() + b.get_width() / 2, v + 6, f"{v:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    bars2 = ax2.bar(labels, toks, color=colors, width=0.55, edgecolor="black", linewidth=0.7)
    ax2.set_ylabel("End-to-End 7B Decode (tok/s)", fontweight="bold")
    ax2.set_title("Qwen2.5-Coder-7B Decode Throughput (100/100 Parity)", fontweight="bold")
    ax2.set_ylim(0, max(toks) * 1.22)
    ax2.grid(axis="y", alpha=0.3)
    for b, v in zip(bars2, toks):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    p = out_dir / "fig1_roofline.png"
    plt.savefig(p)
    plt.close(fig)
    return p


def plot_fig2_fusion_overhead(data: dict[str, Any], out_dir: Path) -> Path:
    fb = data["fusion_microbench"]
    labels = ["Fused K=0\n(Unsteered)", "Fused K=4\n(1-Pass + Telemetry)", "Unfused K=4\n(2-Pass Baseline)"]
    per_layer = [fb["fused_k0_us"], fb["fused_k4_us"], fb["unfused_k4_us"]]
    total_28 = [v * 28.0 for v in per_layer]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
    colors = ["#4C78A8", "#2CA02C", "#D62728"]

    b1 = ax1.bar(labels, per_layer, color=colors, width=0.5, edgecolor="black", linewidth=0.7)
    ax1.set_ylabel("Latency per Layer (us)", fontweight="bold")
    ax1.set_title("RQ1: Single-Pass Steering + RMSNorm (d=3584, T4)", fontweight="bold")
    ax1.set_ylim(0, max(per_layer) * 1.25)
    ax1.grid(axis="y", alpha=0.3)
    for b, v in zip(b1, per_layer):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.2f} us", ha="center", fontweight="bold", fontsize=9)

    b2 = ax2.bar(labels, total_28, color=colors, width=0.5, edgecolor="black", linewidth=0.7)
    ax2.set_ylabel("Total 28-Layer Overhead (us)", fontweight="bold")
    ax2.set_title(f"Full-Model Steering Cost ({fb['fusion_speedup']:.2f}x Fusion Speedup)", fontweight="bold")
    ax2.set_ylim(0, max(total_28) * 1.25)
    ax2.grid(axis="y", alpha=0.3)
    for b, v in zip(b2, total_28):
        ax2.text(b.get_x() + b.get_width() / 2, v + 18, f"{v:.1f} us", ha="center", fontweight="bold", fontsize=9)

    plt.tight_layout()
    p = out_dir / "fig2_fusion_overhead.png"
    plt.savefig(p)
    plt.close(fig)
    return p


def plot_fig3_evolution_convergence(data: dict[str, Any], out_dir: Path) -> Path:
    trace = [t for t in data["evolution_trace_sm75"] if t.get("tok_s") is not None]
    iters = [t["iter"] for t in trace]
    toks = [float(t["tok_s"]) for t in trace]
    acc = [bool(t["accepted"]) for t in trace]

    best_so_far = []
    cur = 0.0
    for v, ok in zip(toks, acc):
        if ok and v > cur:
            cur = v
        best_so_far.append(cur)

    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=300)
    ax.plot(iters, best_so_far, color="#2CA02C", linewidth=2.4, label="Verified Best (0% Flip, err < 1e-2)")
    for i, v, ok, t in zip(iters, toks, acc, trace):
        ax.scatter([i], [v], s=85, zorder=5, color="#2CA02C" if ok else "#D62728", marker="o" if ok else "x")
        if t.get("m5_3trial_tok_s") is not None:
            label = f"{t['name']}\n({v:.2f} evo / {t['m5_3trial_tok_s']:.2f} M5)"
        else:
            label = t["name"]
        ax.annotate(label, (i, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5)

    ax.set_xlabel("Evolution Iteration (iter 3 rejected at Stage 2 before decode)", fontweight="bold")
    ax.set_ylabel("End-to-End 7B Decode (tok/s)", fontweight="bold")
    ax.set_title("RQ4: Verified Autonomous Kernel Evolution on Tesla T4 (sm_75)", fontweight="bold")
    ax.set_ylim(0, max(toks) * 1.28)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    p = out_dir / "fig3_evolution_convergence.png"
    plt.savefig(p)
    plt.close(fig)
    return p


def plot_fig4_speed_vs_drift_pareto(data: dict[str, Any], out_dir: Path) -> Path:
    trace = data["evolution_trace_sm75"]
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=300)

    for t in trace:
        err = max(float(t["err"]), 1e-4)
        gbps = float(t["gbps"])
        tok_s = t.get("tok_s")
        ok = bool(t["accepted"])
        color = "#2CA02C" if ok else ("#FF7F0E" if err < 1.0 else "#D62728")
        marker = "o" if ok else "X"
        ax.scatter([err], [gbps], s=100, color=color, marker=marker, edgecolor="black", linewidth=0.6, zorder=5)
        sub = f"{gbps:.1f} GB/s | {tok_s:.2f} tok/s" if tok_s is not None else f"{gbps:.1f} GB/s | S2 rejected"
        ax.annotate(f"{t['name']}\n({sub})", (err, gbps), textcoords="offset points", xytext=(6, 4), fontsize=7.5)

    ax.axvline(1e-2, color="#D62728", linestyle="--", linewidth=1.8, label="Stage 2 FP32 Accuracy Gate (max_err < 1e-2)")
    ax.set_xscale("log")
    ax.set_xlabel("Max Absolute Error vs FP32 Reference (log scale)", fontweight="bold")
    ax.set_ylabel("Measured Weighted GEMV HBM Bandwidth (GB/s)", fontweight="bold")
    ax.set_title("RQ4: Bandwidth-vs-Drift Pareto Frontier (Verified vs Rejected Kernels)", fontweight="bold")
    ax.set_ylim(0, max(float(t["gbps"]) for t in trace) * 1.22)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    p = out_dir / "fig4_speed_vs_drift_pareto.png"
    plt.savefig(p)
    plt.close(fig)
    return p


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 5: Generate all 4 publication-ready paper figures.")
    parser.add_argument("--systems-json", type=Path, default=Path("results/systems_bench_sm75.json"))
    parser.add_argument("--evolve-jsonl", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = load_data(args.systems_json, args.evolve_jsonl)
    paths = [
        plot_fig1_roofline(data, args.out_dir),
        plot_fig2_fusion_overhead(data, args.out_dir),
        plot_fig3_evolution_convergence(data, args.out_dir),
        plot_fig4_speed_vs_drift_pareto(data, args.out_dir),
    ]
    for p in paths:
        print(f"Generated figure -> {p}")


if __name__ == "__main__":
    main()
