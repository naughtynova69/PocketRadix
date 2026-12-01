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


plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "mathtext.fontset": "stix",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.linestyle": "--",
        "grid.alpha": 0.35,
    }
)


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
    labels = [
        "M3\nBaseline",
        "Hand-Tuned\n(2-row/warp)",
        "LLM-Opt.\n" + r"($K=0$)",
        "LLM-Opt.\n" + r"($K=3$+Tel)",
    ]
    keys = ["baseline_w4a16_m3", "hand_tuned_vec_x128_2rows", "llm_optimized_fused_k0", "llm_optimized_fused_k3_steered"]
    gbps = [variants[k].get("effective_decode_gbps", variants[k]["achieved_gbps"]) for k in keys]
    toks = [variants[k]["decode_tok_s"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=300)
    colors = ["#64748B", "#2563EB", "#059669", "#0891B2"]

    bars1 = ax1.bar(labels, gbps, color=colors, width=0.52, edgecolor="#1E293B", linewidth=0.7)
    ax1.axhline(300.0, color="#DC2626", linestyle="--", linewidth=1.5, label="T4 Theoretical Peak (300 GB/s)")
    ax1.axhline(240.0, color="#D97706", linestyle=":", linewidth=1.6, label=r"T4 Practical STREAM ($\approx$240 GB/s)")
    ax1.set_ylabel("Effective End-to-End HBM Bandwidth (GB/s)", fontweight="bold")
    ax1.set_title(r"Tesla T4 ($\mathrm{sm\_75}$) HBM Bandwidth Utilization", fontweight="bold", pad=10)
    ax1.set_ylim(0, 335)
    ax1.grid(axis="y")
    ax1.legend(fontsize=8.5, loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    for b, v in zip(bars1, gbps):
        ax1.text(b.get_x() + b.get_width() / 2, v + 6, f"{v:.1f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0F172A")

    bars2 = ax2.bar(labels, toks, color=colors, width=0.52, edgecolor="#1E293B", linewidth=0.7)
    ax2.set_ylabel("End-to-End 7B Decode (tok/s)", fontweight="bold")
    ax2.set_title("Qwen2.5-Coder-7B Decode Throughput (100/100 Parity)", fontweight="bold", pad=10)
    ax2.set_ylim(0, max(toks) * 1.24)
    ax2.grid(axis="y")
    for b, v in zip(bars2, toks):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.2f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0F172A")

    plt.tight_layout()
    p = out_dir / "fig1_roofline.png"
    plt.savefig(p)
    plt.close(fig)
    return p


def plot_fig2_fusion_overhead(data: dict[str, Any], out_dir: Path) -> Path:
    fb = data["fusion_microbench"]
    labels = [
        r"Fused $K=0$" + "\n(Unsteered)",
        r"Fused $K=4$" + "\n(1-Pass + Tel.)",
        r"Unfused $K=4$" + "\n(2-Pass Base)",
    ]
    per_layer = [fb["fused_k0_us"], fb["fused_k4_us"], fb["unfused_k4_us"]]
    total_28 = [v * 28.0 for v in per_layer]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6), dpi=300)
    colors = ["#2563EB", "#059669", "#DC2626"]

    b1 = ax1.bar(labels, per_layer, color=colors, width=0.48, edgecolor="#1E293B", linewidth=0.7)
    ax1.set_ylabel(r"Latency per Layer ($\mu\mathrm{s}$)", fontweight="bold")
    ax1.set_title(r"RQ1: Single-Pass Steering + RMSNorm ($d=3584$, T4)", fontweight="bold", pad=10)
    ax1.set_ylim(0, max(per_layer) * 1.26)
    ax1.grid(axis="y")
    for b, v in zip(b1, per_layer):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.65, rf"${v:.2f}\;\mu\mathrm{{s}}$", ha="center", fontweight="bold", fontsize=9.2, color="#0F172A")

    b2 = ax2.bar(labels, total_28, color=colors, width=0.48, edgecolor="#1E293B", linewidth=0.7)
    ax2.set_ylabel(r"Total 28-Layer Cost ($\mu\mathrm{s}$)", fontweight="bold")
    ax2.set_title(rf"Full-Model Steering Cost (${fb['fusion_speedup']:.2f}\times$ Fusion Speedup)", fontweight="bold", pad=10)
    ax2.set_ylim(0, max(total_28) * 1.26)
    ax2.grid(axis="y")
    for b, v in zip(b2, total_28):
        ax2.text(b.get_x() + b.get_width() / 2, v + 18, rf"${v:.1f}\;\mu\mathrm{{s}}$", ha="center", fontweight="bold", fontsize=9.2, color="#0F172A")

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

    fig, ax = plt.subplots(figsize=(9.2, 4.9), dpi=300)
    ax.plot(iters, best_so_far, color="#059669", linewidth=2.3, label=r"Verified Best ($0\%$ Flip, $\max|\Delta| < 10^{-2}$)")

    offsets = {
        0: (10, -18),
        1: (-8, 10),
        2: (0, -22),
        4: (-26, 10),
        5: (-28, 10),
    }
    for i, v, ok, t in zip(iters, toks, acc, trace):
        ax.scatter([i], [v], s=92, zorder=5, color="#059669" if ok else "#DC2626", marker="o" if ok else "X", edgecolor="#0F172A", linewidth=0.6)
        if t.get("m5_3trial_tok_s") is not None:
            label = f"{t['name']}\n({v:.2f} evo / {t['m5_3trial_tok_s']:.2f} M5)"
        else:
            label = f"{t['name']}\n({v:.2f} tok/s)"
        dx, dy = offsets.get(i, (0, 10))
        ax.annotate(label, (i, v), textcoords="offset points", xytext=(dx, dy), ha="center", fontsize=8.0, color="#0F172A")

    ax.set_xlabel("Evolution Iteration (iter 3 rejected at Stage 2 before decode)", fontweight="bold")
    ax.set_ylabel("End-to-End 7B Decode (tok/s)", fontweight="bold")
    ax.set_title(r"RQ4: Verified Autonomous Kernel Evolution on Tesla T4 ($\mathrm{sm\_75}$)", fontweight="bold", pad=10)
    ax.set_xlim(-0.5, max(iters) + 0.65)
    ax.set_ylim(0, max(toks) * 1.28)
    ax.grid(True)
    ax.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    plt.tight_layout()
    p = out_dir / "fig3_evolution_convergence.png"
    plt.savefig(p)
    plt.close(fig)
    return p


def plot_fig4_speed_vs_drift_pareto(data: dict[str, Any], out_dir: Path) -> Path:
    trace = data["evolution_trace_sm75"]
    fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=300)

    label_coords = {
        "llm_iter_01_uint4_4rows": (0.016, 194.0, "left"),
        "vec_x128_2rows_sumx": (0.016, 166.0, "left"),
        "vec_x128_4rows_sumx": (0.016, 138.0, "left"),
        "baseline_m3": (0.0052, 82.0, "left"),
        "pareto_probe_fp16_accum": (0.11, 113.0, "left"),
        "llm_iter_10_hallucinated": (320.0, 52.0, "right"),
    }

    for t in trace:
        err = max(float(t["err"]), 1e-4)
        gbps = float(t["gbps"])
        tok_s = t.get("tok_s")
        ok = bool(t["accepted"])
        color = "#059669" if ok else ("#D97706" if err < 1.0 else "#DC2626")
        marker = "o" if ok else "X"
        ax.scatter([err], [gbps], s=105, color=color, marker=marker, edgecolor="#0F172A", linewidth=0.7, zorder=5)
        sub = f"{gbps:.1f} GB/s | {tok_s:.2f} tok/s" if tok_s is not None else f"{gbps:.1f} GB/s | S2 rejected"
        tx, ty, ha = label_coords.get(t["name"], (err * 1.4, gbps + 8.0, "left"))
        ax.annotate(
            f"{t['name']}\n({sub})",
            xy=(err, gbps),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha,
            va="center",
            fontsize=8.0,
            color="#0F172A",
            arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.9, "shrinkA": 2, "shrinkB": 5},
        )

    ax.axvline(1e-2, color="#DC2626", linestyle="--", linewidth=1.7, label=r"Stage 2 Accuracy Gate ($\max|\Delta| < 10^{-2}$)")
    ax.set_xscale("log")
    ax.set_xlim(1.2e-3, 3.0e3)
    ax.set_xlabel("Max Absolute Error vs. FP32 Reference (log scale)", fontweight="bold")
    ax.set_ylabel("Measured Weighted GEMV HBM Bandwidth (GB/s)", fontweight="bold")
    ax.set_title("RQ4: Bandwidth-vs-Drift Pareto Frontier (Verified vs. Rejected Kernels)", fontweight="bold", pad=10)
    ax.set_ylim(0, 222)
    ax.grid(True, which="both")
    ax.legend(loc="upper right", fontsize=8.6, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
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
