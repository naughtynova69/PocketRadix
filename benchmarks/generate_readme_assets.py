#!/usr/bin/env python3
"""
Generate publication-grade static vector SVG diagrams for README.md.

Uses Matplotlib with `svg.fonttype = "path"` and `mathtext.fontset = "stix"` so all
labels and STIX/LaTeX mathematical expressions are baked directly into vector `<path>`
outlines (zero `<text>` tags, zero browser/OS font fallback discrepancies).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def configure_style() -> None:
    plt.rcParams.update(
        {
            "svg.fonttype": "path",
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "stix",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        }
    )


def _add_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    linewidth: float = 1.25,
    radius: float = 0.018,
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _add_arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = "#475569",
    linewidth: float = 1.6,
    rad: float = 0.0,
) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=5.5,head_width=3.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=linewidth,
        zorder=4,
    )
    ax.add_patch(arr)


def build_single_pass_kernel(out_svg: Path, preview_png: Path | None = None) -> None:
    fig = plt.figure(figsize=(11.5, 4.1), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Outer paper-white frame
    _add_card(ax, 0.012, 0.025, 0.976, 0.950, "#FFFFFF", "#CBD5E1", linewidth=1.3, radius=0.022, zorder=1)
    # Header band
    _add_card(ax, 0.012, 0.825, 0.976, 0.150, "#F8FAFC", "#CBD5E1", linewidth=1.1, radius=0.018, zorder=1)
    ax.plot([0.012, 0.988], [0.825, 0.825], color="#CBD5E1", linewidth=1.0, zorder=2)

    ax.text(
        0.032,
        0.900,
        r"fused_subspace_steer_rmsnorm.cu — Single-Pass Rank-$k$ Steering + RMSNorm",
        ha="left",
        va="center",
        fontsize=10.6,
        fontweight="bold",
        color="#0F172A",
        zorder=5,
    )
    ax.text(
        0.968,
        0.900,
        r"$d = 3584,\;\; k \leq 4$  (FP16 / FP32 accum.)",
        ha="right",
        va="center",
        fontsize=9.2,
        color="#334155",
        zorder=5,
    )

    stages = [
        {
            "title": "1. Coalesced Load",
            "math": r"$h = x + \Delta x$",
            "desc": "1 HBM read into registers\n" + r"$U_\ell$ L2-resident (588–784 KB)",
            "bg": "#EFF6FF",
            "border": "#2563EB",
            "title_c": "#1D4ED8",
        },
        {
            "title": "2. Dual Warp Reduce",
            "math": r"$\|h\|_2^2$  &  $p_j = \langle h, u_{\ell,j}\rangle$",
            "desc": "Simultaneous FP32 shuffle\n180 B shared memory",
            "bg": "#ECFEFF",
            "border": "#0891B2",
            "title_c": "#0E7490",
        },
        {
            "title": "3. Gate & Telemetry",
            "math": r"$c_j = \mathrm{gate}(p_j, \tau_{\ell,j}, \alpha_j)$",
            "desc": "Suppress / amplify gating\nOptional " + r"$p_j$" + " ring-buffer log",
            "bg": "#FFFBEB",
            "border": "#D97706",
            "title_c": "#B45309",
        },
        {
            "title": "4. Single-Pass Norm",
            "math": r"$\mathrm{RMSNorm}(h') \odot \gamma$",
            "desc": r"$h' = h + \sum_j c_j u_{\ell,j}$" + "\n1 HBM write (0 extra reads)",
            "bg": "#ECFDF5",
            "border": "#059669",
            "title_c": "#047857",
        },
    ]

    x_starts = [0.032, 0.273, 0.514, 0.755]
    box_w = 0.213
    box_y = 0.375
    box_h = 0.390

    for idx, (x0, st) in enumerate(zip(x_starts, stages)):
        _add_card(ax, x0, box_y, box_w, box_h, st["bg"], st["border"], linewidth=1.35, radius=0.016, zorder=2)
        cx = x0 + box_w / 2.0
        ax.text(cx, box_y + 0.326, st["title"], ha="center", va="center", fontsize=10.3, fontweight="bold", color=st["title_c"], zorder=5)
        ax.text(cx, box_y + 0.212, st["math"], ha="center", va="center", fontsize=10.8, color="#0F172A", zorder=5)
        ax.text(cx, box_y + 0.086, st["desc"], ha="center", va="center", fontsize=8.4, color="#334155", linespacing=1.55, zorder=5)
        if idx < len(stages) - 1:
            _add_arrow(ax, x0 + box_w + 0.003, box_y + box_h / 2.0, x_starts[idx + 1] - 0.003, box_y + box_h / 2.0, color="#475569")

    # Bottom Algebraic Identity Callout
    _add_card(ax, 0.032, 0.068, 0.936, 0.252, "#F8FAFC", "#CBD5E1", linewidth=1.15, radius=0.016, zorder=2)
    ax.text(
        0.500,
        0.228,
        r"Exact Norm Identity:   $\|h'\|_2^2 = \|h\|_2^2 + \sum_{j=1}^{k}\left(2\,c_j\,p_j + c_j^2\right)$    where $U_\ell^\top U_\ell = I_k$",
        ha="center",
        va="center",
        fontsize=11.8,
        color="#0F172A",
        zorder=5,
    )
    ax.text(
        0.500,
        0.118,
        r"Tesla T4 ($\mathrm{sm\_75}$): $10.651\,\mu\mathrm{s}$/layer vs. $25.417\,\mu\mathrm{s}$/layer unfused ($2.39\times$ speedup)   |   $K=3$ E2E overhead: $+0.82\%$ ($46.92$ vs. $47.31$ tok/s)",
        ha="center",
        va="center",
        fontsize=9.3,
        color="#334155",
        zorder=5,
    )

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", bbox_inches="tight", pad_inches=0.04)
    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_png, format="png", dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def build_architecture_overview(out_svg: Path, preview_png: Path | None = None) -> None:
    fig = plt.figure(figsize=(11.5, 3.7), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    _add_card(ax, 0.012, 0.025, 0.976, 0.950, "#FFFFFF", "#CBD5E1", linewidth=1.3, radius=0.022, zorder=1)
    _add_card(ax, 0.012, 0.815, 0.976, 0.160, "#F8FAFC", "#CBD5E1", linewidth=1.1, radius=0.018, zorder=1)
    ax.plot([0.012, 0.988], [0.815, 0.815], color="#CBD5E1", linewidth=1.0, zorder=2)

    ax.text(
        0.032,
        0.895,
        "Q4Steer Architecture — Offline Subspace Prep to Zero-Dependency CUDA Runtime",
        ha="left",
        va="center",
        fontsize=10.6,
        fontweight="bold",
        color="#0F172A",
        zorder=5,
    )
    ax.text(
        0.968,
        0.895,
        r"Qwen2.5-Coder-7B  ($L=28,\; d=3584$, GQA 7:1)",
        ha="right",
        va="center",
        fontsize=9.2,
        color="#334155",
        zorder=5,
    )

    cols = [
        {
            "x": 0.032,
            "w": 0.210,
            "bg": "#F8FAFC",
            "border": "#64748B",
            "title_c": "#334155",
            "title": "1. Offline Prep (prep/)",
            "body": (
                "• Contrastive activations\n"
                "  (FP16 & W4A16 RTN)\n"
                "• FP64 Gram–Schmidt\n"
                r"  ($U_\ell^\top U_\ell = I_k$)" + "\n"
                "• Group-128 quantization"
            ),
        },
        {
            "x": 0.268,
            "w": 0.195,
            "bg": "#EFF6FF",
            "border": "#2563EB",
            "title_c": "#1D4ED8",
            "title": "2. Binary (.q4steer)",
            "body": (
                "• Magic Q4ST v1 header\n"
                "• 64-byte aligned sections\n"
                "• Packed uint32 INT4 +\n"
                "  FP16 scales & zeros\n"
                "• 4.514 GiB + 588–784 KB"
            ),
        },
        {
            "x": 0.489,
            "w": 0.246,
            "bg": "#ECFDF5",
            "border": "#059669",
            "title_c": "#047857",
            "title": "3. Zero-Dep CUDA (engine/)",
            "body": (
                "Pure C++17 + nvcc (sm_75, sm_89)\n"
                "• w4a16_gemv (47.31 tok/s)\n"
                "• fused_subspace_steer_rmsnorm\n"
                "• rope_kv_cache & gqa_flash_decode\n"
                "• fused_swiglu, sample & HTTP API"
            ),
        },
        {
            "x": 0.761,
            "w": 0.207,
            "bg": "#FFFBEB",
            "border": "#D97706",
            "title_c": "#B45309",
            "title": "4. Evolution & Eval",
            "body": (
                "optimizer/ & benchmarks/\n"
                "1. nvcc clean build\n"
                r"2. FP32 $\max|\Delta| < 10^{-2}$" + "\n"
                "3. 100/100 greedy parity\n"
                "4. Latency & E2E decode"
            ),
        },
    ]

    box_y = 0.225
    box_h = 0.525
    for idx, c in enumerate(cols):
        _add_card(ax, c["x"], box_y, c["w"], box_h, c["bg"], c["border"], linewidth=1.35, radius=0.016, zorder=2)
        ax.text(c["x"] + c["w"] / 2.0, box_y + box_h - 0.068, c["title"], ha="center", va="center", fontsize=10.1, fontweight="bold", color=c["title_c"], zorder=5)
        ax.plot([c["x"] + 0.012, c["x"] + c["w"] - 0.012], [box_y + box_h - 0.125, box_y + box_h - 0.125], color=c["border"], linewidth=0.7, alpha=0.45, zorder=3)
        ax.text(c["x"] + 0.014, box_y + box_h - 0.165, c["body"], ha="left", va="top", fontsize=8.7, color="#1E293B", linespacing=1.42, zorder=5)
        if idx < len(cols) - 1:
            _add_arrow(ax, c["x"] + c["w"] + 0.002, box_y + box_h / 2.0, cols[idx + 1]["x"] - 0.002, box_y + box_h / 2.0, color="#475569")

    # Feedback arrow from Verification/Synthesis back to Engine
    fb_x1 = cols[3]["x"] + cols[3]["w"] / 2.0
    fb_x0 = cols[2]["x"] + cols[2]["w"] / 2.0
    arr_fb = FancyArrowPatch(
        (fb_x1, box_y - 0.006),
        (fb_x0, box_y - 0.006),
        arrowstyle="-|>,head_length=5.5,head_width=3.5",
        connectionstyle="arc3,rad=-0.22",
        color="#047857",
        linewidth=1.55,
        linestyle="--",
        zorder=4,
    )
    ax.add_patch(arr_fb)
    ax.text(
        (fb_x0 + fb_x1) / 2.0,
        0.072,
        r"Verified kernel promotion: $32.54 \to 47.31$ tok/s ($+45.4\%,\; \mathrm{KL}=3.30\times 10^{-6}$)",
        ha="center",
        va="center",
        fontsize=9.3,
        color="#047857",
        fontweight="bold",
        zorder=5,
    )

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", bbox_inches="tight", pad_inches=0.04)
    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_png, format="png", dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate vector-path SVGs for README.md.")
    parser.add_argument("--out-dir", type=Path, default=Path("assets"))
    parser.add_argument("--preview-dir", type=Path, default=None, help="Optional directory to emit PNG previews.")
    args = parser.parse_args()

    configure_style()
    p1 = (args.preview_dir / "single_pass_kernel.png") if args.preview_dir else None
    p2 = (args.preview_dir / "architecture_overview.png") if args.preview_dir else None

    s1 = args.out_dir / "single_pass_kernel.svg"
    s2 = args.out_dir / "architecture_overview.svg"
    build_single_pass_kernel(s1, p1)
    build_architecture_overview(s2, p2)
    print(f"Generated SVG -> {s1}")
    print(f"Generated SVG -> {s2}")


if __name__ == "__main__":
    main()
