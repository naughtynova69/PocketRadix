#!/usr/bin/env python3
"""
Generate sleek dark-mode vector-path SVG HUDs for README.md.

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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


BG_OUTER = "#0D1117"
BG_HEADER = "#161B22"
BG_PANEL = "#0B1018"
BG_CARD = "#161B22"
BORDER_SUBTLE = "#30363D"
BORDER_INNER = "#21262D"
TEXT_PRIMARY = "#E6EDF3"
TEXT_SECONDARY = "#94A3B8"
CYAN = "#38BDF8"
EMERALD = "#10B981"
AMBER = "#F59E0B"
CORAL = "#F85149"
BLUE = "#2563EB"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "svg.fonttype": "path",
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "stix",
            "figure.facecolor": BG_OUTER,
            "axes.facecolor": BG_OUTER,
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
    linewidth: float = 1.2,
    radius: float = 0.018,
    alpha: float = 1.0,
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
        alpha=alpha,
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
    color: str = CYAN,
    linewidth: float = 1.6,
    rad: float = 0.0,
    linestyle: str = "-",
) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=5.5,head_width=3.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=4,
    )
    ax.add_patch(arr)


def build_divider(out_svg: Path) -> None:
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 10" width="920" height="10" role="img" aria-label="Section divider">
  <defs>
    <linearGradient id="divGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#0f172a" stop-opacity="0"/>
      <stop offset="18%" stop-color="#2563eb" stop-opacity="0.85"/>
      <stop offset="50%" stop-color="#38bdf8" stop-opacity="1"/>
      <stop offset="82%" stop-color="#10b981" stop-opacity="0.85"/>
      <stop offset="100%" stop-color="#0f172a" stop-opacity="0"/>
    </linearGradient>
  </defs>
  <rect x="0" y="4" width="920" height="2" rx="1" fill="url(#divGrad)"/>
</svg>
"""
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text(svg, encoding="utf-8")


def build_roofline_hud(out_svg: Path, preview_png: Path | None = None) -> None:
    fig = plt.figure(figsize=(11.5, 3.85), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    _add_card(ax, 0.010, 0.025, 0.980, 0.950, BG_OUTER, BORDER_SUBTLE, linewidth=1.35, radius=0.022, zorder=1)
    _add_card(ax, 0.010, 0.835, 0.980, 0.140, BG_HEADER, BORDER_SUBTLE, linewidth=1.1, radius=0.018, zorder=1)
    ax.plot([0.010, 0.990], [0.835, 0.835], color=BORDER_SUBTLE, linewidth=1.0, zorder=2)

    ax.add_patch(Circle((0.028, 0.905), 0.0055, facecolor=EMERALD, edgecolor="none", zorder=5))
    ax.text(
        0.042,
        0.905,
        r"Tesla T4 ($\mathrm{sm\_75}$) — Qwen2.5-Coder-7B W4A16 Decode & HBM Roofline",
        ha="left",
        va="center",
        fontsize=10.6,
        fontweight="bold",
        color=TEXT_PRIMARY,
        zorder=5,
    )
    ax.text(
        0.972,
        0.905,
        r"$4.514$ GiB $\mathrm{.q4steer}$  |  $\approx 5.12$ GB VRAM",
        ha="right",
        va="center",
        fontsize=9.2,
        color=CYAN,
        zorder=5,
    )

    # Left panel: horizontal throughput/bandwidth bars
    _add_card(ax, 0.022, 0.060, 0.630, 0.740, BG_PANEL, BORDER_INNER, linewidth=1.0, radius=0.016, zorder=2)
    ax.text(0.036, 0.748, "END-TO-END DECODE THROUGHPUT & EFFECTIVE HBM BANDWIDTH", ha="left", va="center", fontsize=8.8, fontweight="bold", color=TEXT_SECONDARY, zorder=5)

    bar_x0 = 0.228
    bar_max_w = 0.402  # maps 0..240 GB/s
    stream_x = bar_x0 + bar_max_w
    ax.plot([stream_x, stream_x], [0.155, 0.705], color=AMBER, linestyle="--", linewidth=1.3, alpha=0.85, zorder=4)
    ax.text(stream_x - 0.006, 0.692, "240 GB/s STREAM", ha="right", va="center", fontsize=8.0, fontweight="bold", color=AMBER, zorder=5)

    rows = [
        ("M3 Baseline", 122.4, "32.54 tok/s • 122.4 GB/s", "#475569", TEXT_PRIMARY, False),
        ("Hand-Tuned (2-row)", 161.3, "42.89 tok/s • 161.3 GB/s", BLUE, "#BFDBFE", False),
        ("LLM-Opt. (K=0)", 178.0, "47.31 tok/s • 178.0 GB/s (74.2%)", EMERALD, "#052E16", True),
        ("LLM-Opt. (K=3+Tel)", 176.5, "46.92 tok/s • 176.5 GB/s (+0.82%)", CYAN, "#082F49", True),
    ]
    ys = [0.585, 0.455, 0.320, 0.190]
    for (label, gbps, caption, bar_c, text_c, inside), y in zip(rows, ys):
        ax.text(0.036, y + 0.036, label, ha="left", va="center", fontsize=9.2, fontweight="bold" if inside else "normal", color=TEXT_PRIMARY if inside else "#CBD5E1", zorder=5)
        _add_card(ax, bar_x0, y, bar_max_w, 0.072, BG_CARD, BORDER_INNER, linewidth=0.8, radius=0.010, zorder=3)
        w = bar_max_w * (gbps / 240.0)
        _add_card(ax, bar_x0, y, w, 0.072, bar_c, "none", linewidth=0.0, radius=0.010, zorder=4)
        if inside:
            ax.text(bar_x0 + 0.010, y + 0.036, caption, ha="left", va="center", fontsize=8.2, fontweight="bold", color=text_c, zorder=5)
        else:
            ax.text(bar_x0 + w + 0.008, y + 0.036, caption, ha="left", va="center", fontsize=8.1, color=text_c, zorder=5)

    ax.text(
        0.036,
        0.105,
        r"Synthesized by $\mathrm{gemini\text{-}3\text{-}flash\text{-}preview}$  •  128-bit $\mathrm{uint4}$ loads  •  4 rows/warp  •  $1.45\times$ vs. M3 baseline",
        ha="left",
        va="center",
        fontsize=8.2,
        color="#64748B",
        zorder=5,
    )

    # Right panel: 4 Verification Gatekeeper cards
    _add_card(ax, 0.668, 0.060, 0.310, 0.740, BG_PANEL, BORDER_INNER, linewidth=1.0, radius=0.016, zorder=2)
    ax.text(0.684, 0.748, "4-STAGE VERIFICATION GATEKEEPER", ha="left", va="center", fontsize=8.8, fontweight="bold", color=TEXT_SECONDARY, zorder=5)

    cards = [
        ("100 / 100 Logit Parity", r"$0.0\%$ Top-1 greedy flip rate", EMERALD),
        (r"$3.30 \times 10^{-6}$ Mean KL", r"$\max |\Delta z| = 0.015625$ vs. PyTorch", CYAN),
        (r"$2.39\times$ Fusion Speedup", r"$10.651\,\mu\mathrm{s}$ vs. $25.417\,\mu\mathrm{s}$ unfused", BLUE),
        ("2 Drift Probes Blocked", r"$\mathrm{err}=0.0277$ & $811.094$ rejected", CORAL),
    ]
    c_ys = [0.585, 0.435, 0.285, 0.135]
    for (title, sub, accent), cy in zip(cards, c_ys):
        _add_card(ax, 0.682, cy, 0.282, 0.122, BG_CARD, accent, linewidth=0.95, radius=0.012, zorder=3)
        ax.add_patch(Circle((0.698, cy + 0.061), 0.0048, facecolor=accent, edgecolor="none", zorder=5))
        ax.text(0.712, cy + 0.082, title, ha="left", va="center", fontsize=9.4, fontweight="bold", color=TEXT_PRIMARY, zorder=5)
        ax.text(0.712, cy + 0.034, sub, ha="left", va="center", fontsize=8.2, color=TEXT_SECONDARY, zorder=5)

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", facecolor=BG_OUTER, bbox_inches="tight", pad_inches=0.03)
    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_png, format="png", dpi=220, facecolor=BG_OUTER, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def build_single_pass_kernel(out_svg: Path, preview_png: Path | None = None) -> None:
    fig = plt.figure(figsize=(11.5, 4.1), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    _add_card(ax, 0.010, 0.025, 0.980, 0.950, BG_OUTER, BORDER_SUBTLE, linewidth=1.35, radius=0.022, zorder=1)
    _add_card(ax, 0.010, 0.830, 0.980, 0.145, BG_HEADER, BORDER_SUBTLE, linewidth=1.1, radius=0.018, zorder=1)
    ax.plot([0.010, 0.990], [0.830, 0.830], color=BORDER_SUBTLE, linewidth=1.0, zorder=2)

    ax.add_patch(Circle((0.028, 0.902), 0.0055, facecolor=CYAN, edgecolor="none", zorder=5))
    ax.text(
        0.042,
        0.902,
        r"fused_subspace_steer_rmsnorm.cu — Single-Pass Rank-$k$ Steering + RMSNorm",
        ha="left",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
        zorder=5,
    )
    ax.text(
        0.972,
        0.902,
        r"$d = 3584,\;\; k \leq 4$  (FP16 / FP32 accum.)",
        ha="right",
        va="center",
        fontsize=9.1,
        color=EMERALD,
        zorder=5,
    )

    stages = [
        {
            "title": "1. Coalesced Load",
            "math": r"$h = x + \Delta x$",
            "desc": "1 HBM read into registers\n" + r"$U_\ell$ L2-resident (588–784 KB)",
            "border": BLUE,
            "title_c": "#60A5FA",
        },
        {
            "title": "2. Dual Warp Reduce",
            "math": r"$\|h\|_2^2$  &  $p_j = \langle h, u_{\ell,j}\rangle$",
            "desc": "Simultaneous FP32 shuffle\n180 B shared memory",
            "border": CYAN,
            "title_c": CYAN,
        },
        {
            "title": "3. Gate & Telemetry",
            "math": r"$c_j = \mathrm{gate}(p_j, \tau_{\ell,j}, \alpha_j)$",
            "desc": "Suppress / amplify gating\nOptional " + r"$p_j$" + " ring-buffer log",
            "border": AMBER,
            "title_c": "#FBBF24",
        },
        {
            "title": "4. Single-Pass Norm",
            "math": r"$\mathrm{RMSNorm}(h') \odot \gamma$",
            "desc": r"$h' = h + \sum_j c_j u_{\ell,j}$" + "\n1 HBM write (0 extra reads)",
            "border": EMERALD,
            "title_c": "#34D399",
        },
    ]

    x_starts = [0.028, 0.270, 0.512, 0.754]
    box_w = 0.216
    box_y = 0.375
    box_h = 0.395

    for idx, (x0, st) in enumerate(zip(x_starts, stages)):
        _add_card(ax, x0, box_y, box_w, box_h, BG_PANEL, st["border"], linewidth=1.35, radius=0.016, zorder=2)
        cx = x0 + box_w / 2.0
        ax.text(cx, box_y + 0.330, st["title"], ha="center", va="center", fontsize=10.1, fontweight="bold", color=st["title_c"], zorder=5)
        ax.text(cx, box_y + 0.214, st["math"], ha="center", va="center", fontsize=10.7, color=TEXT_PRIMARY, zorder=5)
        ax.text(cx, box_y + 0.086, st["desc"], ha="center", va="center", fontsize=8.3, color=TEXT_SECONDARY, linespacing=1.55, zorder=5)
        if idx < len(stages) - 1:
            _add_arrow(ax, x0 + box_w + 0.003, box_y + box_h / 2.0, x_starts[idx + 1] - 0.003, box_y + box_h / 2.0, color=CYAN)

    _add_card(ax, 0.028, 0.065, 0.942, 0.255, BG_CARD, BORDER_SUBTLE, linewidth=1.1, radius=0.016, zorder=2)
    ax.text(
        0.500,
        0.228,
        r"Exact Norm Identity:   $\|h'\|_2^2 = \|h\|_2^2 + \sum_{j=1}^{k}\left(2\,c_j\,p_j + c_j^2\right)$    where $U_\ell^\top U_\ell = I_k$",
        ha="center",
        va="center",
        fontsize=11.7,
        color=TEXT_PRIMARY,
        zorder=5,
    )
    ax.text(
        0.500,
        0.116,
        r"Tesla T4 ($\mathrm{sm\_75}$): $10.651\,\mu\mathrm{s}$/layer vs. $25.417\,\mu\mathrm{s}$/layer unfused ($2.39\times$ speedup)   |   $K=3$ E2E overhead: $+0.82\%$ ($46.92$ vs. $47.31$ tok/s)",
        ha="center",
        va="center",
        fontsize=9.0,
        color=CYAN,
        zorder=5,
    )

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", facecolor=BG_OUTER, bbox_inches="tight", pad_inches=0.03)
    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_png, format="png", dpi=220, facecolor=BG_OUTER, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def build_architecture_overview(out_svg: Path, preview_png: Path | None = None) -> None:
    fig = plt.figure(figsize=(11.5, 3.7), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    _add_card(ax, 0.010, 0.025, 0.980, 0.950, BG_OUTER, BORDER_SUBTLE, linewidth=1.35, radius=0.022, zorder=1)
    _add_card(ax, 0.010, 0.820, 0.980, 0.155, BG_HEADER, BORDER_SUBTLE, linewidth=1.1, radius=0.018, zorder=1)
    ax.plot([0.010, 0.990], [0.820, 0.820], color=BORDER_SUBTLE, linewidth=1.0, zorder=2)

    ax.add_patch(Circle((0.028, 0.897), 0.0055, facecolor=EMERALD, edgecolor="none", zorder=5))
    ax.text(
        0.042,
        0.897,
        "Q4Steer Architecture — Offline Subspace Prep to Zero-Dependency CUDA Runtime",
        ha="left",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
        zorder=5,
    )
    ax.text(
        0.972,
        0.897,
        r"Qwen2.5-Coder-7B  ($L=28,\; d=3584$, GQA 7:1)",
        ha="right",
        va="center",
        fontsize=9.1,
        color=CYAN,
        zorder=5,
    )

    cols = [
        {
            "x": 0.028,
            "w": 0.212,
            "border": "#64748B",
            "title_c": "#CBD5E1",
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
            "x": 0.266,
            "w": 0.197,
            "border": BLUE,
            "title_c": "#60A5FA",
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
            "border": EMERALD,
            "title_c": "#34D399",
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
            "w": 0.209,
            "border": AMBER,
            "title_c": "#FBBF24",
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
    box_h = 0.530
    for idx, c in enumerate(cols):
        _add_card(ax, c["x"], box_y, c["w"], box_h, BG_PANEL, c["border"], linewidth=1.35, radius=0.016, zorder=2)
        ax.text(c["x"] + c["w"] / 2.0, box_y + box_h - 0.068, c["title"], ha="center", va="center", fontsize=10.0, fontweight="bold", color=c["title_c"], zorder=5)
        ax.plot([c["x"] + 0.012, c["x"] + c["w"] - 0.012], [box_y + box_h - 0.125, box_y + box_h - 0.125], color=c["border"], linewidth=0.7, alpha=0.5, zorder=3)
        ax.text(c["x"] + 0.014, box_y + box_h - 0.165, c["body"], ha="left", va="top", fontsize=8.5, color=TEXT_PRIMARY, linespacing=1.42, zorder=5)
        if idx < len(cols) - 1:
            _add_arrow(ax, c["x"] + c["w"] + 0.002, box_y + box_h / 2.0, cols[idx + 1]["x"] - 0.002, box_y + box_h / 2.0, color=CYAN)

    fb_x1 = cols[3]["x"] + cols[3]["w"] / 2.0
    fb_x0 = cols[2]["x"] + cols[2]["w"] / 2.0
    _add_arrow(ax, fb_x1, box_y - 0.006, fb_x0, box_y - 0.006, color=EMERALD, linewidth=1.55, rad=-0.22, linestyle="--")
    ax.text(
        (fb_x0 + fb_x1) / 2.0,
        0.072,
        r"Verified kernel promotion: $32.54 \to 47.31$ tok/s ($+45.4\%,\; \mathrm{KL}=3.30\times 10^{-6}$)",
        ha="center",
        va="center",
        fontsize=9.1,
        color="#34D399",
        fontweight="bold",
        zorder=5,
    )

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", facecolor=BG_OUTER, bbox_inches="tight", pad_inches=0.03)
    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_png, format="png", dpi=220, facecolor=BG_OUTER, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dark-mode vector-path SVGs for README.md.")
    parser.add_argument("--out-dir", type=Path, default=Path("assets"))
    parser.add_argument("--preview-dir", type=Path, default=None, help="Optional directory to emit PNG previews.")
    args = parser.parse_args()

    configure_style()
    build_divider(args.out_dir / "divider.svg")
    build_roofline_hud(
        args.out_dir / "roofline_hud.svg",
        (args.preview_dir / "roofline_hud.png") if args.preview_dir else None,
    )
    build_single_pass_kernel(
        args.out_dir / "single_pass_kernel.svg",
        (args.preview_dir / "single_pass_kernel.png") if args.preview_dir else None,
    )
    build_architecture_overview(
        args.out_dir / "architecture_overview.svg",
        (args.preview_dir / "architecture_overview.png") if args.preview_dir else None,
    )
    print(f"Generated 4 dark-mode vector-path SVGs in {args.out_dir}")


if __name__ == "__main__":
    main()
