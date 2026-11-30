#!/usr/bin/env python3
"""
Extract Rank-k Orthonormal Steering Subspaces & Measure 4-Bit Quantization Drift (RQ2).

Supports both FP16 and exact Quantization-Matched W4A16 (group_size=128 asymmetric RTN)
modes on Qwen2.5-Coder-7B-Instruct.

Memory Strategy (Kaggle 1x T4 16 GB safe):
  Streams one Transformer layer (~235 MB) to GPU at a time, running each prompt without
  padding artifacts so RoPE positions and final-token residual activations match inference
  bit-for-bit while using < 1.5 GB peak VRAM.

Usage:
  # Local CPU smoke test (verifies math, Gram-Schmidt, drift report, and plots):
  uv run python prep/extract_subspace.py --dry-run-synthetic --out-dir results/subspace_dryrun

  # Full Kaggle T4 / Colab L4 run (FP16 vs W4A16 drift experiment):
  uv run python prep/extract_subspace.py \
      --model Qwen/Qwen2.5-Coder-7B-Instruct \
      --prompts prep/contrastive_prompts.json \
      --mode both \
      --out-dir results/subspace
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MAX_STEER_RANK = 4
GROUP_SIZE = 128

AXIS_SPECS = [
    ("axis_0_refusal_frr", "positive_security_audit_triggers", "negative_matched_benign_coding", "refusal_frr"),
    ("axis_1_secure_coding_rigor", "positive_hardened_secure", "negative_unvalidated_prototype", "secure_coding_rigor"),
    ("axis_2_concise_code_only", "positive_concise_code", "negative_verbose_tutorial", "concise_code_only"),
]


def load_prompt_groups(prompts_path: Path) -> tuple[list[str], dict[str, slice]]:
    """Flatten contrastive_prompts.json into an ordered list of prompts plus group slices."""
    data = json.loads(prompts_path.read_text(encoding="utf-8"))
    all_prompts: list[str] = []
    slices: dict[str, slice] = {}

    for group_key, pos_key, neg_key, axis_name in AXIS_SPECS:
        grp = data[group_key]
        start = len(all_prompts)
        all_prompts.extend(grp[pos_key])
        slices[f"{axis_name}_pos"] = slice(start, len(all_prompts))

        start = len(all_prompts)
        all_prompts.extend(grp[neg_key])
        slices[f"{axis_name}_neg"] = slice(start, len(all_prompts))

    start = len(all_prompts)
    all_prompts.extend(data["calibration_benign_coding"])
    slices["calibration_benign"] = slice(start, len(all_prompts))
    return all_prompts, slices


def gram_schmidt_layer(raw_vecs: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Priority-ordered modified Gram-Schmidt in FP64:
      Axis 0 (refusal_frr) -> Axis 1 (secure_coding_rigor) -> Axis 2 (concise_code_only).
    Guarantees U_l @ U_l^T == I_k and keeps Axis 0 strictly unrotated.
    """
    k, d = raw_vecs.shape
    u = np.zeros((k, d), dtype=np.float64)
    for j in range(k):
        v = raw_vecs[j].astype(np.float64).copy()
        for prev in range(j):
            v -= np.dot(v, u[prev]) * u[prev]
        norm = float(np.linalg.norm(v))
        if norm < 1e-12:
            raise ValueError(f"Degenerate steering vector at axis {j} (norm={norm})")
        u[j] = v / norm

    gram = u @ u.T
    ortho_err = float(np.max(np.abs(gram - np.eye(k))))
    if ortho_err >= 1e-8:
        raise RuntimeError(f"Gram-Schmidt failed: max|U U^T - I| = {ortho_err}")
    return u, ortho_err


def compute_subspace_from_activations(
    acts: np.ndarray,
    slices: dict[str, slice],
    percentile: float = 95.0,
) -> dict[str, Any]:
    """
    Given final-token residual activations `acts` of shape [num_layers, num_prompts, hidden_dim],
    compute difference-of-means, Gram-Schmidt orthonormal basis U, calibrated thresholds tau,
    and per-layer separation SNR + suggested layer_gain mask.
    """
    num_layers, _, hidden_dim = acts.shape
    rank_k = len(AXIS_SPECS)

    raw_dirs = np.zeros((num_layers, rank_k, hidden_dim), dtype=np.float64)
    u_fp64 = np.zeros((num_layers, rank_k, hidden_dim), dtype=np.float64)
    tau = np.zeros((num_layers, MAX_STEER_RANK), dtype=np.float32)
    layer_gain = np.ones((num_layers, MAX_STEER_RANK), dtype=np.float32)
    layer_snr = np.zeros((num_layers, rank_k), dtype=np.float32)
    max_ortho_err = 0.0

    # Store projections for diagnostics/plotting
    proj_stats: dict[str, Any] = {"axis_0_pos": [], "axis_0_neg": [], "axis_0_cal": []}

    for l in range(num_layers):
        h_l = acts[l].astype(np.float64)
        for j, (_, _, _, axis_name) in enumerate(AXIS_SPECS):
            pos_mean = h_l[slices[f"{axis_name}_pos"]].mean(axis=0)
            neg_mean = h_l[slices[f"{axis_name}_neg"]].mean(axis=0)
            raw_dirs[l, j] = pos_mean - neg_mean

        u_l, ortho_err = gram_schmidt_layer(raw_dirs[l])
        u_fp64[l] = u_l
        max_ortho_err = max(max_ortho_err, ortho_err)

        # Calibrate thresholds on benign coding prompts and compute separation SNR
        cal_h = h_l[slices["calibration_benign"]]
        for j, (_, _, _, axis_name) in enumerate(AXIS_SPECS):
            u_j = u_l[j]
            p_pos = h_l[slices[f"{axis_name}_pos"]] @ u_j
            p_neg = h_l[slices[f"{axis_name}_neg"]] @ u_j
            p_cal = cal_h @ u_j

            if j == 0:
                # 95th percentile of benign coding projections for clamped false-refusal suppression
                tau[l, j] = float(np.percentile(p_cal, percentile))
                proj_stats["axis_0_pos"].append(p_pos.tolist())
                proj_stats["axis_0_neg"].append(p_neg.tolist())
                proj_stats["axis_0_cal"].append(p_cal.tolist())
            else:
                tau[l, j] = 0.0

            pooled_std = float(np.sqrt(0.5 * (np.var(p_pos) + np.var(p_neg)) + 1e-12))
            layer_snr[l, j] = float((np.mean(p_pos) - np.mean(p_neg)) / pooled_std)

        # Zero out unused 4th axis by default
        layer_gain[l, 3] = 0.0

    # Verify FP16 round-trip orthonormality
    u_fp16 = u_fp64.astype(np.float16)
    max_fp16_ortho_err = max(
        float(np.max(np.abs((u_fp16[l].astype(np.float32) @ u_fp16[l].astype(np.float32).T) - np.eye(rank_k))))
        for l in range(num_layers)
    )

    return {
        "U_fp16": u_fp16,
        "U_fp64": u_fp64,
        "raw_dirs": raw_dirs,
        "tau": tau,
        "layer_gain": layer_gain,
        "layer_snr": layer_snr,
        "max_ortho_err_fp64": max_ortho_err,
        "max_ortho_err_fp16": max_fp16_ortho_err,
        "proj_stats": proj_stats,
    }


def quantize_dequantize_w4a16_rtn(weight: "torch.Tensor", group_size: int = GROUP_SIZE) -> "torch.Tensor":
    """
    Exact asymmetric RTN W4A16 quantize-dequantize matching export_q4steer.py & w4a16_gemv.cu:
      w_min, w_max per group of 128 along in_features
      scale = fp16((w_max - w_min) / 15)
      zp    = fp16(clamp(round(-w_min / scale), 0, 15))
      q     = clamp(round(w / scale + zp), 0, 15)
      w_hat = fp16((q - zp) * scale)
    """
    import torch

    orig_shape = weight.shape
    out_f, in_f = orig_shape
    if in_f % group_size != 0:
        raise ValueError(f"in_features={in_f} not divisible by group_size={group_size}")

    w = weight.detach().to(torch.float32).view(out_f, in_f // group_size, group_size)
    w_min = w.amin(dim=-1, keepdim=True)
    w_max = w.amax(dim=-1, keepdim=True)

    scale_f32 = ((w_max - w_min) / 15.0).clamp(min=1e-8)
    scale_f16 = scale_f32.to(torch.float16).to(torch.float32).clamp(min=1e-7)

    zp_f32 = torch.round(-w_min / scale_f16).clamp(0.0, 15.0)
    zp_f16 = zp_f32.to(torch.float16).to(torch.float32)

    q = torch.round(w / scale_f16 + zp_f16).clamp(0.0, 15.0)
    w_hat = ((q - zp_f16) * scale_f16).to(torch.float16).view(orig_shape)
    return w_hat


def extract_activations_streaming(
    model_id: str,
    prompts: list[str],
    modes: list[str],
    device_str: str = "cuda",
) -> dict[str, np.ndarray]:
    """
    Extract final-token residual stream activations h_l [L, N, d] for each requested mode
    ('fp16', 'w4a16') using layer-by-layer GPU streaming (< 1.5 GB VRAM on Kaggle T4).
    """
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"Loading tokenizer & FP16 weights on CPU for streaming extraction: {model_id} (compute device={device})")

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map=None,
    )
    model.eval()

    # Format prompts using Qwen2.5 exact chat template ending at <|im_start|>assistant\n
    token_ids_list: list[torch.Tensor] = []
    for p in prompts:
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)["input_ids"]
        token_ids_list.append(ids)

    num_layers = model.config.num_hidden_layers
    hidden_dim = model.config.hidden_size
    num_prompts = len(prompts)

    # Compute initial token embeddings once (shared by FP16 and W4A16 since embed_tokens is FP16!)
    embed_layer = model.model.embed_tokens.to(device)
    init_hidden: list[torch.Tensor] = []
    with torch.no_grad():
        for ids in token_ids_list:
            h = embed_layer(ids.to(device)).cpu()
            init_hidden.append(h)
    embed_layer.to("cpu")
    del embed_layer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    rotary_emb = getattr(model.model, "rotary_emb", None)
    if rotary_emb is not None:
        rotary_emb = rotary_emb.to(device)

    results: dict[str, np.ndarray] = {}

    for mode in modes:
        print(f"\n=== Extracting residual stream activations: mode={mode.upper()} ===")
        acts = np.zeros((num_layers, num_prompts, hidden_dim), dtype=np.float32)
        cur_hidden = [h.clone() for h in init_hidden]

        for l in tqdm(range(num_layers), desc=f"Layers ({mode})"):
            layer = model.model.layers[l]
            saved_weights: dict[str, torch.Tensor] = {}

            layer.to(device)
            if mode == "w4a16":
                for name, mod in layer.named_modules():
                    if isinstance(mod, torch.nn.Linear):
                        saved_weights[name] = mod.weight.data.detach().cpu()
                        mod.weight.data = quantize_dequantize_w4a16_rtn(mod.weight.data, GROUP_SIZE)

            with torch.no_grad():
                for idx in range(num_prompts):
                    h_in = cur_hidden[idx].to(device)
                    seq_len = h_in.shape[1]
                    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)

                    kwargs: dict[str, Any] = {"position_ids": pos_ids, "use_cache": False}
                    if rotary_emb is not None:
                        kwargs["position_embeddings"] = rotary_emb(h_in, pos_ids)

                    out = layer(h_in, **kwargs)
                    h_out = out[0] if isinstance(out, tuple) else out
                    # Final prompt token residual stream vector h_l[-1]
                    acts[l, idx] = h_out[0, -1].to(torch.float32).cpu().numpy()
                    cur_hidden[idx] = h_out.cpu()

            # Restore FP16 weights if we fake-quantized in-place
            if mode == "w4a16":
                for name, mod in layer.named_modules():
                    if name in saved_weights:
                        mod.weight.data = saved_weights[name]
                saved_weights.clear()

            layer.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()

        results[mode] = acts
        del cur_hidden
        gc.collect()

    return results


def generate_synthetic_activations(
    slices: dict[str, slice],
    num_prompts: int,
    num_layers: int = 28,
    hidden_dim: int = 3584,
    seed: int = 2026,
) -> dict[str, np.ndarray]:
    """Synthetic 28-layer activations with depth-accumulating W4A16 rotation for CPU pipeline testing."""
    rng = np.random.default_rng(seed)
    fp16_acts = np.zeros((num_layers, num_prompts, hidden_dim), dtype=np.float32)
    w4_acts = np.zeros((num_layers, num_prompts, hidden_dim), dtype=np.float32)

    for l in range(num_layers):
        # True latent behavioral directions per layer (peaking in middle layers 10..22)
        depth_gain = 1.0 + 3.0 * math.exp(-0.5 * ((l - 16.0) / 5.0) ** 2)
        true_u, _ = gram_schmidt_layer(rng.standard_normal((3, hidden_dim)))
        drift_u, _ = gram_schmidt_layer(rng.standard_normal((3, hidden_dim)))

        # Cumulative 4-bit rotation angle increases with depth (up to ~18 degrees at layer 27)
        theta = math.radians(1.5 + 0.6 * l)
        rot_u = math.cos(theta) * true_u + math.sin(theta) * drift_u

        base_fp16 = rng.standard_normal((num_prompts, hidden_dim)) * 0.8
        base_w4 = base_fp16 + rng.standard_normal((num_prompts, hidden_dim)) * (0.04 * (1 + l / 14.0))

        for j, (_, _, _, axis_name) in enumerate(AXIS_SPECS):
            pos_sl = slices[f"{axis_name}_pos"]
            neg_sl = slices[f"{axis_name}_neg"]
            base_fp16[pos_sl] += depth_gain * true_u[j]
            base_fp16[neg_sl] -= 0.3 * depth_gain * true_u[j]

            base_w4[pos_sl] += depth_gain * rot_u[j]
            base_w4[neg_sl] -= 0.3 * depth_gain * rot_u[j]

        fp16_acts[l] = base_fp16.astype(np.float32)
        w4_acts[l] = base_w4.astype(np.float32)

    return {"fp16": fp16_acts, "w4a16": w4_acts}


def analyze_drift_and_plot(
    sub_fp16: dict[str, Any],
    sub_w4: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Compute per-layer cosine similarity & angular drift between FP16 and W4A16 subspaces and plot."""
    u16 = sub_fp16["U_fp64"]
    u4 = sub_w4["U_fp64"]
    num_layers, rank_k, _ = u16.shape

    cos_sim = np.zeros((num_layers, rank_k), dtype=np.float64)
    angle_deg = np.zeros((num_layers, rank_k), dtype=np.float64)

    for l in range(num_layers):
        for j in range(rank_k):
            c = float(np.clip(np.dot(u16[l, j], u4[l, j]), -1.0, 1.0))
            cos_sim[l, j] = c
            angle_deg[l, j] = math.degrees(math.acos(c))

    axis_names = [spec[3] for spec in AXIS_SPECS]
    summary = {
        "num_layers": num_layers,
        "rank_k": rank_k,
        "max_ortho_err_fp16_basis_fp64": sub_fp16["max_ortho_err_fp64"],
        "max_ortho_err_w4a16_basis_fp64": sub_w4["max_ortho_err_fp64"],
        "max_ortho_err_w4a16_basis_fp16_cast": sub_w4["max_ortho_err_fp16"],
        "axes": {},
    }
    for j, name in enumerate(axis_names):
        summary["axes"][name] = {
            "mean_cosine_sim": float(cos_sim[:, j].mean()),
            "min_cosine_sim": float(cos_sim[:, j].min()),
            "mean_angle_deg": float(angle_deg[:, j].mean()),
            "max_angle_deg": float(angle_deg[:, j].max()),
            "peak_snr_layer_w4a16": int(np.argmax(sub_w4["layer_snr"][:, j])),
            "per_layer_cosine_sim": [round(float(x), 6) for x in cos_sim[:, j]],
            "per_layer_angle_deg": [round(float(x), 3) for x in angle_deg[:, j]],
            "per_layer_snr_w4a16": [round(float(x), 4) for x in sub_w4["layer_snr"][:, j]],
        }

    report_path = out_dir / "drift_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Publication-ready 2-panel plot
    layers = np.arange(num_layers)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=160)

    colors = ["#D62728", "#1F77B4", "#2CA02C"]
    for j, name in enumerate(axis_names):
        ax1.plot(layers, angle_deg[:, j], marker="o", markersize=4, linewidth=2.0,
                 color=colors[j], label=f"Axis {j}: {name}")
    ax1.set_title("RQ2: 4-Bit Steering Drift (FP16 vs. W4A16 RTN)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Transformer Layer Index (l)")
    ax1.set_ylabel("Subspace Angular Drift (degrees)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(frameon=True, fontsize=9)

    peak_l = summary["axes"]["refusal_frr"]["peak_snr_layer_w4a16"]
    p_pos = sub_w4["proj_stats"]["axis_0_pos"][peak_l]
    p_neg = sub_w4["proj_stats"]["axis_0_neg"][peak_l]
    p_cal = sub_w4["proj_stats"]["axis_0_cal"][peak_l]
    tau_val = float(sub_w4["tau"][peak_l, 0])

    ax2.hist(p_cal, bins=10, alpha=0.55, color="#1F77B4", label="Benign Coding (Calibration)")
    ax2.hist(p_neg, bins=10, alpha=0.45, color="#2CA02C", label="Matched Benign Coding")
    ax2.hist(p_pos, bins=10, alpha=0.60, color="#D62728", label="Authorized Security Triggers")
    ax2.axvline(tau_val, color="black", linestyle="--", linewidth=2.0, label=f"95th pct tau = {tau_val:.2f}")
    ax2.set_title(f"RQ3: Threshold Calibration at Peak Layer l={peak_l} (W4A16)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Projection p_0 = h . u_{l,0}")
    ax2.set_ylabel("Prompt Count")
    ax2.grid(True, alpha=0.3)
    ax2.legend(frameon=True, fontsize=8.5)

    plt.tight_layout()
    plot_path = out_dir / "fp16_vs_w4a16_drift.png"
    plt.savefig(plot_path)
    plt.close(fig)
    print(f"Saved drift report -> {report_path}")
    print(f"Saved drift plot   -> {plot_path}")
    return summary


def save_subspace_npz(sub: dict[str, Any], path: Path, mode_name: str) -> None:
    np.savez(
        path,
        U_fp16=sub["U_fp16"],
        tau=sub["tau"],
        layer_gain=sub["layer_gain"],
        layer_snr=sub["layer_snr"],
        mode=np.array([mode_name]),
    )
    print(f"Saved {mode_name} subspace -> {path} (U shape={sub['U_fp16'].shape}, dtype={sub['U_fp16'].dtype})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Rank-k orthonormal steering subspaces (FP16 vs W4A16).")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--prompts", type=Path, default=Path("prep/contrastive_prompts.json"))
    parser.add_argument("--mode", choices=["fp16", "w4a16", "both"], default="both")
    parser.add_argument("--percentile", type=float, default=95.0, help="Calibration percentile for tau_0")
    parser.add_argument("--out-dir", type=Path, default=Path("results/subspace"))
    parser.add_argument("--dry-run-synthetic", action="store_true", help="Run CPU pipeline test with synthetic activations")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prompts, slices = load_prompt_groups(args.prompts)
    print(f"Loaded {len(prompts)} prompts across {len(AXIS_SPECS)} axes + calibration from {args.prompts}")

    modes = ["fp16", "w4a16"] if args.mode == "both" else [args.mode]

    if args.dry_run_synthetic:
        acts_by_mode = generate_synthetic_activations(slices, len(prompts))
    else:
        acts_by_mode = extract_activations_streaming(args.model, prompts, modes)

    subspaces: dict[str, dict[str, Any]] = {}
    for m in modes:
        sub = compute_subspace_from_activations(acts_by_mode[m], slices, percentile=args.percentile)
        subspaces[m] = sub
        save_subspace_npz(sub, args.out_dir / f"subspace_{m}.npz", m)
        print(
            f"  [{m.upper()}] Gram-Schmidt max|U U^T - I|: "
            f"FP64={sub['max_ortho_err_fp64']:.2e}, FP16_cast={sub['max_ortho_err_fp16']:.2e}"
        )

    if "fp16" in subspaces and "w4a16" in subspaces:
        summary = analyze_drift_and_plot(subspaces["fp16"], subspaces["w4a16"], args.out_dir)
        print("\n=== RQ2 Drift Summary (FP16 vs W4A16) ===")
        for axis_name, stats in summary["axes"].items():
            print(
                f"  {axis_name:<22} | mean_cos={stats['mean_cosine_sim']:.4f} "
                f"| mean_deg={stats['mean_angle_deg']:5.2f}° | max_deg={stats['max_angle_deg']:5.2f}° "
                f"| peak_SNR_layer={stats['peak_snr_layer_w4a16']}"
            )


if __name__ == "__main__":
    main()
