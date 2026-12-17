"""Generate Figure 5: Hardware efficiency paradox (GFLOPs vs. NVIDIA L4 Latency)
and perceptual-quality vs. latency tradeoff across v3 and v4.

Reads efficiency.csv and table_main.csv directly from colab-results/ (v3 & v4).
Uses aligned panels (no dual y-axes) with zero-baseline bars and redundant cues.
Exports both vector SVG and 300-DPI PNG to presentation/paper-report/figures/.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common_style import COLORS, V3_LATEST, V4_LATEST, V4_RESULTS, apply_pub_style, save_svg_and_png


def parse_mean(val: str) -> float:
    return float(str(val).split("±")[0].strip())


def build_figure() -> plt.Figure:
    apply_pub_style()

    eff_v3 = pd.read_csv(V3_LATEST / "efficiency.csv")
    eff_v4 = pd.read_csv(V4_LATEST / "efficiency.csv")
    tm_v3 = pd.read_csv(V3_LATEST / "table_main.csv").set_index("method")
    tm_v4 = pd.read_csv(V4_RESULTS / "table_main.csv").set_index("method")

    # Canonical order across all 3 panels
    model_specs = [
        ("DarkIR-Edge (C=24)", "DarkIR-Edge (ours)", "DarkIR-Edge\n(1.924M)", COLORS["blue"], "o", ""),
        ("DarkIR-Edge no-FFT (C=24)", "DarkIR-Edge (no FFT)", "no-FFT\n(1.495M)", COLORS["green"], "^", "///"),
        ("Standard U-Net (base=32)", "Standard U-Net", "Std. U-Net\n(1.928M)", COLORS["vermillion"], "s", "..."),
    ]

    e3 = eff_v3.set_index("Model")
    e4 = eff_v4.set_index("Model")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1,
        3,
        figsize=(10.5, 3.45),
        gridspec_kw={"width_ratios": [0.95, 1.15, 1.15]},
        layout="constrained",
    )

    x = np.arange(len(model_specs))

    # =========================================================================
    # PANEL (a): Theoretical Spatial GFLOPs @ 256x256 (zero baseline)
    # =========================================================================
    gflops = [float(e4.loc[m[0], "GFLOPs @ 256x256 (Spatial)"]) for m in model_specs]
    for i, (_, _, lbl, col, _, hatch) in enumerate(model_specs):
        ax1.bar(
            x[i],
            gflops[i],
            width=0.56,
            color=col,
            edgecolor="#222222",
            linewidth=0.9,
            hatch=hatch,
            alpha=0.88,
            zorder=3,
        )
        suffix = "*" if i == 0 else ""
        ax1.text(
            x[i],
            gflops[i] + 0.5,
            f"{gflops[i]:.2f}{suffix}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=COLORS["black"],
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[2] for m in model_specs], fontsize=7.4)
    ax1.set_ylim(0, 22.5)
    ax1.set_ylabel("Spatial GFLOPs @ 256×256")
    ax1.set_title("(a) Theoretical Compute (GFLOPs)", pad=6)
    ax1.grid(axis="x", visible=False)
    ax1.text(
        0.03,
        0.95,
        "*FlopCounterMode excludes\n rfft2 / irfft2 ops",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        fontsize=6.4,
        color=COLORS["gray"],
        bbox={"boxstyle": "round,pad=0.22", "fc": "#F9FAFB", "ec": "#D5DAE0", "lw": 0.7},
    )

    # =========================================================================
    # PANEL (b): Actual GPU Latency on NVIDIA L4 @ 600x400 (FP32 & FP16)
    # =========================================================================
    lat_fp32 = [float(e4.loc[m[0], "Latency FP32 @600x400 (ms)"]) for m in model_specs]
    lat_fp16 = [float(e4.loc[m[0], "Latency FP16 @600x400 (ms)"]) for m in model_specs]
    bw = 0.34

    for i, (_, _, _, col, _, _) in enumerate(model_specs):
        ax2.bar(
            x[i] - bw / 2,
            lat_fp32[i],
            width=bw,
            color=col,
            edgecolor="#222222",
            linewidth=0.9,
            alpha=0.92,
            label="FP32" if i == 0 else None,
            zorder=3,
        )
        ax2.bar(
            x[i] + bw / 2,
            lat_fp16[i],
            width=bw,
            color="#FFFFFF",
            edgecolor=col,
            linewidth=1.2,
            hatch="///",
            label="FP16 (AMP)" if i == 0 else None,
            zorder=3,
        )
        ax2.text(
            x[i] - bw / 2,
            lat_fp32[i] + 0.65,
            f"{lat_fp32[i]:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
            color=COLORS["black"],
        )
        ax2.text(
            x[i] + bw / 2,
            lat_fp16[i] + 0.65,
            f"{lat_fp16[i]:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color=col,
        )

    # Highlight 2.41x speedup paradox
    speedup = lat_fp32[0] / lat_fp32[2]
    ax2.annotate(
        f"{speedup:.2f}× faster FP32\n(despite 2.1× GFLOPs)",
        xy=(2 - bw / 2, lat_fp32[2] + 3.2),
        xytext=(1.35, 34.0),
        ha="center",
        va="center",
        fontsize=6.6,
        fontweight="bold",
        color=COLORS["vermillion"],
        bbox={"boxstyle": "round,pad=0.24", "fc": COLORS["fill_vermillion"], "ec": COLORS["vermillion"], "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": COLORS["vermillion"], "lw": 1.0},
        zorder=6,
    )

    from matplotlib.patches import Patch
    handles_b = [
        Patch(facecolor=COLORS["gray"], edgecolor="#222222", label="FP32 Latency (solid)"),
        Patch(facecolor="#FFFFFF", edgecolor=COLORS["gray"], hatch="///", label="FP16 Latency (hatched)"),
    ]
    ax2.legend(handles=handles_b, loc="upper right", fontsize=6.4, borderpad=0.32)
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[2] for m in model_specs], fontsize=7.4)
    ax2.set_ylim(0, 41.5)
    ax2.set_ylabel("Inference Latency @ 600×400 (ms) ↓")
    ax2.set_title("(b) Real NVIDIA L4 Latency (v4)", pad=6)
    ax2.grid(axis="x", visible=False)

    # =========================================================================
    # PANEL (c): Perceptual Quality (Pooled LPIPS ↓) vs. FP32 Latency (v3 & v4)
    # =========================================================================
    for eff_key, tm_key, _, col, mk, _ in model_specs:
        l3 = float(e3.loc[eff_key, "Latency FP32 @600x400 (ms)"])
        l4 = float(e4.loc[eff_key, "Latency FP32 @600x400 (ms)"])
        lp3 = parse_mean(tm_v3.loc[tm_key, "lpips|pooled"])
        lp4 = parse_mean(tm_v4.loc[tm_key, "lpips|pooled"])
        p3 = parse_mean(tm_v3.loc[tm_key, "psnr|pooled"])
        p4 = parse_mean(tm_v4.loc[tm_key, "psnr|pooled"])

        # Connect v3 -> v4 shift
        ax3.annotate(
            "",
            xy=(l4, lp4),
            xytext=(l3, lp3),
            arrowprops={"arrowstyle": "-|>,head_length=0.45,head_width=0.25", "color": col, "lw": 1.3},
            zorder=3,
        )
        ax3.scatter(
            l3, lp3, marker=mk, s=46, facecolors="#FFFFFF", edgecolors=col, linewidths=1.4, zorder=4
        )
        ax3.scatter(
            l4, lp4, marker=mk, s=50, facecolors=col, edgecolors="#FFFFFF", linewidths=0.6, zorder=5
        )

        # Clean non-overlapping labels showing Pooled PSNR
        if "U-Net" in tm_key:
            ax3.text(l3 + 1.0, lp3 + 0.004, f"U-Net\nv3: {p3:.2f} dB\nv4: {p4:.2f} dB", fontsize=6.4, color=col, fontweight="bold", va="bottom")
        elif "no FFT" in tm_key:
            ax3.text(l4 - 1.0, lp4 - 0.011, f"no-FFT\nv4: {p4:.2f} dB", fontsize=6.4, color=col, fontweight="bold", ha="right", va="top")
            ax3.text(l3 - 1.0, lp3 + 0.002, f"v3: {p3:.2f} dB", fontsize=6.2, color=col, ha="right", va="bottom")
        else:
            ax3.text(l4 + 0.1, lp4 - 0.010, f"DarkIR-Edge\nv4: {p4:.2f} dB", fontsize=6.4, color=col, fontweight="bold", ha="center", va="top")
            ax3.text(l3 + 0.0, lp3 + 0.008, f"v3: {p3:.2f} dB", fontsize=6.2, color=col, ha="center", va="bottom")

    # Mark lower-left as better (faster & lower LPIPS)
    ax3.annotate(
        "Better\n(faster, lower LPIPS)",
        xy=(11.2, 0.264),
        xytext=(19.2, 0.264),
        fontsize=6.5,
        color=COLORS["gray"],
        va="center",
        ha="left",
        arrowprops={"arrowstyle": "->", "color": COLORS["gray"], "lw": 0.9},
    )

    from matplotlib.lines import Line2D
    handles_c = [
        Line2D([0], [0], color=COLORS["gray"], marker="o", mfc="#FFFFFF", mec=COLORS["gray"], ls="none", ms=5, label="Hollow = v3 (kept)"),
        Line2D([0], [0], color=COLORS["gray"], marker="o", mfc=COLORS["gray"], ls="none", ms=5, label="Filled = v4"),
    ]
    ax3.legend(handles=handles_c, loc="upper left", fontsize=6.4, borderpad=0.32)
    ax3.set_xlim(9.5, 37.8)
    ax3.set_ylim(0.255, 0.372)
    ax3.set_xlabel("FP32 Inference Latency @ 600×400 (ms) ↓")
    ax3.set_ylabel("Pooled LPIPS (AlexNet) ↓")
    ax3.set_title("(c) Quality–Latency Frontier (v3 → v4)", pad=6)

    return fig


if __name__ == "__main__":
    figure = build_figure()
    save_svg_and_png(figure, "fig5_efficiency_tradeoff", dpi=300)
