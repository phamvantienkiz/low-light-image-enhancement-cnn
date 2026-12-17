"""Generate Figure 2: Two-stage multi-domain experimental protocol,
anti-leakage controls, and pre-registered decision flow (v3 -> v4).

Exports both vector SVG and 300-DPI PNG to presentation/paper-report/figures/.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common_style import COLORS, apply_pub_style, save_svg_and_png


def card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    header_fc: str,
    body_fc: str = "#FFFFFF",
    ec: str = COLORS["gray"],
) -> None:
    outer = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.09",
        facecolor=body_fc, edgecolor=ec, linewidth=1.05, zorder=1,
    )
    ax.add_patch(outer)
    hdr_h = 0.34
    hdr = FancyBboxPatch(
        (x, y + h - hdr_h), w, hdr_h,
        boxstyle="round,pad=0.0,rounding_size=0.09",
        facecolor=header_fc, edgecolor=ec, linewidth=1.05, zorder=2,
    )
    ax.add_patch(hdr)
    # Square off bottom corners of header strip cleanly
    ax.add_patch(
        plt.Rectangle((x + 0.01, y + h - hdr_h), w - 0.02, 0.12, facecolor=header_fc, edgecolor="none", zorder=2)
    )
    ax.text(
        x + w / 2, y + h - hdr_h / 2, title,
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#FFFFFF", zorder=3,
    )


def inner_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str,
    ec: str,
    fontsize: float = 6.5,
    bold_first: bool = False,
    ls: str = "-",
) -> None:
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.06",
        facecolor=fc, edgecolor=ec, linewidth=0.9, linestyle=ls, zorder=3,
    )
    ax.add_patch(p)
    if bold_first and "\n" in text:
        first, rest = text.split("\n", 1)
        ax.text(
            x + 0.09, y + h - 0.09, first,
            ha="left", va="top", fontsize=fontsize + 0.3, fontweight="bold",
            color=COLORS["black"], zorder=4,
        )
        ax.text(
            x + 0.09, y + h - 0.28, rest,
            ha="left", va="top", fontsize=fontsize, color=COLORS["black"],
            linespacing=1.24, zorder=4,
        )
    else:
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fontsize, color=COLORS["black"],
            linespacing=1.24, zorder=4,
        )


def arrow(ax: plt.Axes, p1: tuple[float, float], p2: tuple[float, float], color: str = COLORS["black"]) -> None:
    ax.add_patch(
        FancyArrowPatch(
            p1, p2,
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color=color, linewidth=1.35, shrinkA=0, shrinkB=0, zorder=5,
        )
    )


def build_figure() -> plt.Figure:
    apply_pub_style()
    fig, ax = plt.subplots(figsize=(10.6, 3.85))
    ax.set_xlim(0.0, 10.6)
    ax.set_ylim(0.0, 3.85)
    ax.axis("off")

    # Column geometry
    y0, h_col = 0.14, 3.57
    cols = [
        (0.12, 2.55),
        (2.95, 2.38),
        (5.61, 2.38),
        (8.27, 2.21),
    ]

    # -------------------------------------------------------------------------
    # COL 1: Two-Stage Data & Anti-Leakage Controls
    # -------------------------------------------------------------------------
    x, w = cols[0]
    card(ax, x, y0, w, h_col, "1. Multi-Domain Data & Splits", COLORS["blue"], "#FCFDFE", COLORS["blue"])
    inner_box(
        ax, x + 0.10, 2.38, w - 0.20, 0.88,
        "Stage I (v3): 1,600 Train Pairs\n• 639 lolv2, 561 huawei, 400 blur\n• repeat=2 → 3,200/ep (28k steps)\n• nikon test = zero-shot",
        fc=COLORS["fill_blue"], ec=COLORS["blue"], fontsize=6.3, bold_first=True,
    )
    inner_box(
        ax, x + 0.10, 1.32, w - 0.20, 0.96,
        "Stage II (v4): 6,777 Train Pairs (4.24×)\n• 639 lolv2, 2,380 huawei, 1,858 blur\n• +1,000 nikon, +900 lolv2syn\n• QuotaSampler 4,800/ep (42k steps)",
        fc=COLORS["fill_blue"], ec=COLORS["blue"], fontsize=6.3, bold_first=True,
    )
    inner_box(
        ax, x + 0.10, 0.24, w - 0.20, 0.98,
        "Anti-Leakage & Fixed Eval Sets\n• LOL-Blur: 150 / 20 / 30 disjoint seqs\n• LSRW-Huawei: gap=10 index buffer\n• SHA-256 locked Val(150), Test(190)",
        fc=COLORS["fill_neutral"], ec=COLORS["gray"], fontsize=6.2, bold_first=True, ls="--",
    )

    # -------------------------------------------------------------------------
    # COL 2: Controlled Training Protocol
    # -------------------------------------------------------------------------
    x, w = cols[1]
    card(ax, x, y0, w, h_col, "2. Controlled Training (≤1.93M)", COLORS["black"], "#FCFDFE", COLORS["black"])
    inner_box(
        ax, x + 0.10, 2.38, w - 0.20, 0.88,
        "3 Matched Lightweight Models\n• DarkIR-Edge (C=24): 1.924M\n• DarkIR-Edge no-FFT: 1.495M\n• Standard U-Net (b=32): 1.928M",
        fc=COLORS["fill_neutral"], ec=COLORS["gray"], fontsize=6.3, bold_first=True,
    )
    inner_box(
        ax, x + 0.10, 1.44, w - 0.20, 0.84,
        "Shared 4-Term CompositeLoss\n$\\mathcal{L}_1 + 0.2\\,\\mathcal{L}_{\\mathrm{SSIM}} + 0.1\\,\\mathcal{L}_{\\mathrm{color}}$\n$+ 0.5\\,\\mathcal{L}_{\\mathrm{side}}$ (0 for U-Net)",
        fc=COLORS["fill_purple"], ec=COLORS["purple"], fontsize=6.3, bold_first=True,
    )
    inner_box(
        ax, x + 0.10, 0.24, w - 0.20, 1.10,
        "Fixed Schedule (No Early Stop)\n• 70 epochs, AdamW, batch=8\n• CosineLR $2\\!\\times\\!10^{-4}\\!\\to\\!10^{-6}$\n• 256² crop + H/V flip (no rot90)\n• 2 seeds (42, 123); EMA final.pt",
        fc=COLORS["fill_neutral"], ec=COLORS["gray"], fontsize=6.2, bold_first=True,
    )

    # -------------------------------------------------------------------------
    # COL 3: Pre-Registered Statistical Evaluation
    # -------------------------------------------------------------------------
    x, w = cols[2]
    card(ax, x, y0, w, h_col, "3. Pre-Registered Evaluation", COLORS["purple"], "#FCFDFE", COLORS["purple"])
    inner_box(
        ax, x + 0.10, 2.34, w - 0.20, 0.92,
        "Paired Statistical Protocol\n• 2-seed mean per test image (N=190)\n• 95% Bootstrap CI (2,000 resamples)\n• Paired t-test & Wilcoxon ($\\alpha=0.05$)",
        fc=COLORS["fill_purple"], ec=COLORS["purple"], fontsize=6.2, bold_first=True,
    )
    inner_box(
        ax, x + 0.10, 1.38, w - 0.20, 0.86,
        "RQ1 / RQ2 Equivalence Rule\n• Superiority only if 95% CI excludes 0\n• Otherwise: statistically equivalent\n• + Diagnostics: gtmean, lum_bias",
        fc=COLORS["fill_neutral"], ec=COLORS["gray"], fontsize=6.2, bold_first=True,
    )
    inner_box(
        ax, x + 0.10, 0.24, w - 0.20, 1.04,
        "v4 vs v3 Guard Rules (Locked)\n• Rule 1 (QT1): lolv2+huawei (130)\n  must satisfy $\\mathrm{CI}_{\\mathrm{lo}} \\geq -0.3$ dB\n• Rule 2: nikon (20) non-comparable\n• Rule 3: blur (40) $\\mathrm{CI}_{\\mathrm{lo}} > 0$ + QT1",
        fc=COLORS["fill_vermillion"], ec=COLORS["vermillion"], fontsize=6.1, bold_first=True,
    )

    # -------------------------------------------------------------------------
    # COL 4: Outcome & Rule 5 Decision Gate
    # -------------------------------------------------------------------------
    x, w = cols[3]
    card(ax, x, y0, w, h_col, "4. Gate Outcome (Rule 5)", COLORS["green"], "#FCFDFE", COLORS["green"])
    inner_box(
        ax, x + 0.10, 2.18, w - 0.20, 1.08,
        "Rule 1 Check: FAIL (3 / 3)\n• DarkIR-Edge: $\\mathrm{CI}_{\\mathrm{lo}} = -0.519$ dB\n• Std. U-Net: $\\mathrm{CI}_{\\mathrm{lo}} = -0.765$ dB\n• no-FFT: $\\mathrm{CI}_{\\mathrm{lo}} = -0.369$ dB\n(all breach $-0.3$ dB threshold)",
        fc=COLORS["fill_warn"], ec=COLORS["vermillion"], fontsize=6.1, bold_first=True,
    )
    inner_box(
        ax, x + 0.10, 1.38, w - 0.20, 0.70,
        "Rule 3 (blur, N=40): No Gain\n• All 3 models' 95% CIs cross 0\n  (deblurring capacity saturated)",
        fc=COLORS["fill_neutral"], ec=COLORS["gray"], fontsize=6.1, bold_first=True,
    )
    inner_box(
        ax, x + 0.10, 0.24, w - 0.20, 1.04,
        "Final Decision (Rule 5)\n• Retain Stage I (v3) weights\n• Default Demo: Standard U-Net\n  (equal PSNR, 2.40×–2.42× faster\n  FP32 on L4, lower LPIPS)",
        fc=COLORS["fill_green"], ec=COLORS["green"], fontsize=6.1, bold_first=True,
    )

    # Arrows between columns
    for i in range(3):
        x_end = cols[i][0] + cols[i][1]
        x_start = cols[i + 1][0]
        arrow(ax, (x_end + 0.02, 1.92), (x_start - 0.02, 1.92))

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    return fig


if __name__ == "__main__":
    figure = build_figure()
    save_svg_and_png(figure, "fig2_experimental_protocol", dpi=300)
