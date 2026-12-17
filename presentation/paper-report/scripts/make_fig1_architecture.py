"""Generate Figure 1: DarkIR-Edge (C=24, 1,924,038 params) architecture schematic
and internal module diagrams (EBlock + FreMLP, DBlock Di-SpAM, GatedSkip).

Exports both vector SVG and 300-DPI PNG to presentation/paper-report/figures/.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from common_style import COLORS, apply_pub_style, save_svg_and_png


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str = "#FFFFFF",
    ec: str = COLORS["black"],
    lw: float = 1.0,
    fontsize: float = 7.4,
    bold: bool = False,
    ls: str = "-",
    text_color: str = COLORS["black"],
    rounding: float = 0.08,
    zorder: int = 3,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=text_color,
        linespacing=1.18,
        zorder=zorder + 1,
    )
    return patch


def draw_circle_op(
    ax: plt.Axes,
    cx: float,
    cy: float,
    symbol: str,
    r: float = 0.13,
    fc: str = "#FFFFFF",
    ec: str = COLORS["black"],
    fontsize: float = 8.5,
) -> None:
    circ = Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=1.1, zorder=5)
    ax.add_patch(circ)
    ax.text(
        cx,
        cy,
        symbol,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=COLORS["black"],
        zorder=6,
    )


def draw_arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str = COLORS["black"],
    lw: float = 1.1,
    ls: str = "-",
    rad: float = 0.0,
    zorder: int = 4,
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_polyline_arrow(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    color: str = COLORS["black"],
    lw: float = 1.1,
    ls: str = "-",
    zorder: int = 4,
) -> None:
    xs = [p[0] for p in pts[:-1]]
    ys = [p[1] for p in pts[:-1]]
    if len(pts) > 2:
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, zorder=zorder)
    draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, zorder=zorder)


def build_figure() -> plt.Figure:
    apply_pub_style()
    fig, ax = plt.subplots(figsize=(10.6, 6.4))
    ax.set_xlim(0.0, 10.6)
    ax.set_ylim(0.0, 6.4)
    ax.axis("off")

    # =========================================================================
    # PANEL (a): OVERALL ASYMMETRIC HIERARCHY (y = 2.75 .. 6.28)
    # =========================================================================
    panel_a = FancyBboxPatch(
        (0.10, 2.72),
        10.40,
        3.56,
        boxstyle="round,pad=0.0,rounding_size=0.10",
        facecolor="#FCFDFE",
        edgecolor="#C8D1DC",
        linewidth=0.9,
        zorder=1,
    )
    ax.add_patch(panel_a)
    ax.text(
        0.24,
        6.10,
        "(a) Overall DarkIR-Edge Architecture  (C = 24, 1,924,038 params; asymmetric [1, 2, 3] enc / [2E+2D] bot / [3, 1, 1] dec)",
        fontsize=8.6,
        fontweight="bold",
        color=COLORS["black"],
        va="center",
    )

    # --- Input block ---
    draw_box(
        ax, 0.24, 4.92, 1.05, 0.62,
        "Input $I_{\\mathrm{in}}$\n$3 \\times H \\times W$\nReflect Pad ($\\times 8$)",
        fc=COLORS["fill_neutral"], ec=COLORS["gray"], fontsize=6.9,
    )
    draw_box(
        ax, 1.46, 4.92, 1.12, 0.62,
        "Concat $I_{\\max}$\n$\\max(R,G,B)$\nConv $3\\!\\times\\!3$ ($4\\!\\to\\!24$)",
        fc=COLORS["fill_blue"], ec=COLORS["blue"], fontsize=6.8,
    )
    draw_arrow(ax, (1.29, 5.23), (1.46, 5.23))

    # --- Encoder stages (Left descending) ---
    # Level 1 (C=24)
    draw_box(
        ax, 2.78, 4.95, 1.38, 0.56,
        "Enc 1: $1\\times$EBlock\n$C=24,\\; H_p \\times W_p$",
        fc=COLORS["fill_blue"], ec=COLORS["blue"], bold=True, fontsize=7.1,
    )
    draw_arrow(ax, (2.58, 5.23), (2.78, 5.23))

    # Level 2 (C=48)
    draw_box(
        ax, 2.78, 4.18, 1.38, 0.56,
        "Enc 2: $2\\times$EBlock\n$C=48,\\; H_p/2 \\times W_p/2$",
        fc=COLORS["fill_blue"], ec=COLORS["blue"], bold=True, fontsize=7.1,
    )
    draw_arrow(ax, (3.47, 4.95), (3.47, 4.74), color=COLORS["blue"])
    ax.text(3.54, 4.845, "↓ $2\\!\\times\\!2, s\\!=\\!2$", fontsize=6.2, color=COLORS["gray"], va="center")

    # Level 3 (C=96)
    draw_box(
        ax, 2.78, 3.41, 1.38, 0.56,
        "Enc 3: $3\\times$EBlock\n$C=96,\\; H_p/4 \\times W_p/4$",
        fc=COLORS["fill_blue"], ec=COLORS["blue"], bold=True, fontsize=7.1,
    )
    draw_arrow(ax, (3.47, 4.18), (3.47, 3.97), color=COLORS["blue"])
    ax.text(3.54, 4.075, "↓ $2\\!\\times\\!2, s\\!=\\!2$", fontsize=6.2, color=COLORS["gray"], va="center")

    # --- Bottleneck (Bottom center, y=2.84..3.28) ---
    draw_box(
        ax, 3.30, 2.82, 1.32, 0.45,
        "Bot Enc: $2\\times$EBlock\n$C=192$ ($X_{\\mathrm{light}}$)",
        fc=COLORS["fill_blue"], ec=COLORS["blue"], bold=True, fontsize=6.7,
    )
    draw_box(
        ax, 4.92, 2.82, 1.48, 0.45,
        "Bot Dec: $2\\times$DBlock\n$C=192,\\; d\\in\\{1,4,9\\}$",
        fc=COLORS["fill_vermillion"], ec=COLORS["vermillion"], bold=True, fontsize=6.7,
    )
    # Down arrow Enc3 -> Bot Enc
    draw_polyline_arrow(
        ax, [(3.47, 3.41), (3.47, 3.27)], color=COLORS["blue"], lw=1.1
    )
    ax.text(2.58, 3.33, "↓ $2\\!\\times\\!2, s\\!=\\!2$ ($H_p/8$)", fontsize=6.1, color=COLORS["gray"], va="center")

    # Bot Enc -> Bot Dec + residual skip X_light -> (+)
    draw_arrow(ax, (4.62, 3.045), (4.92, 3.045))
    draw_circle_op(ax, 6.66, 3.045, "+", r=0.11, fc="#FFFFFF", ec=COLORS["black"])
    draw_arrow(ax, (6.40, 3.045), (6.55, 3.045))
    # Skip over Bot Dec underneath
    draw_polyline_arrow(
        ax,
        [(4.77, 3.045), (4.77, 2.755), (6.66, 2.755), (6.66, 2.935)],
        color=COLORS["gray"],
        lw=0.95,
        ls="--",
    )

    # Side supervision branch from X_light (left side of bottleneck)
    draw_box(
        ax, 0.24, 2.82, 2.66, 0.45,
        "Side Head: Conv $3\\!\\times\\!3$ ($192\\!\\to\\!3$) $\\to \\hat{I}_{\\mathrm{side}}$ ($1/8$)\nDeep Supervision: $+0.5\\,\\mathcal{L}_{\\mathrm{side}}$",
        fc=COLORS["fill_green"], ec=COLORS["green"], fontsize=6.6,
    )
    draw_arrow(ax, (3.30, 3.045), (2.90, 3.045), color=COLORS["green"], lw=1.1, ls="--")

    # --- Decoder stages (Right ascending) ---
    # Level 3 (C=96)
    draw_circle_op(ax, 6.66, 3.69, "+", r=0.11)
    draw_box(
        ax, 6.95, 3.41, 1.42, 0.56,
        "Dec 3: $3\\times$DBlock\n$C=96,\\; H_p/4 \\times W_p/4$",
        fc=COLORS["fill_vermillion"], ec=COLORS["vermillion"], bold=True, fontsize=7.1,
    )
    draw_arrow(ax, (6.66, 3.155), (6.66, 3.58), color=COLORS["vermillion"])
    ax.text(6.77, 3.31, "↑ PS(2)", fontsize=6.1, color=COLORS["gray"], va="center")
    draw_arrow(ax, (6.77, 3.69), (6.95, 3.69))

    # Level 2 (C=48)
    draw_circle_op(ax, 6.66, 4.46, "+", r=0.11)
    draw_box(
        ax, 6.95, 4.18, 1.42, 0.56,
        "Dec 2: $1\\times$DBlock\n$C=48,\\; H_p/2 \\times W_p/2$",
        fc=COLORS["fill_vermillion"], ec=COLORS["vermillion"], bold=True, fontsize=7.1,
    )
    draw_polyline_arrow(
        ax, [(7.66, 3.97), (7.66, 4.07), (6.66, 4.07), (6.66, 4.35)],
        color=COLORS["vermillion"], lw=1.1,
    )
    ax.text(7.72, 4.075, "↑ $1\\!\\times\\!1$+PS(2)", fontsize=6.1, color=COLORS["gray"], va="center")
    draw_arrow(ax, (6.77, 4.46), (6.95, 4.46))

    # Level 1 (C=24)
    draw_circle_op(ax, 6.66, 5.23, "+", r=0.11)
    draw_box(
        ax, 6.95, 4.95, 1.42, 0.56,
        "Dec 1: $1\\times$DBlock\n$C=24,\\; H_p \\times W_p$",
        fc=COLORS["fill_vermillion"], ec=COLORS["vermillion"], bold=True, fontsize=7.1,
    )
    draw_polyline_arrow(
        ax, [(7.66, 4.74), (7.66, 4.84), (6.66, 4.84), (6.66, 5.12)],
        color=COLORS["vermillion"], lw=1.1,
    )
    ax.text(7.72, 4.845, "↑ $1\\!\\times\\!1$+PS(2)", fontsize=6.1, color=COLORS["gray"], va="center")
    draw_arrow(ax, (6.77, 5.23), (6.95, 5.23))

    # --- GatedSkip bridges across levels 1, 2, 3 ---
    for y_mid, c_label in [(5.23, "24"), (4.46, "48"), (3.69, "96")]:
        draw_box(
            ax, 4.80, y_mid - 0.17, 1.24, 0.34,
            f"GatedSkip ($C\\!=\\!{c_label}$)",
            fc=COLORS["fill_purple"], ec=COLORS["purple"], bold=True, fontsize=6.7,
        )
        draw_arrow(ax, (4.16, y_mid), (4.80, y_mid), color=COLORS["purple"], ls="--", lw=1.05)
        draw_arrow(ax, (6.04, y_mid), (6.55, y_mid), color=COLORS["purple"], ls="--", lw=1.05)

    # --- Output block + Global Residual ---
    draw_box(
        ax, 8.54, 4.95, 0.80, 0.56,
        "Conv $3\\!\\times\\!3$\n($24\\!\\to\\!3$)",
        fc=COLORS["fill_neutral"], ec=COLORS["gray"], fontsize=6.8,
    )
    draw_arrow(ax, (8.37, 5.23), (8.54, 5.23))

    draw_circle_op(ax, 9.56, 5.23, "+", r=0.11)
    draw_arrow(ax, (9.34, 5.23), (9.45, 5.23))

    draw_box(
        ax, 9.78, 4.95, 0.62, 0.56,
        "Crop\n$\\hat{I}$",
        fc=COLORS["fill_neutral"], ec=COLORS["black"], bold=True, fontsize=7.2,
    )
    draw_arrow(ax, (9.67, 5.23), (9.78, 5.23))

    # Global Residual highway from Input I_pad to Output (+)
    draw_polyline_arrow(
        ax,
        [(0.765, 5.54), (0.765, 5.83), (9.56, 5.83), (9.56, 5.34)],
        color=COLORS["black"],
        lw=1.1,
        ls="-",
    )
    ax.text(
        5.25,
        5.89,
        "Global Residual Skip: $\\hat{I} = (\\mathrm{End}(X_{\\mathrm{dec}}) + I_{\\mathrm{pad}})_{[:, :, :H, :W]}$",
        ha="center",
        va="bottom",
        fontsize=6.9,
        color=COLORS["black"],
        bbox={"boxstyle": "round,pad=0.12", "fc": "#FCFDFE", "ec": "none"},
    )

    # =========================================================================
    # PANEL (b): INTERNAL MODULE MECHANISMS (y = 0.12 .. 2.56)
    # =========================================================================
    # --- (b1) EBlock + FreMLP ---
    b1 = FancyBboxPatch(
        (0.10, 0.12), 4.80, 2.44,
        boxstyle="round,pad=0.0,rounding_size=0.10",
        facecolor="#FCFDFE", edgecolor=COLORS["blue"], linewidth=1.0, zorder=1,
    )
    ax.add_patch(b1)
    ax.text(
        0.22, 2.40,
        "(b1) EBlock: Spatial NAF-like Branch + FreMLP (FP32)",
        fontsize=7.9, fontweight="bold", color=COLORS["blue"], va="center",
    )

    # Row 1: Spatial branch
    ax.text(0.20, 1.98, "$U$", fontsize=7.6, fontweight="bold", va="center")
    draw_arrow(ax, (0.35, 1.98), (0.50, 1.98))
    draw_box(ax, 0.50, 1.76, 0.62, 0.44, "LN2d\n(FP32)", fc="#FFFFFF", ec=COLORS["blue"], fontsize=6.3)
    draw_arrow(ax, (1.12, 1.98), (1.24, 1.98))
    draw_box(ax, 1.24, 1.76, 1.16, 0.44, "DW $3\\!\\times\\!3 \\to 1\\!\\times\\!1$\n$(c\\!\\to\\!2c) \\to$ DW $3\\!\\times\\!3$", fc=COLORS["fill_blue"], ec=COLORS["blue"], fontsize=6.1)
    draw_arrow(ax, (2.40, 1.98), (2.52, 1.98))
    draw_box(ax, 2.52, 1.76, 0.88, 0.44, "SimpleGate\n$\\to$ SCA", fc=COLORS["fill_blue"], ec=COLORS["blue"], fontsize=6.3)
    draw_arrow(ax, (3.40, 1.98), (3.52, 1.98))
    draw_box(ax, 3.52, 1.76, 0.66, 0.44, "Conv $1\\!\\times\\!1$\n$\\times\\beta$", fc="#FFFFFF", ec=COLORS["blue"], fontsize=6.3)
    draw_arrow(ax, (4.18, 1.98), (4.33, 1.98))
    draw_circle_op(ax, 4.44, 1.98, "+", r=0.10)
    # Residual U -> (+)
    draw_polyline_arrow(
        ax, [(0.40, 1.98), (0.40, 2.27), (4.44, 2.27), (4.44, 2.08)],
        color=COLORS["gray"], lw=0.85, ls="--",
    )
    ax.text(4.67, 1.98, "$Y$", fontsize=7.6, fontweight="bold", va="center")
    draw_arrow(ax, (4.54, 1.98), (4.63, 1.98))

    # Row 2: Dashed FreMLP ablation container
    fre_box = FancyBboxPatch(
        (0.20, 0.24), 4.60, 1.32,
        boxstyle="round,pad=0.0,rounding_size=0.08",
        facecolor=COLORS["fill_green"], edgecolor=COLORS["green"],
        linewidth=1.1, linestyle="--", zorder=2,
    )
    ax.add_patch(fre_box)
    ax.text(
        0.44, 1.43,
        "FreMLP (FP32) — Ablated in no-FFT (self.freq = None, -22.3% params)",
        fontsize=6.5, fontweight="bold", color=COLORS["green"], va="center", zorder=4,
    )
    # Connect Y down to FreMLP input (clear of label at x=0.44)
    draw_polyline_arrow(
        ax, [(4.73, 1.88), (4.73, 1.62), (0.31, 1.62), (0.31, 0.88), (0.43, 0.88)],
        color=COLORS["black"], lw=0.9,
    )
    draw_box(ax, 0.43, 0.64, 0.70, 0.48, "LN2d $\\to$\nrfft2 (FP32)", fc="#FFFFFF", ec=COLORS["green"], fontsize=6.0, zorder=4)
    draw_arrow(ax, (1.13, 0.88), (1.24, 0.88), zorder=5)
    draw_box(ax, 1.24, 0.64, 1.22, 0.48, "Mag $M$: $1\\!\\times\\!1\\!\\to$ LReLU\n$\\to 1\\!\\times\\!1$ ($c\\!\\to\\!2c\\!\\to\\!c$)", fc="#FFFFFF", ec=COLORS["green"], fontsize=5.9, zorder=4)
    draw_arrow(ax, (2.46, 0.88), (2.57, 0.88), zorder=5)
    draw_box(ax, 2.57, 0.64, 0.98, 0.48, "Phase-preserve\n$X_f\\!\\odot\\!(M_{\\mathrm{out}}/M)$\n$\\to$ irfft2", fc="#FFFFFF", ec=COLORS["green"], fontsize=5.8, zorder=4)
    draw_arrow(ax, (3.55, 0.88), (3.66, 0.88), zorder=5)
    draw_box(ax, 3.66, 0.64, 0.44, 0.48, "$\\odot Y$\n$\\times\\gamma$", fc="#FFFFFF", ec=COLORS["green"], fontsize=6.2, zorder=4)
    draw_arrow(ax, (4.10, 0.88), (4.21, 0.88), zorder=5)
    draw_circle_op(ax, 4.32, 0.88, "+", r=0.10)
    # Residual Y -> (+) inside FreMLP
    draw_polyline_arrow(
        ax, [(0.31, 0.88), (0.31, 0.40), (4.32, 0.40), (4.32, 0.78)],
        color=COLORS["gray"], lw=0.85, ls="--", zorder=5,
    )
    draw_arrow(ax, (4.42, 0.88), (4.51, 0.88), zorder=5)
    ax.text(4.53, 0.88, "$X_{\\mathrm{out}}$", fontsize=6.7, fontweight="bold", va="center", zorder=6)

    # --- (b2) DBlock (Di-SpAM) ---
    b2 = FancyBboxPatch(
        (5.06, 0.12), 3.44, 2.44,
        boxstyle="round,pad=0.0,rounding_size=0.10",
        facecolor="#FCFDFE", edgecolor=COLORS["vermillion"], linewidth=1.0, zorder=1,
    )
    ax.add_patch(b2)
    ax.text(
        5.18, 2.40,
        "(b2) DBlock: Di-SpAM + FFN",
        fontsize=7.9, fontweight="bold", color=COLORS["vermillion"], va="center",
    )

    # Row 1: Di-SpAM dilated branches + residual skip
    draw_box(ax, 5.22, 1.48, 0.80, 0.56, "LN2d $\\to 1\\!\\times\\!1$\n$(c\\!\\to\\!2c)$\nGConv $3\\!\\times\\!3$", fc=COLORS["fill_vermillion"], ec=COLORS["vermillion"], fontsize=5.9)
    # Parallel 3 dilated branches
    for y_b, d_val in [(2.00, "d=1"), (1.67, "d=4"), (1.34, "d=9")]:
        draw_box(ax, 6.22, y_b - 0.12, 0.64, 0.24, f"DW $3\\!\\times\\!3$ {d_val}", fc="#FFFFFF", ec=COLORS["vermillion"], fontsize=5.7)
        draw_arrow(ax, (6.02, 1.76), (6.22, y_b), color=COLORS["vermillion"], lw=0.85)
        draw_arrow(ax, (6.86, y_b), (7.03, 1.76), color=COLORS["vermillion"], lw=0.85)
    draw_circle_op(ax, 7.14, 1.76, "$\\Sigma$", r=0.10)
    draw_arrow(ax, (7.24, 1.76), (7.36, 1.76))
    draw_box(ax, 7.36, 1.48, 0.72, 0.56, "SimpleGate\n$\\to$ SCA\n$1\\!\\times\\!1, \\times\\beta$", fc=COLORS["fill_vermillion"], ec=COLORS["vermillion"], fontsize=5.9)
    draw_arrow(ax, (8.08, 1.76), (8.20, 1.76))
    draw_circle_op(ax, 8.31, 1.76, "+", r=0.10)
    # Residual skip over Di-SpAM
    draw_arrow(ax, (5.10, 1.76), (5.22, 1.76), lw=0.9)
    draw_polyline_arrow(
        ax, [(5.13, 1.76), (5.13, 2.24), (8.31, 2.24), (8.31, 1.86)],
        color=COLORS["gray"], lw=0.85, ls="--",
    )

    # Row 2: FFN
    draw_polyline_arrow(
        ax, [(8.31, 1.66), (8.31, 1.10), (5.30, 1.10), (5.30, 0.72), (5.42, 0.72)],
        color=COLORS["black"], lw=0.9,
    )
    draw_box(ax, 5.42, 0.48, 0.60, 0.48, "LN2d", fc="#FFFFFF", ec=COLORS["vermillion"], fontsize=6.4)
    draw_arrow(ax, (6.02, 0.72), (6.14, 0.72))
    draw_box(ax, 6.14, 0.48, 1.04, 0.48, "Conv $1\\!\\times\\!1$ ($c\\!\\to\\!2c$)\n$\\to$ SimpleGate", fc=COLORS["fill_vermillion"], ec=COLORS["vermillion"], fontsize=6.0)
    draw_arrow(ax, (7.18, 0.72), (7.30, 0.72))
    draw_box(ax, 7.30, 0.48, 0.68, 0.48, "Conv $1\\!\\times\\!1$\n$\\times\\gamma$", fc="#FFFFFF", ec=COLORS["vermillion"], fontsize=6.2)
    draw_arrow(ax, (7.98, 0.72), (8.14, 0.72))
    draw_circle_op(ax, 8.25, 0.72, "+", r=0.10)
    # Residual under FFN
    draw_polyline_arrow(
        ax, [(5.30, 0.72), (5.30, 0.28), (8.25, 0.28), (8.25, 0.62)],
        color=COLORS["gray"], lw=0.85, ls="--",
    )

    # --- (b3) GatedSkip ---
    b3 = FancyBboxPatch(
        (8.66, 0.12), 1.84, 2.44,
        boxstyle="round,pad=0.0,rounding_size=0.10",
        facecolor="#FCFDFE", edgecolor=COLORS["purple"], linewidth=1.0, zorder=1,
    )
    ax.add_patch(b3)
    ax.text(
        8.76, 2.40,
        "(b3) GatedSkip",
        fontsize=7.9, fontweight="bold", color=COLORS["purple"], va="center",
    )

    draw_box(ax, 9.18, 1.88, 0.80, 0.32, "Skip $S$", fc=COLORS["fill_purple"], ec=COLORS["purple"], bold=True, fontsize=6.8)
    draw_box(ax, 8.76, 1.18, 0.74, 0.36, "$f_{1\\times 1}(S)$", fc="#FFFFFF", ec=COLORS["purple"], fontsize=6.8)
    draw_box(ax, 9.66, 1.18, 0.74, 0.36, "$\\sigma(g_{1\\times 1}(S))$", fc="#FFFFFF", ec=COLORS["purple"], fontsize=6.6)
    draw_arrow(ax, (9.42, 1.88), (9.13, 1.54), color=COLORS["purple"])
    draw_arrow(ax, (9.74, 1.88), (10.03, 1.54), color=COLORS["purple"])

    draw_circle_op(ax, 9.58, 0.82, "$\\odot$", r=0.11, ec=COLORS["purple"])
    draw_arrow(ax, (9.13, 1.18), (9.49, 0.90), color=COLORS["purple"])
    draw_arrow(ax, (10.03, 1.18), (9.67, 0.90), color=COLORS["purple"])

    draw_circle_op(ax, 9.58, 0.42, "+", r=0.11, ec=COLORS["black"])
    draw_arrow(ax, (9.58, 0.71), (9.58, 0.53))
    # Identity skip S -> (+)
    draw_polyline_arrow(
        ax, [(9.98, 2.04), (10.45, 2.04), (10.45, 0.42), (9.69, 0.42)],
        color=COLORS["gray"], lw=0.9, ls="--",
    )
    ax.text(
        9.58, 0.21,
        "$S + f_{1\\times 1}(S) \\odot \\sigma(g_{1\\times 1}(S))$",
        ha="center", va="center", fontsize=6.2, color=COLORS["gray"],
    )

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    return fig


if __name__ == "__main__":
    figure = build_figure()
    save_svg_and_png(figure, "fig1_darkir_edge_architecture", dpi=300)
