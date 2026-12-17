"""Generate Figure 4: Multi-domain illumination diagnostics explaining v4 raw PSNR
drop via (a) Raw PSNR vs. GT-mean-aligned PSNR (Illumination Gap) and
(b) Luminance bias shift (lum_bias, Y BT.601) from Stage I (v3) to Stage II (v4).

Reads raw CSVs directly from colab-results/ (v3 & v4).
Exports both vector SVG and 300-DPI PNG to presentation/paper-report/figures/.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common_style import COLORS, V3_LATEST, V4_LATEST, apply_pub_style, save_svg_and_png


def load_diagnostics() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    g_v3 = pd.read_csv(V3_LATEST / "diagnostic_gtmean.csv")
    g_v4 = pd.read_csv(V4_LATEST / "diagnostic_gtmean.csv")
    e_v3 = pd.read_csv(V3_LATEST / "table_extra.csv")
    e_v4 = pd.read_csv(V4_LATEST / "table_extra.csv")
    return g_v3, g_v4, e_v3, e_v4


def build_figure() -> plt.Figure:
    apply_pub_style()
    g_v3, g_v4, e_v3, e_v4 = load_diagnostics()

    domains = ["blur", "huawei", "lolv2", "nikon"]
    dom_labels = ["blur\n(40)", "huawei\n(30)", "lolv2\n(100)", "nikon\n(20)"]
    models = [
        ("DarkIR-Edge (ours)", "DarkIR-Edge", COLORS["blue"], "o", -0.25),
        ("DarkIR-Edge (no FFT)", "no-FFT", COLORS["green"], "^", 0.0),
        ("Standard U-Net", "Std. U-Net", COLORS["vermillion"], "s", 0.25),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.5, 3.65), layout="constrained"
    )

    x_base = np.arange(len(domains))

    # =========================================================================
    # PANEL (a): Raw PSNR -> GT-Mean Aligned PSNR (Illumination Gap)
    # =========================================================================
    for m_key, m_lbl, col, mk, dx in models:
        s3 = g_v3[g_v3["method"] == m_key].set_index("domain")
        s4 = g_v4[g_v4["method"] == m_key].set_index("domain")

        for i, dom in enumerate(domains):
            # Plot v3 slightly left (-0.055) and v4 slightly right (+0.055) around model slot
            for stage, df_s, sub_dx, ls, alpha_ln in [
                ("v3", s3, -0.048, ":", 0.75),
                ("v4", s4, +0.048, "-", 1.0),
            ]:
                xx = x_base[i] + dx + sub_dx
                raw = float(df_s.loc[dom, "psnr"])
                gtm = float(df_s.loc[dom, "psnr_gtmean"])
                ax1.plot(
                    [xx, xx],
                    [raw, gtm],
                    color=col,
                    linestyle=ls,
                    linewidth=1.5 if stage == "v4" else 1.2,
                    alpha=alpha_ln,
                    zorder=2,
                )
                # Raw PSNR = hollow marker
                ax1.scatter(
                    xx,
                    raw,
                    marker=mk,
                    s=30 if stage == "v4" else 22,
                    facecolors="#FFFFFF",
                    edgecolors=col,
                    linewidths=1.2,
                    zorder=4,
                )
                # GT-mean aligned PSNR = filled marker
                ax1.scatter(
                    xx,
                    gtm,
                    marker=mk,
                    s=32 if stage == "v4" else 24,
                    facecolors=col,
                    edgecolors="#FFFFFF" if stage == "v4" else col,
                    linewidths=0.6,
                    zorder=5,
                )

    # Highlight the dominant lolv2 Illumination Gap explicitly in open whitespace
    ax1.annotate(
        "lolv2 Gap:\n+5.30–5.70 (v3)\n→ +5.71–6.15 dB (v4)",
        xy=(1.96, 23.6),
        xytext=(1.80, 17.7),
        fontsize=6.6,
        fontweight="bold",
        color=COLORS["black"],
        ha="center",
        bbox={"boxstyle": "round,pad=0.28", "fc": "#FFFDF5", "ec": "#C9B97A", "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": COLORS["gray"], "lw": 0.9},
        zorder=6,
    )

    # Custom clean legend for Panel (a)
    from matplotlib.lines import Line2D
    handles_a = [
        Line2D([0], [0], color=COLORS["blue"], marker="o", ls="-", ms=5.5, label="DarkIR-Edge"),
        Line2D([0], [0], color=COLORS["green"], marker="^", ls="-", ms=5.5, label="no-FFT"),
        Line2D([0], [0], color=COLORS["vermillion"], marker="s", ls="-", ms=5.5, label="Std. U-Net"),
        Line2D([0], [0], color=COLORS["gray"], marker="o", mfc="#FFFFFF", mec=COLORS["gray"], ls="none", ms=5, label="Hollow = Raw PSNR"),
        Line2D([0], [0], color=COLORS["gray"], marker="o", mfc=COLORS["gray"], ls="none", ms=5, label="Filled = GT-Mean PSNR"),
        Line2D([0], [0], color=COLORS["gray"], ls=":", lw=1.3, label="Left dotted = v3 | Right solid = v4"),
    ]
    ax1.legend(
        handles=handles_a,
        loc="lower left",
        ncol=2,
        fontsize=6.4,
        columnspacing=0.8,
        handlelength=1.4,
        borderpad=0.35,
    )
    ax1.set_xticks(x_base)
    ax1.set_xticklabels(dom_labels)
    ax1.set_ylim(13.2, 28.4)
    ax1.set_ylabel("PSNR (dB)")
    ax1.set_title("(a) Raw PSNR vs. GT-Mean-Aligned PSNR (Illumination Gap)", pad=6)
    ax1.grid(axis="x", visible=False)

    # =========================================================================
    # PANEL (b): Luminance Bias Shift (lum_bias, Y BT.601) from v3 -> v4
    # =========================================================================
    ax2.axhline(0.0, color=COLORS["black"], linestyle="--", linewidth=1.0, zorder=2)

    for m_key, m_lbl, col, mk, dx in models:
        s3 = e_v3[e_v3["method"] == m_key].set_index("domain")
        s4 = e_v4[e_v4["method"] == m_key].set_index("domain")

        for i, dom in enumerate(domains):
            xx = x_base[i] + dx
            b3 = float(s3.loc[dom, "lum_bias"])
            b4 = float(s4.loc[dom, "lum_bias"])

            # Directional arrow from v3 -> v4
            ax2.annotate(
                "",
                xy=(xx, b4),
                xytext=(xx, b3),
                arrowprops={
                    "arrowstyle": "-|>,head_length=0.45,head_width=0.25",
                    "color": col,
                    "lw": 1.6,
                    "shrinkA": 2,
                    "shrinkB": 2,
                },
                zorder=3,
            )
            # v3 start point (hollow)
            ax2.scatter(
                xx,
                b3,
                marker=mk,
                s=34,
                facecolors="#FFFFFF",
                edgecolors=col,
                linewidths=1.3,
                label=f"{m_lbl}" if i == 0 else None,
                zorder=4,
            )
            # v4 end point (filled)
            ax2.scatter(
                xx,
                b4,
                marker=mk,
                s=34,
                facecolors=col,
                edgecolors="#FFFFFF",
                linewidths=0.5,
                zorder=5,
            )

    # Annotate key opposing shifts cleanly
    ax2.text(
        1.0, -13.6,
        "huawei: closer to 0\n(−11.6 → −8.2 DarkIR-Edge)",
        ha="center", va="top", fontsize=6.4, color=COLORS["gray"],
    )
    ax2.text(
        2.0, 18.2,
        "lolv2: brighter overshoot\n(+12.9 → +15.0 DarkIR-Edge)",
        ha="center", va="bottom", fontsize=6.4, color=COLORS["gray"],
    )
    ax2.text(
        3.0, -8.2,
        "nikon: sign flip\n(− → +)",
        ha="center", va="top", fontsize=6.4, color=COLORS["gray"],
    )

    handles_b = [
        Line2D([0], [0], color=COLORS["blue"], marker="o", ls="-", ms=5.5, label="DarkIR-Edge"),
        Line2D([0], [0], color=COLORS["green"], marker="^", ls="-", ms=5.5, label="no-FFT"),
        Line2D([0], [0], color=COLORS["vermillion"], marker="s", ls="-", ms=5.5, label="Std. U-Net"),
        Line2D([0], [0], color=COLORS["gray"], marker="o", mfc="#FFFFFF", mec=COLORS["gray"], ls="none", ms=5, label="Hollow = v3 → Filled = v4"),
    ]
    ax2.legend(
        handles=handles_b,
        loc="upper left",
        fontsize=6.5,
        handlelength=1.4,
        borderpad=0.35,
    )
    ax2.set_xticks(x_base)
    ax2.set_xticklabels(dom_labels)
    ax2.set_ylim(-17.8, 22.0)
    ax2.set_ylabel("Luminance Bias $\\mathrm{lum\\_bias}$ (Y BT.601, [0–255])")
    ax2.set_title("(b) Cross-Domain Luminance Shift (Stage I v3 → Stage II v4)", pad=6)
    ax2.grid(axis="x", visible=False)

    return fig


if __name__ == "__main__":
    figure = build_figure()
    save_svg_and_png(figure, "fig4_illumination_diagnostics", dpi=300)
