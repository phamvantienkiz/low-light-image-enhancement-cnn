"""Generate Figure 3: Paired Bootstrap 95% CI forest plots for RQ1, RQ2, and RQ3
(2,000 resamples, 2-seed image averages, N=190 test images).

Reads raw CSVs directly from colab-results/ (v3 & v4) without hardcoding values.
Exports both vector SVG and 300-DPI PNG to presentation/paper-report/figures/.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common_style import COLORS, V3_LATEST, V4_RESULTS, apply_pub_style, save_svg_and_png


def load_paired_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    p_v3 = pd.read_csv(V3_LATEST / "paired_tests.csv")
    p_v4 = pd.read_csv(V4_RESULTS / "paired_tests.csv")
    p_v34 = pd.read_csv(V4_RESULTS / "paired_tests_v3_v4.csv")
    return p_v3, p_v4, p_v34


def plot_rq_pair(
    ax: plt.Axes,
    df_v3: pd.DataFrame,
    df_v4: pd.DataFrame,
    model_b: str,
    title: str,
    show_ylabels: bool = True,
) -> None:
    domains = ["pooled", "blur", "huawei", "lolv2", "nikon"]
    dom_labels = [
        "Pooled (190)",
        "blur (40)",
        "huawei (30)",
        "lolv2 (100)",
        "nikon (20)",
    ]
    y_pos = np.arange(len(domains))[::-1]
    offsets = {"v3": 0.16, "v4": -0.16}

    sub_v3 = df_v3[df_v3["b"] == model_b].set_index("domain")
    sub_v4 = df_v4[df_v4["b"] == model_b].set_index("domain")

    ax.axvline(0.0, color=COLORS["black"], linestyle="--", linewidth=1.0, zorder=2)

    for idx, dom in enumerate(domains):
        y = y_pos[idx]
        # Subtle horizontal separator between Pooled and individual domains
        if idx == 0:
            ax.axhline(y - 0.5, color="#CCCCCC", linestyle=":", linewidth=0.8, zorder=1)

        for stage, sub, col, mk, mfc, lbl in [
            ("v3", sub_v3, COLORS["blue"], "o", "#FFFFFF", "Stage I (v3)"),
            ("v4", sub_v4, COLORS["vermillion"], "s", COLORS["vermillion"], "Stage II (v4)"),
        ]:
            row = sub.loc[dom]
            mean = float(row["mean_delta_psnr"])
            lo = float(row["ci_lo"])
            hi = float(row["ci_hi"])
            yy = y + offsets[stage]
            ax.errorbar(
                mean,
                yy,
                xerr=[[mean - lo], [hi - mean]],
                fmt=mk,
                color=col,
                markerfacecolor=mfc,
                markeredgecolor=col,
                markeredgewidth=1.3,
                markersize=5.2,
                elinewidth=1.4,
                capsize=2.6,
                capthick=1.1,
                label=lbl if idx == 0 else None,
                zorder=4,
            )
            # Annotate Pooled mean directly for quick reading
            if dom == "pooled":
                ax.text(
                    hi + 0.05,
                    yy,
                    f"{mean:+.2f}",
                    va="center",
                    ha="left",
                    fontsize=6.8,
                    fontweight="bold",
                    color=col,
                )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(dom_labels if show_ylabels else [""] * len(domains))
    ax.set_xlim(-1.18, 1.18)
    ax.set_ylim(-1.18, len(domains) - 0.35)
    ax.set_xlabel("$\\Delta$PSNR (dB), 95% Bootstrap CI")
    ax.set_title(title, pad=6)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True, alpha=0.65)
    ax.legend(
        loc="lower center",
        ncol=2,
        columnspacing=0.9,
        handlelength=1.2,
        borderpad=0.32,
        fontsize=6.9,
    )


def plot_rq3_v4_v3(ax: plt.Axes, df_v34: pd.DataFrame) -> None:
    groups = ["lolv2+huawei", "blur", "nikon"]
    group_labels = [
        "lolv2+huawei\n(QT1, N=130)",
        "blur\n(QT3, N=40)",
        "nikon*\n(QT2, N=20)",
    ]
    models = [
        ("DarkIR-Edge (ours) [v4]", "DarkIR-Edge", COLORS["blue"], "o", 0.23),
        ("DarkIR-Edge (no FFT) [v4]", "no-FFT", COLORS["green"], "^", 0.0),
        ("Standard U-Net [v4]", "Std. U-Net", COLORS["vermillion"], "s", -0.23),
    ]
    y_pos = np.arange(len(groups))[::-1]

    # Pre-registered Rule 1 guard threshold (-0.3 dB) & violation zone
    ax.axvspan(-1.45, -0.3, color=COLORS["fill_warn"], alpha=0.75, zorder=0)
    ax.axvline(
        -0.3,
        color=COLORS["vermillion"],
        linestyle="-.",
        linewidth=1.15,
        zorder=2,
    )
    ax.axvline(0.0, color=COLORS["black"], linestyle="--", linewidth=1.0, zorder=2)
    ax.text(
        -0.34,
        2.64,
        "Rule 1 (−0.3 dB)",
        ha="right",
        va="center",
        fontsize=6.7,
        fontweight="bold",
        color=COLORS["vermillion"],
    )

    for g_idx, dom in enumerate(groups):
        y = y_pos[g_idx]
        if g_idx < len(groups) - 1:
            ax.axhline(y - 0.5, color="#DDDDDD", linestyle=":", linewidth=0.8, zorder=1)
        for m_key, m_lbl, col, mk, dy in models:
            row = df_v34[(df_v34["a"] == m_key) & (df_v34["domain"] == dom)].iloc[0]
            mean = float(row["mean_delta_psnr"])
            lo = float(row["ci_lo"])
            hi = float(row["ci_hi"])
            yy = y + dy
            ax.errorbar(
                mean,
                yy,
                xerr=[[mean - lo], [hi - mean]],
                fmt=mk,
                color=col,
                markerfacecolor=col,
                markeredgecolor="#FFFFFF",
                markeredgewidth=0.5,
                markersize=5.4,
                elinewidth=1.4,
                capsize=2.6,
                capthick=1.1,
                label=m_lbl if g_idx == 0 else None,
                zorder=4,
            )
            if dom == "lolv2+huawei":
                ax.text(
                    lo - 0.04,
                    yy,
                    f"{lo:.2f}",
                    ha="right",
                    va="center",
                    fontsize=6.4,
                    fontweight="bold",
                    color=col,
                )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(group_labels)
    ax.set_xlim(-1.45, 1.05)
    ax.set_ylim(-0.92, len(groups) - 0.18)
    ax.set_xlabel("$\\Delta$PSNR = v4 − v3 (dB), 95% CI")
    ax.set_title("(c) RQ3: Data Scaling (v4 − v3) & Rule 1", pad=6)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True, alpha=0.65)
    ax.legend(
        loc="lower center",
        ncol=3,
        columnspacing=0.7,
        handlelength=1.1,
        borderpad=0.30,
        fontsize=6.5,
    )


def build_figure() -> plt.Figure:
    apply_pub_style()
    p_v3, p_v4, p_v34 = load_paired_data()

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(10.5, 3.75),
        gridspec_kw={"width_ratios": [1.0, 0.92, 1.18]},
        layout="constrained",
    )

    plot_rq_pair(
        axes[0],
        p_v3,
        p_v4,
        model_b="Standard U-Net",
        title="(a) RQ1: DarkIR-Edge − Std. U-Net",
        show_ylabels=True,
    )
    plot_rq_pair(
        axes[1],
        p_v3,
        p_v4,
        model_b="DarkIR-Edge (no FFT)",
        title="(b) RQ2: DarkIR-Edge − no-FFT",
        show_ylabels=False,
    )
    plot_rq3_v4_v3(axes[2], p_v34)
    return fig


if __name__ == "__main__":
    figure = build_figure()
    save_svg_and_png(figure, "fig3_statistical_forest_ci", dpi=300)
