"""Shared paths, Okabe-Ito colorblind-safe styles, and SVG+PNG export helpers
for the CS2203 LLIE CVPR-style Overleaf paper figures.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPTS_DIR.parent
FIG_DIR = PAPER_DIR / "figures"
REPO_ROOT = PAPER_DIR.parent.parent

V3_LATEST = (
    REPO_ROOT
    / "colab-results"
    / "llie_project_v3-20261102"
    / "llie_project_v3"
    / "results_latest"
)
V4_RESULTS = (
    REPO_ROOT
    / "colab-results"
    / "llie_project_v4-20261104"
    / "llie_project_v4"
    / "experiments"
    / "v4"
    / "results"
)
V4_LATEST = (
    REPO_ROOT
    / "colab-results"
    / "llie_project_v4-20261104"
    / "llie_project_v4"
    / "results_latest"
)

# Okabe-Ito high-contrast palette on white (WCAG >= 3:1 graphical contrast)
COLORS = {
    "blue": "#0072B2",       # DarkIR-Edge (ours)
    "green": "#009E73",      # DarkIR-Edge (no-FFT)
    "vermillion": "#D55E00", # Standard U-Net
    "purple": "#CC79A7",     # GatedSkip / DarkIR-m / accent
    "black": "#1A1A1A",      # Primary ink
    "gray": "#555555",       # Secondary ink / annotations
    "light_gray": "#D9DDE2", # Subtle rules / borders
    # High-contrast pale card fills for schematics (black text contrast > 12:1)
    "fill_blue": "#EBF4FA",
    "fill_green": "#E7F6F1",
    "fill_vermillion": "#FDF0E7",
    "fill_purple": "#F8EEF4",
    "fill_neutral": "#F4F6F8",
    "fill_warn": "#FDECE8",
}

MODEL_STYLE = {
    "DarkIR-Edge (ours)": {
        "short": "DarkIR-Edge",
        "color": COLORS["blue"],
        "marker": "o",
        "ls": "-",
        "hatch": "",
    },
    "DarkIR-Edge (no FFT)": {
        "short": "DarkIR-Edge (no-FFT)",
        "color": COLORS["green"],
        "marker": "^",
        "ls": "--",
        "hatch": "///",
    },
    "Standard U-Net": {
        "short": "Standard U-Net",
        "color": COLORS["vermillion"],
        "marker": "s",
        "ls": "-.",
        "hatch": "...",
    },
    "DarkIR-m (CVPR'25)": {
        "short": "DarkIR-m (ref)",
        "color": COLORS["purple"],
        "marker": "D",
        "ls": ":",
        "hatch": "xxx",
    },
}


def apply_pub_style() -> None:
    """Apply clean publication Matplotlib defaults for vector SVG + 300 DPI PNG."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "dejavusans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.6,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CCCCCC",
            "legend.framealpha": 0.95,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E2E6EA",
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.transparent": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def save_svg_and_png(fig: plt.Figure, stem: str, dpi: int = 300) -> tuple[Path, Path]:
    """Export both vector SVG master and high-resolution PNG for Overleaf."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = FIG_DIR / f"{stem}.svg"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(svg_path, format="svg", facecolor="#FFFFFF", transparent=False)
    fig.savefig(png_path, format="png", dpi=dpi, facecolor="#FFFFFF", transparent=False)
    plt.close(fig)
    print(f"[OK] Saved {svg_path.name} and {png_path.name} ({dpi} DPI)")
    return svg_path, png_path
