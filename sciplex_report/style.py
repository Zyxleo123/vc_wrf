"""Paper-size look for the report figures: the poster's journal style (Arial-metric sans, black axes with
outward ticks, no grid, no titles, the same method colours) at print size. Figures are drawn at the width
they take in the report (text width 6.5 in, letter paper with 1 in margins) with 8 pt text, so nothing is
rescaled by LaTeX. Every figure is written as vector PDF and as 300-dpi PNG.
"""
from __future__ import annotations

from sciplex_poster.style import (CELLFLOW, CHEMCPA, DOLORIS, DOSE_RAMP, FONT_DIR, FONT_FILES, MEASURED,  # noqa: F401
                                  MEASURED_FILL, METHOD, OURS, REFERENCE, REPO)

TEXT_W = 6.5   # in
BASE = 8       # pt
SMALL = 7
INK = "#000000"
NOTE = "#4A4A4A"


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    family = "DejaVu Sans"
    if all((FONT_DIR / f).exists() for f in FONT_FILES):
        for f in FONT_FILES:
            font_manager.fontManager.addfont(str(FONT_DIR / f))
        family = "Liberation Sans"
    else:
        print(f"warning: Liberation Sans not found in {FONT_DIR}; falling back to {family}", flush=True)
    plt.rcParams.update({
        "font.family": family, "font.size": BASE, "mathtext.fontset": "cm",
        "axes.labelsize": BASE, "axes.titlesize": BASE, "xtick.labelsize": SMALL, "ytick.labelsize": SMALL,
        "legend.fontsize": SMALL, "legend.frameon": False, "legend.handletextpad": 0.5,
        "legend.borderaxespad": 0.2, "legend.columnspacing": 1.2, "legend.labelspacing": 0.3,
        "axes.linewidth": 0.6, "axes.edgecolor": "black", "axes.labelcolor": "black", "text.color": "black",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "axes.axisbelow": True,
        "axes.labelpad": 3,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.minor.width": 0.5, "ytick.minor.width": 0.5, "xtick.color": "black", "ytick.color": "black",
        "xtick.major.pad": 2, "ytick.major.pad": 2,
        "lines.linewidth": 1.2, "lines.markersize": 4, "errorbar.capsize": 0, "hatch.linewidth": 0.5,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    return plt


def panel_label(fig, x: float, y: float, letter: str) -> None:
    """Bold lower-case panel letter at a figure-fraction position (journal convention)."""
    fig.text(x, y, letter, fontsize=BASE + 2, fontweight="bold", ha="left", va="top")
