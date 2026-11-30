"""Journal-style look for the poster figures: Arial-metric sans, black axes with outward ticks, no grid,
no figure titles, and the Okabe-Ito colour-blind-safe palette (Okabe & Ito 2008; Wong, Nat. Methods 2011).

Sizes are for print: each figure is drawn at roughly the size it takes on an A0/48-inch poster column, so
the 20 pt text stays readable from about 2 m. Every figure is written as vector PDF and as 300-dpi PNG.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FONT_DIR = Path(os.environ.get("FONT_DIR", "/zfsauton/scratch/yixiz/envs/fonts/liberation"))
FONT_FILES = ["LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationSans-Italic.ttf",
              "LiberationSans-BoldItalic.ttf"]

# CMU brand colours (Carnegie Red for Ours) with colour-blind-safe pairs; references are neutral grey/black.
OURS = "#C41230"       # deep red (no orange on the poster)
CELLFLOW = "#043673"   # CMU Blue Thread (dark blue)
CHEMCPA = "#008F91"    # CMU Teal Thread (no red/green pair with Ours)
DOLORIS = "#CC79A7"    # reddish purple
REFERENCE = "#8C8C8C"  # adjacent-dose mixture / replicate wells (references, not generators)
MEASURED = "#000000"
MEASURED_FILL = "#D9D9D9"
DOSE_RAMP = ["#C6DBEF", "#6BAED6", "#2171B5", "#08306B"]  # ColorBrewer Blues, one hue light -> dark

METHOD = {
    "ours": ("Ours", OURS, "o"),
    "cellflow": ("CellFlow", CELLFLOW, "s"),
    "chemcpa": ("chemCPA", CHEMCPA, "^"),
    "doloris": ("DOLORIS", DOLORIS, "D"),
    "adjacent": ("Adjacent-dose mixture", REFERENCE, "v"),
    "replicate": ("Replicate wells", REFERENCE, "o"),
}

BASE = 24  # pt (poster: figures print near natural size)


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
        "font.family": family, "font.size": BASE, "mathtext.fontset": "custom",
        "mathtext.rm": family, "mathtext.it": f"{family}:italic", "mathtext.bf": f"{family}:bold",
        "axes.labelsize": BASE, "axes.titlesize": BASE, "xtick.labelsize": BASE - 2, "ytick.labelsize": BASE - 2,
        "legend.fontsize": BASE - 2, "legend.frameon": False, "legend.handletextpad": 0.5,
        "legend.borderaxespad": 0.2, "legend.columnspacing": 1.2,
        "axes.linewidth": 1.5, "axes.edgecolor": "black", "axes.labelcolor": "black", "text.color": "black",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "axes.axisbelow": True,
        "axes.labelpad": 8,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 7, "ytick.major.size": 7,
        "xtick.major.width": 1.5, "ytick.major.width": 1.5, "xtick.minor.size": 4, "ytick.minor.size": 4,
        "xtick.minor.width": 1.0, "ytick.minor.width": 1.0, "xtick.color": "black", "ytick.color": "black",
        "lines.linewidth": 2.5, "lines.markersize": 10, "errorbar.capsize": 0,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    return plt
