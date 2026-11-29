"""Shared look of the deck: the class deck's style (white page, red titles, Arial, black body text).

Colours of methods follow the report figures (sciplex_interp.cellflow_figures.COLORS) so a method keeps
its colour from the report to the slides. Fonts: Liberation Sans, metric-compatible with Arial, so text
measured here (figures, preview) has the width PowerPoint gives Arial.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FONT_DIR = Path(os.environ.get("FONT_DIR", "/zfsauton/scratch/yixiz/envs/fonts/liberation"))
FONT_FILES = {(False, False): "LiberationSans-Regular.ttf", (True, False): "LiberationSans-Bold.ttf",
              (False, True): "LiberationSans-Italic.ttf", (True, True): "LiberationSans-BoldItalic.ttf"}

# Slide colours (hex without '#', as python-pptx takes them).
RED = "CC0000"        # titles and emphasis, as in the class deck
DARK_RED = "990000"   # small section labels
INK = "000000"
GREY = "666666"       # notes and caveats
LIGHT = "F2F2F2"      # box and table-header fill
RULE = "D9D9D9"

# Method colours (report palette) and labels.
METHOD = {
    "ours": ("Ours", "2A78D6"),
    "adjacent": ("Adjacent-dose mixture", "EDA100"),
    "cellflow": ("CellFlow", "EB6834"),
    "chemcpa": ("chemCPA", "1BAF7A"),
    "doloris": ("DOLORIS", "8E44AD"),
    "replicate": ("Replicate well", "52514E"),
    "matched": ("Same training, no additions", "9AA0A6"),
}


def hexc(h: str) -> str:
    return "#" + h


def font_path(bold: bool = False, italic: bool = False) -> Path:
    return FONT_DIR / FONT_FILES[(bool(bold), bool(italic))]


def setup_mpl():
    """matplotlib with Liberation Sans, white background and the report's quiet axes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in FONT_FILES.values():
        p = FONT_DIR / f
        if not p.exists():
            raise SystemExit(f"missing font {p}: set FONT_DIR to a folder with the Liberation Sans files")
        font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({
        "font.family": "Liberation Sans", "font.size": 11, "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold",
        "mathtext.cal": "Liberation Sans:italic", "mathtext.sf": "Liberation Sans", "mathtext.tt": "Liberation Sans",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8, "axes.labelcolor": "#333333", "axes.labelsize": 11,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e6e5df", "grid.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False, "xtick.color": "#333333", "ytick.color": "#333333",
        "xtick.labelsize": 10.5, "ytick.labelsize": 10.5, "xtick.major.size": 0, "ytick.major.size": 0,
        "text.color": "#111111", "legend.frameon": False, "legend.fontsize": 10,
    })
    return plt
