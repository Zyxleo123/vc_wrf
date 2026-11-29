"""Slide figures, drawn from saved tables only (no model, no panel, no cells), sized to their slot on a
10 x 5.625 in slide so a point in the figure is a point on the slide.

  dose_gain_{baselines,ours}.png   dose gain per validation drug; the motivation version has no "Ours"
  dose_case_{baselines,ours}.png   the median case drug (Givinostat) across its 4 doses
  embedding_heldout.png            per test condition: all-gene error of the embedding's direct mean
                                   prediction against adjacent-dose interpolation
  gvm_schematic.png                what grouped velocity matching adds to flow matching (a sketch, no data)

Inputs: results/interp/figures/dose/{gain_by_drug,gain_median,curves}.csv, gain_cases.json, and
results/interp/teacher/mean_check/per_condition.csv.

usage: python -m sciplex_slides.figures --out results/slides/fig
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .style import METHOD, REPO, hexc, setup_mpl

# Figures already drawn for the report (vc_11781/fig); reused verbatim on the slides. Source paths are
# relative to the interp root (results/interp). Copied, not redrawn, so a slide matches the report byte for byte.
REPORT_FIGS = {
    "test_mmd2_bars.png": "figures/z70_lr3e4_mv10_t_test/report/bars_mmd2.png",
    "mean_response_hist.png": "teacher/mean_check/mean_response_histogram_examples_test.png",
    "pc1_hist_cudc907.png": "figures/z70_lr3e4_mv10_t_test/report/conditions/hist_A549_CUDC_907_100.png",
    "pc1_hist_pracinostat.png": "figures/z70_lr3e4_mv10_t_test/report/conditions/hist_A549_Pracinostat_SB939_100.png",
}


def copy_report_figures(root: Path, out: Path) -> None:
    for name, rel in REPORT_FIGS.items():
        src = root / rel
        if not src.exists():
            raise SystemExit(f"missing report figure {src} (run the interp report figures first)")
        shutil.copyfile(src, out / name)
        print(f"copied {src} -> {out / name}", flush=True)

DPI = 250
ARM = "z70_lr3e4_mv10_t"  # Ours in the dose sweep
DOSE_MODEL = {"ours": ARM, "cellflow": "base", "chemcpa": "gauss_v1", "replicate": "oracle"}
DOSES = (10.0, 100.0, 1000.0, 10000.0)


def dose_text(nM: float) -> str:
    return f"{nM / 1000:g} µM" if nM >= 1000 else f"{nM:g} nM"


def color(k: str) -> str:
    return hexc(METHOD[k][1])


def save(plt, fig, path: Path) -> None:
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"wrote {path}", flush=True)


def dose_gain(plt, dose_dir: Path, out: Path, with_ours: bool) -> None:
    table = pd.read_csv(dose_dir / "gain_by_drug.csv")
    gain = table[(table.axis == "effect") & (table.seed == -1)].pivot(index="drug", columns="model", values="gain")
    median = pd.read_csv(dose_dir / "gain_median.csv").set_index(["axis", "model"])
    case = json.loads((dose_dir / "gain_cases.json").read_text())["median"]
    order = ["replicate", "ours", "cellflow", "chemcpa"] if with_ours else ["replicate", "cellflow", "chemcpa"]
    labels = {"replicate": "Replicate well", "ours": "Ours", "cellflow": "CellFlow", "chemcpa": "chemCPA"}
    fig, ax = plt.subplots(figsize=(4.6, 2.85))
    fig.subplots_adjust(left=0.25, right=0.86, top=0.86, bottom=0.2)
    y = {k: len(order) - 1 - i for i, k in enumerate(order)}
    offset = dict(zip(gain.index, np.linspace(-0.2, 0.2, len(gain))))
    ax.axvline(0, color="#9a9890", lw=1.0, zorder=1)
    ax.axvline(1, color="#52514e", lw=1.0, ls=(0, (3, 2)), zorder=1)
    for k in order:
        m = DOSE_MODEL[k]
        ax.scatter(gain[m], [y[k] + offset[d] for d in gain.index], s=26, color=color(k), alpha=0.55, linewidths=0, zorder=3)
        ax.scatter([gain.loc[case, m]], [y[k] + offset[case]], s=60, facecolors="none", edgecolors="#111111",
                   linewidths=1.0, zorder=4)
        v = median.loc[("effect", m), "gain"]
        ax.plot([v, v], [y[k] - 0.32, y[k] + 0.32], color=color(k), lw=3.4, solid_capstyle="round", zorder=5)
        ax.text(1.02, y[k], f"{v:.2f}", transform=ax.get_yaxis_transform(), va="center", fontsize=11.5,
                fontweight="bold" if k == "ours" else "normal")
    ax.set_yticks(list(y.values()), [labels[k] for k in y], fontsize=11)
    if with_ours:
        ax.get_yticklabels()[order.index("ours")].set_fontweight("bold")
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlim(-0.12, 1.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Dose gain  (0: ignores dose, 1: full response)")
    ax.set_title("Dose gain, 9 validation drugs (bar: median)", loc="left", fontsize=11, fontweight="bold", pad=8)
    save(plt, fig, out / f"dose_gain_{'ours' if with_ours else 'baselines'}.png")


def dose_case(plt, dose_dir: Path, out: Path, with_ours: bool) -> None:
    curves = pd.read_csv(dose_dir / "curves.csv")
    table = pd.read_csv(dose_dir / "gain_by_drug.csv")
    gain = table[(table.axis == "effect") & (table.seed == -1)].pivot(index="drug", columns="model", values="gain")
    drug = json.loads((dose_dir / "gain_cases.json").read_text())["median"]
    drawn = ["ours", "cellflow", "chemcpa"] if with_ours else ["cellflow", "chemcpa"]
    fig, ax = plt.subplots(figsize=(4.5, 2.85))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.86, bottom=0.2)
    ax.axhline(0, color="#9a9890", lw=1.0, zorder=1)
    for k in reversed(drawn):
        part = curves[(curves.model == DOSE_MODEL[k]) & (curves.drug == drug)]
        by = part.groupby("dose").effect
        ax.fill_between(by.min().index, by.min(), by.max(), color=color(k), alpha=0.14, linewidths=0)
        ax.plot(by.mean().index, by.mean(), color=color(k), lw=2.6 if k == "ours" else 1.9, zorder=4 if k == "ours" else 3,
                label=f"{METHOD[k][0]} (gain {gain.loc[drug, DOSE_MODEL[k]]:.2f})")
    r = curves[(curves.model == "measured") & (curves.drug == drug)].sort_values("dose")
    ax.plot(r.dose, r.effect, color="#111111", lw=1.5, zorder=5, label="Measured")
    seen = r[~r.unseen]
    ax.scatter(seen.dose, seen.effect, s=30, color="#111111", zorder=6)
    ax.scatter(r[r.unseen].dose, r[r.unseen].effect, s=42, color="white", edgecolors="#111111", linewidths=1.6, zorder=6)
    ax.set_xscale("log")
    ax.set_xticks(list(DOSES), [dose_text(t) for t in DOSES])
    ax.minorticks_off()
    ax.set_ylabel("Mean effect on top-50 genes")
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index("Measured")] + [i for i, t in enumerate(labels) if t != "Measured"][::-1]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left", handlelength=1.6, fontsize=10)
    ax.set_title(f"{drug.split(' (')[0]} (median drug; open circle: held-out dose)", loc="left", fontsize=11,
                 fontweight="bold", pad=8)
    save(plt, fig, out / f"dose_case_{'ours' if with_ours else 'baselines'}.png")


def embedding_heldout(plt, mean_dir: Path, out: Path) -> None:
    d = pd.read_csv(mean_dir / "per_condition.csv")
    d = d[d.split == "test"].pivot(index="condition", columns="method", values="rmse_mean_all")
    x, y = d["adjacent"].to_numpy(), d["embedding20"].to_numpy()
    better = int((y < x).sum())
    fig, ax = plt.subplots(figsize=(4.5, 3.55))
    fig.subplots_adjust(left=0.17, right=0.96, top=0.88, bottom=0.16)
    hi = max(x.max(), y.max()) * 1.08
    ax.fill_between([0, hi], [0, 0], [0, hi], color=color("ours"), alpha=0.07, linewidths=0, zorder=0)
    ax.plot([0, hi], [0, hi], color="#9a9890", lw=1.0, zorder=1)
    ax.scatter(x, y, s=38, color=color("ours"), edgecolors="white", linewidths=0.8, zorder=3)
    ax.text(0.96, 0.05, f"embedding better\n{better} of {len(x)} conditions", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=10.5, color=color("ours"), fontweight="bold")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Adjacent-dose interpolation")
    ax.set_ylabel("Embedding, read out as a mean")
    ax.set_title("All-gene error of the predicted mean, 17 test conditions", loc="left", fontsize=11, fontweight="bold",
                 pad=8)
    save(plt, fig, out / "embedding_heldout.png")


def gvm_schematic(plt, out: Path) -> None:
    """Cells of one condition with noisy per-cell target arrows; grouped matching fits their average."""
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.8)
    ax.axis("off")
    # Hand-placed cells (offsets from the cluster centre) and their noisy target arrows u_i.
    pts = np.array([(-0.9, -0.1), (-0.3, 0.8), (0.2, -0.5), (0.6, 0.4), (-0.5, -0.8), (0.8, -0.1)])
    arrows = np.array([(1.6, 1.4), (0.7, 1.5), (1.9, -0.2), (1.3, 0.4), (1.2, 1.6), (0.6, 0.9)])
    grey = "#8f8d86"
    red, blue = "#CC0000", color("ours")

    def arrow(x0, y0, dx, dy, c, lw, alpha=1.0, z=3):
        ax.annotate("", xy=(x0 + dx, y0 + dy), xytext=(x0, y0), zorder=z,
                    arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.45", lw=lw, color=c, alpha=alpha,
                                    shrinkA=0, shrinkB=0))

    cy = 2.75
    for cx, faint in ((2.0, False), (6.9, True)):
        for p, a in zip(pts, arrows):
            arrow(cx + p[0], cy + p[1], a[0], a[1], grey, 1.4, alpha=0.3 if faint else 0.95)
        ax.scatter(cx + pts[:, 0], cy + pts[:, 1], s=34, color="#333333", zorder=4)
    ax.text(2.3, 6.35, "Per cell: fit each arrow", ha="center", fontsize=11, fontweight="bold")
    ax.text(2.3, 0.35, "targets $u_i$: mostly\ncell-to-cell noise", ha="center", fontsize=10, color="#444444")
    ax.text(7.4, 6.35, "Grouped: match the average", ha="center", fontsize=11, fontweight="bold")
    ax.annotate("", xy=(5.05, cy + 0.2), xytext=(4.15, cy + 0.2),
                arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.5", lw=1.6, color="#333333"))
    c0 = np.array([6.9, cy]) + pts.mean(0)
    target = arrows.mean(0) * 1.6
    rot = np.array([[np.cos(0.4), np.sin(0.4)], [-np.sin(0.4), np.cos(0.4)]])
    pred = target @ rot * 0.85
    arrow(c0[0], c0[1], *target, red, 3.2, z=6)
    arrow(c0[0], c0[1], *pred, blue, 3.2, z=6)
    tip_t, tip_p = c0 + target, c0 + pred
    ax.plot([tip_t[0], tip_p[0]], [tip_t[1], tip_p[1]], color="#111111", lw=1.2, ls=(0, (2, 1.5)), zorder=5)
    top = max(tip_t[1], tip_p[1])
    ax.text(min((tip_t[0] + tip_p[0]) / 2, 8.3), top + 0.3, r"gap $\bar r_c$, weight 10", fontsize=10, va="bottom",
            ha="center")
    ax.text(7.4, 0.95, "average target  ≈  $\\mu_c-\\mu_0$", ha="center", fontsize=10, color=red, fontweight="bold")
    ax.text(7.4, 0.35, "average prediction", ha="center", fontsize=10, color=blue, fontweight="bold")
    save(plt, fig, out / "gvm_schematic.png")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(REPO / "results" / "slides" / "fig"))
    p.add_argument("--interp-root", default=str(REPO / "results" / "interp"))
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(a.interp_root)
    plt = setup_mpl()
    dose_dir = root / "figures" / "dose"
    for with_ours in (False, True):
        dose_gain(plt, dose_dir, out, with_ours)
        dose_case(plt, dose_dir, out, with_ours)
    embedding_heldout(plt, root / "teacher" / "mean_check", out)
    gvm_schematic(plt, out)
    copy_report_figures(root, out)


if __name__ == "__main__":
    main()
