"""Report figures at print size, drawn from saved tables and arrays only (no model). Raw metric values
throughout; no ratio against a reference.

  fig1_teaser      a: pilot result, existing generators against the adjacent-dose mixture on three raw
                      metrics (sci-Plex 3 held-out doses); b: the method end to end, with its equations
  fig2_embedding   a: training mean shifts = embedding matrix x response directions; b: predicted and
                      measured gene mean shifts at two held-out doses (case study)
  fig3_dose        a: dose gain per validation drug; b: dose response of the median-case drug
  fig4_cases       a: CUDC-907 at held-out 100 nM; b: Tanespimycin 10 uM in K562 (unseen drug)

Inputs: results/doloris/scores/test.jsonl, results/interp/figures/dose/, results/poster/data/
(python -m sciplex_poster.collect; python -m sciplex_poster.method collect | collect_mean).

usage: python -m sciplex_report.figures [--out vc_11781/fig] [--only fig1_teaser ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sciplex_poster.figures import dose_text, short_drug
from .style import (BASE, INK, MEASURED, MEASURED_FILL, METHOD, NOTE, OURS, REFERENCE, REPO, SMALL, TEXT_W,
                    panel_label, setup_mpl)

ARM = "z70_lr3e4_mv10_t"
DOSE_MODEL = {"ours": ARM, "cellflow": "base", "chemcpa": "gauss_v1", "replicate": "oracle"}
N_BOOT = 4000
PNG_DPI = 300


def save(plt, fig, out: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=PNG_DPI)
    plt.close(fig)
    print(f"wrote {out / name}.{{pdf,png}}", flush=True)


def boot_mean(v: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), (N_BOOT, len(v)))
    lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


# ---- figure 1: pilot result and method ---------------------------------------------------------------
PILOT = [("mmd2", "MMD$^2$"), ("rmse_all", "RMSE\nall genes"), ("rmse_de20", "RMSE\ntop-20 DE")]
PILOT_ROWS = [("adjacent", "Adjacent-dose\nmixture\n(learning-free)", REFERENCE, "v"), ("cellflow", "CellFlow", METHOD["cellflow"][1], "s"),
              ("chemcpa", "chemCPA", METHOD["chemcpa"][1], "^"), ("doloris_v1_bestval", "DOLORIS", METHOD["doloris"][1], "D")]
TEASER_H = 3.45  # in
HEAD_Y = TEASER_H - 0.07   # top of the column headings


def frac(x_in: float, y_in: float) -> tuple[float, float]:
    return x_in / TEXT_W, y_in / TEASER_H


def nice_tick(hi: float) -> float:
    """Largest of 1, 2, 3, 5 x 10^k that does not exceed hi."""
    k = 10.0 ** np.floor(np.log10(hi))
    return float(max(m * k for m in (1, 2, 3, 5) if m * k <= hi))


def draw_pilot(fig, scores: Path) -> None:
    """Three raw metrics side by side; rows are methods, mark = mean over the 17 test conditions, bar = 95% CI."""
    df = pd.read_json(scores, lines=True)
    per = df.groupby(["method", "condition"])[[m for m, _ in PILOT]].mean()
    left, aw, gap, bottom, top = 0.86, 0.48, 0.09, 0.80, 2.80
    for j, (metric, title) in enumerate(PILOT):
        x, y = frac(left + j * (aw + gap), bottom)
        ax = fig.add_axes([x, y, aw / TEXT_W, (top - bottom) / TEASER_H])
        hi = 0.0
        for i, (key, label, color, marker) in enumerate(PILOT_ROWS):
            mean, lo, up = boot_mean(per.loc[key][metric].to_numpy())
            yy = len(PILOT_ROWS) - 1 - i
            if key == "adjacent":
                ax.axvline(mean, color=REFERENCE, lw=0.7, ls=(0, (3, 2)), zorder=1)
                base = mean
            ax.plot([lo, up], [yy, yy], color=color, lw=1.3, solid_capstyle="butt", zorder=2)
            ax.scatter([mean], [yy], s=26, marker=marker, color=color, edgecolors="white", linewidths=0.5, zorder=3)
            hi = max(hi, up)
        ax.set_ylim(-0.6, len(PILOT_ROWS) - 0.4)
        ax.set_xlim(0, hi * 1.08)
        ax.axvspan(base, hi * 1.08, color="#F2F2F2", lw=0, zorder=0)   # higher error than the learning-free mixture
        t = nice_tick(hi * 1.08)
        ax.set_xticks([0, t], ["0", f"{t:g}"], fontsize=SMALL - 0.5)
        ax.set_xticks([t / 2], minor=True)
        ax.set_title(title, fontsize=SMALL, pad=3, linespacing=1.0)
        if j == 0:
            ax.set_yticks(range(len(PILOT_ROWS)), [r[1] for r in PILOT_ROWS][::-1], fontsize=SMALL)
        else:
            ax.set_yticks([])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    xm = left + 1.5 * aw + gap
    fig.text(*frac(xm, 0.47), "Error on held-out doses (lower is better)", ha="center", va="center", fontsize=SMALL)
    fig.text(*frac(xm, 0.20), "Every generator has a higher error than\nthe learning-free mixture on all three metrics",
             ha="center", va="center", fontsize=SMALL, color=OURS, linespacing=1.1)


def pieces(fig, x_in: float, y_in: float, parts: list[tuple[str, str]], size: float, gap_in: float = 0.025) -> None:
    """One baseline of math segments in different colours, centred on x_in (mathtext cannot colour part of a formula)."""
    r = fig.canvas.get_renderer()
    widths = []
    for s, _ in parts:
        t = fig.text(0, 0, s, fontsize=size)
        widths.append(t.get_window_extent(r).width / fig.dpi)
        t.remove()
    x = x_in - (sum(widths) + gap_in * (len(parts) - 1)) / 2
    spans = []
    for (s, col), wd in zip(parts, widths):
        fig.text(*frac(x, y_in), s, ha="left", va="baseline", fontsize=size, color=col)
        spans.append((x, wd))
        x += wd + gap_in
    return spans


def draw_method(plt, fig, data: Path) -> None:
    """The method in three steps, left to right: condition response embedding, conditional flow, training loss."""
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import FancyArrowPatch
    z = np.load(data / "method.npz")
    C = OURS
    eq = BASE + 2
    cell_arrow = dict(arrowstyle="-|>,head_width=0.12,head_length=0.28", lw=0.45, color="#4D4D4D", alpha=0.9)
    n_pairs = 10   # the same cell pairs are drawn in the flow and in the grouped term
    c1, c2, c3 = (2.72, 4.10), (4.10, 5.24), (5.24, 6.48)
    mid = lambda c: (c[0] + c[1]) / 2

    def text(x, y, s, **kw):
        kw.setdefault("fontsize", SMALL); kw.setdefault("ha", "center"); kw.setdefault("va", "center")
        return fig.text(*frac(x, y), s, **kw)

    def arrow(xa, ya, xb, yb, color=INK, lw=0.9, scale=7, rad=0.0, conn=None):
        fig.add_artist(FancyArrowPatch(frac(xa, ya), frac(xb, yb), transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=scale, lw=lw, color=color, shrinkA=0, shrinkB=0,
                                       connectionstyle=conn or f"arc3,rad={rad}"))

    def axes(x0, y0, x1, y1):
        fx, fy = frac(x0, y0)
        ax = fig.add_axes([fx, fy, (x1 - x0) / TEXT_W, (y1 - y0) / TEASER_H])
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        return ax

    for c, head in ((c1, "Condition response\nembedding"), (c2, "Conditional\nflow"), (c3, "Grouped velocity\nmatching")):
        text(mid(c), HEAD_Y, head, va="top", fontsize=BASE, fontweight="bold", linespacing=1.05)

    # 1: condition response embedding ------------------------------------------------------------
    cx = mid(c1)
    cmap = "RdBu_r"
    lim = lambda a: np.percentile(np.abs(a), 98)
    delta, coef, basis = z["delta"], z["coef"], z["basis"]

    def heat(x0, y0, x1, y1, a, edge="#595959", vmax=None):
        ax_ = axes(x0, y0, x1, y1)
        m = lim(a) if vmax is None else vmax
        ax_.imshow(a, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0, -m, m), interpolation="nearest")
        for sp in ax_.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.5); sp.set_edgecolor(edge)
        return ax_

    # seen drugs: the training mean shifts factor into top-k coordinates; f_phi is fitted to the rows
    small = SMALL - 1
    text(c1[0] + 0.02, 2.95, "seen drug: fit the top-$k$ factors of the", ha="left", fontsize=small, color=NOTE, style="italic")
    text(c1[0] + 0.02, 2.83, "training mean-shift matrix", ha="left", fontsize=small, color=NOTE, style="italic")
    fy0, fy1 = 2.30, 2.70
    xd0, xd1 = c1[0] + 0.04, c1[0] + 0.50
    xz0, xz1 = xd1 + 0.17, xd1 + 0.31
    xv0, xv1 = xz1 + 0.13, c1[1] - 0.02
    heat(xd0, fy0, xd1, fy1, delta)
    text((xd1 + xz0) / 2, (fy0 + fy1) / 2, r"$\approx$", fontsize=BASE + 1)
    axz = heat(xz0, fy0, xz1, fy1, coef)
    i_row = int(np.argmax(np.abs(coef).sum(1)))
    from matplotlib.patches import Rectangle
    axz.add_patch(Rectangle((-0.5, i_row - 1.5), coef.shape[1], 3, fill=False, lw=0.9, edgecolor=C, clip_on=False))
    text((xz1 + xv0) / 2, (fy0 + fy1) / 2, r"$\times$", fontsize=BASE)
    vh = (fy1 - fy0) * coef.shape[1] / coef.shape[0]
    heat(xv0, (fy0 + fy1 - vh) / 2, xv1, (fy0 + fy1 + vh) / 2, basis)
    text((xd0 + xd1) / 2, fy0 - 0.03, "$\\Delta$: training\nmean shifts", va="top", fontsize=small - 0.5, linespacing=1.0)
    text((xz0 + xz1) / 2, fy0 - 0.03, r"rows $z_c$", va="top", fontsize=small - 0.5, color=C)
    text((xv0 + xv1) / 2, (fy0 + fy1 + vh) / 2 + 0.04, "top-$k$ $V$", va="bottom", fontsize=small - 0.5)
    text(cx, 1.98, r"$z_c = f_\varphi(e_d, \log s) \approx V(\mu_c - \mu_0)$", fontsize=eq - 2, color=C)

    # unseen drugs: a similarity-weighted pool of seen drugs at the same dose, combined with a ridge regression (Eq. 5)
    text(c1[0] + 0.02, 1.84, "unseen drug: pool seen drugs at dose $s$", ha="left", fontsize=small, color=NOTE, style="italic")
    text(c1[0] + 0.02, 1.72, "by similarity, plus a ridge fit on $\\phi(d)$", ha="left", fontsize=small, color=NOTE, style="italic")
    rows = [int(r) for r in np.argsort(-np.abs(coef).sum(1))[[2, 6, 12]]]
    w = np.array([0.6, 0.3, 0.1])
    vmax = lim(coef)
    bx0, bx1, bh = c1[0] + 0.30, c1[0] + 0.74, 0.07
    ys = [1.52, 1.40, 1.28]
    for yy, r, wi, lab in zip(ys, rows, w, ("1", "2", "3")):
        heat(bx0, yy, bx1, yy + bh, coef[r][None, :], vmax=vmax)
        text(bx0 - 0.03, yy + bh / 2, f"$w_{lab}{{=}}{wi:g}$", ha="right", fontsize=small - 0.5)
    text(bx1 + 0.04, ys[1] + bh / 2, r"$\Sigma$", ha="left", fontsize=BASE)
    arrow(bx1 + 0.15, ys[1] + bh / 2, bx1 + 0.24, ys[1] + bh / 2, lw=0.7, scale=5)
    pooled = (w[:, None] * coef[rows]).sum(0)[None, :]
    heat(bx1 + 0.26, ys[1], c1[1] - 0.02, ys[1] + bh, pooled, edge=C, vmax=vmax * 0.6)
    text(bx0 - 0.02, ys[2] - 0.035, r"$z_{d',s}$ of seen drugs $d'$", ha="left", va="top", fontsize=small - 0.5)
    text((bx1 + 0.26 + c1[1] - 0.02) / 2, ys[1] + bh + 0.025, r"$z^{\mathrm{sim}}$", va="bottom", fontsize=small - 0.5, color=C)
    text(cx, 1.03, r"$z_c = g\,(\beta\, z^{\mathrm{sim}} + (1-\beta)\, z^{\mathrm{ridge}})$", fontsize=eq - 2.5, color=C)

    # the embedding of either kind enters the velocity field
    sx0, sx1, sy0, sy1 = c1[0] + 0.24, c1[1] - 0.24, 0.62, 0.71
    arrow(cx, 0.90, cx, sy1 + 0.03)
    row = coef[i_row][None, :]
    heat(sx0, sy0, sx1, sy1, row, edge=C, vmax=vmax)
    text(cx, sy0 - 0.04, r"$z_c \in \mathbb{R}^k$", va="top", fontsize=eq - 1, color=C)

    # 2: conditional flow ------------------------------------------------------------------------
    cx2 = mid(c2)
    ax = axes(c2[0] + 0.16, 1.20, c2[1] - 0.08, 2.78)
    ax.scatter(z["Zc"][:, 0], z["Zc"][:, 1], s=1.6, color="#B5B5B5", lw=0, zorder=1, rasterized=True)
    ax.scatter(z["Zt"][:, 0], z["Zt"][:, 1], s=2.2, color=MEASURED, lw=0, zorder=2, rasterized=True)
    for p0, p1 in list(zip(z["p0"], z["p1"]))[:n_pairs]:
        ax.annotate("", xy=p1, xytext=p0, zorder=3, arrowprops=dict(**cell_arrow, shrinkA=0, shrinkB=0.5))
    xc, xt = np.median(z["Zc"][:, 0]), np.median(z["Zt"][:, 0])
    for xv, lab, col in ((xc, "control\ncells $x_0$", "#6E6E6E"), (xt, "generated\ncells", MEASURED)):
        ax.text(xv, -0.02, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=SMALL - 0.5,
                color=col, linespacing=1.0, clip_on=False)
    spans = pieces(fig, cx2, 0.19, [(r"$\dot{x}_t = v_\theta(t, x_t, c,$", INK), (r"$z_c$", C), (r"$)$", INK)], eq - 1.5, gap_in=0.015)
    zx = spans[1][0] + spans[1][1] / 2
    text(cx2, 0.86, "target = straight-path velocity", fontsize=SMALL - 0.5, color=NOTE)
    # z_c enters the velocity field: across, then straight down onto z_c in the equation
    arrow(sx1 + 0.03, (sy0 + sy1) / 2, zx, 0.32, color=C, lw=1.1, conn="angle,angleA=0,angleB=90,rad=6")

    # 3: training loss ---------------------------------------------------------------------------
    cx3 = mid(c3)
    ax = axes(c3[0] + 0.20, 1.55, c3[1] - 0.04, 2.78)
    u = (z["p1"] - z["p0"])[:n_pairs]
    for v in u:
        ax.annotate("", xy=v, xytext=(0, 0), zorder=2, arrowprops=dict(**cell_arrow, shrinkA=0, shrinkB=0.5))
    um = u.mean(0)
    ax.annotate("", xy=um, xytext=(0, 0), zorder=4,
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.45", lw=1.8, color=C, shrinkA=0, shrinkB=0))
    pad = 0.06 * np.abs(u).max()
    ax.set_xlim(min(u[:, 0].min(), 0) - pad, max(u[:, 0].max(), 0) + pad)
    ax.set_ylim(min(u[:, 1].min(), 0) - pad, max(u[:, 1].max(), 0) + pad)
    text(cx3, 1.33, "target = average straight-path", fontsize=SMALL - 0.5, color=C)
    text(cx3, 1.21, "velocity over condition $c$", fontsize=SMALL - 0.5, color=C)
    arrow(c2[1] - 0.04, 2.10, c3[0] + 0.14, 2.10)
    text(cx3, 0.44, r"$\bar{r}_c = \frac{1}{n}\sum_{i \in c} \left(v_\theta - (x_1 - x_0)\right)_i$", fontsize=eq - 2, color=C)
    pieces(fig, cx3, 0.19, [(r"$\mathcal{L} = \mathcal{L}_{\mathrm{FM}} + \lambda$", INK), (r"$\Vert\bar{r}_c\Vert^2$", C)], eq - 1.5)


def fig_teaser(plt, data: Path, out: Path) -> None:
    fig = plt.figure(figsize=(TEXT_W, TEASER_H))
    draw_pilot(fig, REPO / "results" / "doloris" / "scores" / "test.jsonl")
    draw_method(plt, fig, data)
    panel_label(fig, 0.0, 0.995, "a")
    panel_label(fig, 2.60 / TEXT_W, 0.995, "b")
    fig.text(*frac(1.40, HEAD_Y), "Pilot study on held-out doses:\nexisting generators vs. a learning-free mixture", ha="center", va="top", fontsize=BASE,
             fontweight="bold", linespacing=1.05)
    save(plt, fig, out, "fig1_teaser")


# ---- figure 2: the embedding ------------------------------------------------------------------------
def fig_embedding(plt, data: Path, out: Path) -> None:
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    z = np.load(data / "method.npz")
    delta, coef, basis = z["delta"], z["coef"], z["basis"]
    C, G = delta.shape
    K = coef.shape[1]
    cmap = "RdBu_r"
    fig = plt.figure(figsize=(TEXT_W, 2.25))
    # a: delta = coef x basis
    left, right = 0.035, 0.44
    widths = [G, 9, K * 1.5, 9, G]
    gs = fig.add_gridspec(3, 5, width_ratios=widths, height_ratios=[(C - K) / 2, K, (C - K) / 2], wspace=0.04,
                          hspace=0.0, left=left, right=right, top=0.80, bottom=0.12)
    lim = lambda a: np.percentile(np.abs(a), 98)
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(delta, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0, -lim(delta), lim(delta)), interpolation="nearest")
    ax.set_title("Mean shifts $\\Delta$", fontsize=SMALL, pad=3)
    ax.set_xlabel("genes", fontsize=SMALL)
    ax.set_ylabel("training conditions", fontsize=SMALL)
    ax2 = fig.add_subplot(gs[:, 2])
    ax2.imshow(coef, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0, -lim(coef), lim(coef)), interpolation="nearest")
    ax2.set_title("Embeddings\n$z_c$ (rows)", fontsize=SMALL, pad=3)
    ax2.set_xlabel("$k$", fontsize=SMALL)
    ax3 = fig.add_subplot(gs[1, 4])
    ax3.imshow(basis, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0, -lim(basis), lim(basis)), interpolation="nearest")
    ax3.set_title("Top-$k$ right singular\nvectors $V$", fontsize=SMALL, pad=3)
    ax3.set_xlabel("genes", fontsize=SMALL)
    for a_, sym in ((fig.add_subplot(gs[:, 1]), r"$\approx$"), (fig.add_subplot(gs[:, 3]), r"$\times$")):
        a_.axis("off")
        a_.text(0.5, 0.5, sym, ha="center", va="center", fontsize=BASE + 4, transform=a_.transAxes)
    for a_ in (ax, ax2, ax3):
        a_.set_xticks([]); a_.set_yticks([])
        for sp in a_.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.5)
    # b: held-out mean shifts
    m = np.load(data / "mean_check.npz")
    gs2 = fig.add_gridspec(1, 2, left=0.545, right=0.995, top=0.80, bottom=0.19, wspace=0.08)
    axes = [fig.add_subplot(gs2[0, i]) for i in range(2)]
    for i, ax in enumerate(axes):
        t, p, a = m["truth"][i], m["pred"][i], m["adj"][i]
        lo, hi = np.percentile(np.concatenate([t, p, a]), [0.02, 99.98])
        bins = np.linspace(lo, hi, 50)
        ax.hist(t, bins=bins, density=True, histtype="stepfilled", facecolor=MEASURED_FILL, edgecolor="#595959", lw=0.6, zorder=1)
        ax.hist(a, bins=bins, density=True, histtype="step", color="#6E6E6E", lw=0.9, ls=(0, (3, 2)), zorder=2)
        ax.hist(p, bins=bins, density=True, histtype="step", color=OURS, lw=1.1, zorder=3)
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(8e-3, 60)
        ax.set_title(f"{short_drug(str(m['drug'][i]))}, {dose_text(float(m['dose'][i]))}", fontsize=SMALL, pad=3)
        ax.set_xlabel("Gene mean shift from vehicle", fontsize=SMALL)
        ax.minorticks_off()
    axes[0].set_yticks([1e-2, 1e-1, 1, 10])
    axes[0].set_ylabel("Density of genes", fontsize=SMALL)
    axes[1].set_yticks([1e-2, 1e-1, 1, 10], [])
    handles = [Patch(facecolor=MEASURED_FILL, edgecolor="#595959", lw=0.6, label="Measured"),
               Line2D([], [], color=OURS, lw=1.3, label="Embedding"),
               Line2D([], [], color="#6E6E6E", lw=1.0, ls=(0, (3, 2)), label="Dose interpolation")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.54, 1.0), ncol=3, fontsize=SMALL, handlelength=1.3,
               columnspacing=0.8, handletextpad=0.4)
    panel_label(fig, 0.0, 0.995, "a")
    panel_label(fig, 0.485, 0.995, "b")
    save(plt, fig, out, "fig2_embedding")


# ---- figure 3: dose response --------------------------------------------------------------------------
def fig_dose(plt, dose_dir: Path, out: Path) -> None:
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(TEXT_W, 2.3))
    # a: gain per validation drug
    ax = fig.add_axes([0.125, 0.19, 0.335, 0.74])
    table = pd.read_csv(dose_dir / "gain_by_drug.csv")
    gain = table[(table.axis == "effect") & (table.seed == -1)].pivot(index="drug", columns="model", values="gain")
    median = pd.read_csv(dose_dir / "gain_median.csv").set_index(["axis", "model"])["gain"]
    order = ["replicate", "ours", "cellflow", "chemcpa"]
    rng = np.random.default_rng(1)
    jitter = dict(zip(gain.index, rng.uniform(-0.17, 0.17, len(gain))))
    ax.axvline(0, color="black", lw=0.5, zorder=1)
    ax.axvline(1, color="black", lw=0.5, ls=(0, (4, 3)), zorder=1)
    for i, k in enumerate(order):
        y = len(order) - 1 - i
        m = DOSE_MODEL[k]
        _, color, marker = METHOD[k]
        ax.scatter(gain[m], [y + jitter[d] for d in gain.index], s=13, color=color, marker=marker, alpha=0.8,
                   edgecolors="white", linewidths=0.3, zorder=3)
        v = float(median.loc[("effect", m)])
        ax.plot([v, v], [y - 0.34, y + 0.34], color="black", lw=1.6, solid_capstyle="butt", zorder=4)
        ax.text(1.03, y, f"{v:.2f}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=SMALL,
                fontweight="bold" if k == "ours" else "normal")
    ax.set_yticks(range(len(order)), [METHOD[k][0] for k in order][::-1])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(order) - 0.4)
    lo = min(-0.15, float(np.nanmin(gain[[DOSE_MODEL[k] for k in order]].to_numpy())) - 0.05)
    ax.set_xlim(lo, 1.35)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xlabel("Dose gain (0: no dose response, 1: measured)")
    ax.text(1.03, 1.0, "median", transform=ax.transAxes, ha="left", va="bottom", fontsize=SMALL - 0.5, color=NOTE)
    # b: the median-case drug across its four doses
    ax = fig.add_axes([0.62, 0.19, 0.37, 0.74])
    curves = pd.read_csv(dose_dir / "curves.csv")
    drug = json.loads((dose_dir / "gain_cases.json").read_text())["median"]
    ax.axhline(0, color="#808080", lw=0.5, zorder=1)
    handles = []
    for k in ["chemcpa", "cellflow", "ours"]:
        part = curves[(curves.model == DOSE_MODEL[k]) & (curves.drug == drug)]
        by = part.groupby("dose").effect
        label, color, marker = METHOD[k]
        ax.fill_between(by.min().index, by.min(), by.max(), color=color, alpha=0.18, linewidths=0, zorder=2)
        (h,) = ax.plot(by.mean().index, by.mean(), color=color, lw=1.6 if k == "ours" else 1.2, marker=marker,
                       markersize=4, markeredgecolor="white", markeredgewidth=0.4, zorder=4 if k == "ours" else 3, label=label)
        handles.append(h)
    r = curves[(curves.model == "measured") & (curves.drug == drug)].sort_values("dose")
    (hm,) = ax.plot(r.dose, r.effect, color=MEASURED, lw=1.2, zorder=5, label="Measured")
    ax.scatter(r[~r.unseen].dose, r[~r.unseen].effect, s=16, color=MEASURED, zorder=6)
    ax.scatter(r[r.unseen].dose, r[r.unseen].effect, s=24, color="white", edgecolors=MEASURED, linewidths=1.1, zorder=6)
    ax.set_xscale("log")
    doses = sorted(r.dose.unique())
    ax.set_xticks(doses, [dose_text(t) for t in doses])
    ax.minorticks_off()
    ax.set_xlabel(f"{short_drug(drug)} dose")
    ax.set_ylabel("Mean response on top-50 DEGs")
    ho = Line2D([], [], marker="o", ls="none", markersize=4.5, markerfacecolor="white", markeredgecolor=MEASURED,
                markeredgewidth=1.1, label="Held-out dose")
    hs = [hm, ho, *handles[::-1]]
    ax.legend(hs, [h.get_label() for h in hs], loc="upper left", handlelength=1.6)
    panel_label(fig, 0.0, 0.995, "a")
    panel_label(fig, 0.535, 0.995, "b")
    save(plt, fig, out, "fig3_dose")


# ---- figure 4: case studies --------------------------------------------------------------------------
def fig_cases(plt, data: Path, out: Path) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from scipy.stats import gaussian_kde
    fig = plt.figure(figsize=(TEXT_W, 2.05))
    boxes = {"dose": [0.012, 0.20, 0.475, 0.66], "drug": [0.513, 0.20, 0.475, 0.66]}
    for kind, box in boxes.items():
        z = np.load(data / f"case_{kind}.npz")
        methods = [m for m in ["ours", "cellflow", "chemcpa", "doloris"] if m in z.files]
        measured = z["measured"]
        allv = np.concatenate([measured, *[z[m] for m in methods]])
        lo, hi = np.percentile(allv, [0.5, 99.5])
        pad = 0.08 * (hi - lo)
        grid = np.linspace(lo - pad, hi + pad, 500)
        ax = fig.add_axes(box)
        dm = gaussian_kde(measured)(grid)
        ax.fill_between(grid, 0, dm, color=MEASURED_FILL, lw=0, zorder=1)
        ax.plot(grid, dm, color="#595959", lw=0.7, zorder=2)
        top = dm.max()
        for m in methods[::-1]:
            dv = gaussian_kde(z[m])(grid)
            top = max(top, dv.max())
            ax.plot(grid, dv, color=METHOD[m][1], lw=1.7 if m == "ours" else 1.1, zorder=5 if m == "ours" else 3)
        handles = [Patch(facecolor=MEASURED_FILL, edgecolor="#595959", lw=0.6, label="Measured")]
        handles += [Line2D([], [], color=METHOD[m][1], lw=1.8 if m == "ours" else 1.2,
                           label=f"{METHOD[m][0]}  {float(z[f'w1_{m}']):.2f}") for m in methods]
        ax.plot([0, 0], [0, top * 1.05], color="black", lw=0.5, ls=(0, (4, 3)), zorder=0)
        ax.text(0, top * 1.07, "vehicle", ha="center", va="bottom", fontsize=SMALL - 0.5, color=NOTE)
        ax.set_ylim(0, top * 1.2)
        ax.set_xlim(grid[0], grid[-1])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("PC1 of all genes (vehicle = 0)" if kind == "dose" else "PC1 of training drug responses (vehicle = 0)")
        ax.legend(handles=handles, loc="upper right", title="$W_1$ to measured", title_fontsize=SMALL, alignment="left",
                  handlelength=1.3, borderaxespad=0.0)
        title = (f"{str(z['drug'])}, held-out {dose_text(float(z['dose']))}" if kind == "dose" else
                 f"{str(z['drug'])} (unseen drug), {dose_text(float(z['dose']))}, {str(z['cell_type'])}")
        fig.text(box[0] + 0.03, 0.985, title, ha="left", va="top", fontsize=BASE)
    panel_label(fig, 0.0, 0.995, "a")
    panel_label(fig, 0.505, 0.995, "b")
    save(plt, fig, out, "fig4_cases")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(REPO / "vc_11781" / "fig"))
    p.add_argument("--data", default=str(REPO / "results" / "poster" / "data"))
    p.add_argument("--interp-root", default=str(REPO / "results" / "interp"))
    p.add_argument("--only", nargs="*", default=None)
    a = p.parse_args(argv)
    out, data = Path(a.out), Path(a.data)
    out.mkdir(parents=True, exist_ok=True)
    dose_dir = Path(a.interp_root) / "figures" / "dose"
    jobs = {"fig1_teaser": lambda plt: fig_teaser(plt, data, out),
            "fig2_embedding": lambda plt: fig_embedding(plt, data, out),
            "fig3_dose": lambda plt: fig_dose(plt, dose_dir, out),
            "fig4_cases": lambda plt: fig_cases(plt, data, out)}
    plt = setup_mpl()
    failed = []
    for name, fn in jobs.items():
        if a.only and name not in a.only:
            continue
        try:
            fn(plt)
        except Exception as e:  # one broken figure should not cost the others
            import traceback
            traceback.print_exc()
            failed.append(f"{name}: {e}")
    if failed:
        raise SystemExit("failed figures:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main()
