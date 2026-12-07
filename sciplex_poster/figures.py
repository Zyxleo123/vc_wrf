"""Poster figures, drawn from saved tables only (no model): cheap to redraw. One axis per figure, no title
(the poster panel carries it), PDF + PNG under --out, plus captions.md with the caveat each figure needs.

Held-out dose (sci-Plex 3, A549 HDAC panel; 17 test conditions, 9 validation drugs)
  01_dose_gain            per validation drug: share of the measured dose response each method carries
  02_dose_case            Givinostat (median-case drug) across its four doses, held-out dose open
  03_heldout_dose_metrics all 12 metrics, error relative to the adjacent-dose mixture, 95% CIs
  04_effect_ridges        per-cell response on top-50 DEGs, measured vs generated, 6 strongest conditions
Model
  05_embedding_path       condition response embedding: conditions lie on one curved path
Standard benchmarks, error relative to vehicle cells (= predicting no drug effect)
  06_sciplex_unseen_combos  sci-Plex 3, 650 unseen drug-cell-dose combinations, published baselines
  07_sciplex_unseen_drugs   sci-Plex 3, 9 unseen drugs (108 conditions), published baselines
  08_tahoe_heldout_dose     Tahoe-100M, 509 held-out-dose conditions, 95% CIs
  09_tahoe_unseen_drugs     Tahoe-100M, 38 unseen drugs (570 conditions), 95% CIs
Unseen drugs: why they are hard
  10_noise_share          share of each measured response that is sampling noise, by split, both datasets
  11_unseen_drug_direction  per unseen drug: cosine of predicted vs measured response, against copying
                            a training drug's response (chemical neighbour; best drug in hindsight)

Inputs: results/interp/figures/{dose,teacher,<ARM>_test}/, results/doloris/scores/test.jsonl,
results/standard/scores/, results/tahoe/bench/scores/, configs/doloris_paper_tables.json and
results/poster/data/ (python -m sciplex_poster.collect).

usage: python -m sciplex_poster.figures [--out results/poster/fig] [--only 03_heldout_dose_metrics ...]
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .style import DOSE_RAMP, MEASURED, MEASURED_FILL, METHOD, OURS, REFERENCE, REPO, setup_mpl

ARM = "z70_lr3e4_mv10_t"  # Ours on the held-out-dose panel
DOSE_MODEL = {"ours": ARM, "cellflow": "base", "chemcpa": "gauss_v1", "replicate": "oracle"}
STD_OURS = os.environ.get("POSTER_STD_OURS", "ours_v2_cal_cv")
TAHOE_OURS = os.environ.get("POSTER_TAHOE_OURS", "ours_v2s_cal_cv")
TAHOE_DOLORIS = os.environ.get("POSTER_TAHOE_DOLORIS", "doloris_bestval_cal_cv")
TAHOE_TRAINMEAN = os.environ.get("POSTER_TAHOE_TRAINMEAN", "trainmean")
DOL_GROUPS = [("All genes", ["rmse_all", "edist_all", "emd_all"]), ("DE20", ["rmse_de20", "edist_de20", "emd_de20"]),
              ("DE40", ["rmse_de40", "edist_de40", "emd_de40"])]
DOL_COLS = [m for _, ms in DOL_GROUPS for m in ms]
TICK = {"mmd2": "MMD²", "rmse_mean_deg50": "Top-50", "rmse_mean_program": "Prolif."}
TICK.update({m: {"rmse": "RMSE", "edist": "E-dist.", "emd": "EMD"}[m.split("_")[0]] for m in DOL_COLS})
N_BOOT = 4000
PNG_DPI = 300

# Extra published baselines (Okabe-Ito colours not used by the four main methods).
PUB = {"DOLORIS": ("DOLORIS (published)", METHOD["doloris"][1], "D", "none"),
       "chemCPA": ("chemCPA (published)", METHOD["chemcpa"][1], "^", "none"),
       "GraphVCI": ("GraphVCI (published)", "#56B4E9", "h", "none"),
       "CPA": ("CPA (published)", "#E69F00", "P", "none"),
       "biolord": ("biolord (published)", "#000000", "X", "none")}
CAPTIONS: dict[str, str] = {}


# ---- helpers ---------------------------------------------------------------------------------------
def save(plt, fig, out: Path, name: str, caption: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=PNG_DPI)
    plt.close(fig)
    CAPTIONS[name] = caption
    print(f"wrote {out / name}.{{pdf,png}}", flush=True)


def dose_text(nM: float) -> str:
    return f"{nM / 1000:g} µM" if nM >= 1000 else f"{nM:g} nM"


def short_drug(name: str) -> str:
    s = re.sub(r"\s*\(.*?\)", "", name)
    return re.sub(r"\s+(2HCl|HCl)$", "", s).strip()


def boot_ratio(num: np.ndarray, den: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    """mean(num)/mean(den) over paired conditions, with a 95% bootstrap CI that resamples conditions."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (N_BOOT, len(num)))
    r = num[idx].mean(1) / den[idx].mean(1)
    lo, hi = np.percentile(r, [2.5, 97.5])
    return float(num.mean() / den.mean()), float(lo), float(hi)


def seed_mean(path: Path, cols: list[str]) -> pd.DataFrame:
    df = pd.read_json(path, lines=True)
    return df.groupby(["method", "condition"])[cols].mean()


def legend_handle(label, color, marker, face="full", size=13):
    from matplotlib.lines import Line2D
    return Line2D([], [], color=color, marker=marker, ls="none", markersize=size, label=label,
                  markerfacecolor=color if face == "full" else "white", markeredgecolor=color, markeredgewidth=2.2)


def entry(key_or_label, values, lo=None, hi=None, color=None, marker=None, face="full", big=False):
    if key_or_label in METHOD:
        label, c, m = METHOD[key_or_label]
    else:
        label, c, m = key_or_label, color, marker
    return dict(label=label, color=color or c, marker=marker or m, face=face, values=np.asarray(values, float),
                lo=None if lo is None else np.asarray(lo, float), hi=None if hi is None else np.asarray(hi, float),
                big=big)


def boot_mean(x: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    """mean over conditions with a 95% bootstrap CI that resamples conditions."""
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def raw_entry(per: pd.DataFrame, method: str, ref: str, cols: list[str], key, **kw):
    """Absolute errors of `method`, averaged over the conditions it shares with `ref` (same set as paired_entry)."""
    a, b = per.loc[method], per.loc[ref]
    conds = a.index.intersection(b.index)
    v, lo, hi = zip(*[boot_mean(a.loc[conds, m].to_numpy()) for m in cols])
    return entry(key, v, lo, hi, **kw), len(conds)


def ref_values(per: pd.DataFrame, ref: str, conds_of: str, cols: list[str]) -> np.ndarray:
    """The reference's mean error on the conditions shared with `conds_of` (the dashed line of metric_panels)."""
    conds = per.loc[conds_of].index.intersection(per.loc[ref].index)
    return per.loc[ref].loc[conds, cols].mean().to_numpy()


def paired_entry(per: pd.DataFrame, method: str, ref: str, cols: list[str], key, **kw):
    a, b = per.loc[method], per.loc[ref]
    conds = a.index.intersection(b.index)
    v, lo, hi = zip(*[boot_ratio(a.loc[conds, m].to_numpy(), b.loc[conds, m].to_numpy()) for m in cols])
    return entry(key, v, lo, hi, **kw), len(conds)


# Retrained baselines picked up automatically once their scores exist (method names in the scores files).
BASELINE_RUNS = {"cellflow": os.environ.get("POSTER_CELLFLOW", "cellflow"),
                 "chemcpa": os.environ.get("POSTER_CHEMCPA", "chemcpa")}


def retrained_baselines(per: pd.DataFrame, ref: str, cols: list[str], suffix: str = " (retrained)") -> list[dict]:
    out = []
    have = set(per.index.get_level_values(0))
    for key, method in BASELINE_RUNS.items():
        if method in have:
            e, n = raw_entry(per, method, ref, cols, key)  # absolute errors, like every other entry
            e["label"] = METHOD[key][0] + suffix
            out.append(e)
            print(f"  + {method}: {n} conditions", flush=True)
    return out


def metric_strip(plt, groups, entries, ref_label, width, height=6.4, ncol=None, step=1.3):
    """x = metrics in groups, y = error / reference (log), one marker per method; the reference is the 1x line."""
    fig, ax = plt.subplots(figsize=(width, height))
    xs, x, centres = {}, 0.0, []
    for gi, (_, ms) in enumerate(groups):
        start = x
        for m in ms:
            xs[m] = x
            x += step
        centres.append((start + x - step) / 2)
        if gi < len(groups) - 1:
            ax.axvline(x - step / 2 + 0.35, color="#D0D0D0", lw=1.0, zorder=0)
            x += 0.7
    metrics = [m for _, ms in groups for m in ms]
    n = len(entries)
    offs = np.linspace(-0.34, 0.34, n) if n > 1 else [0.0]
    ys = []
    for e, off in zip(entries, offs):
        px = np.array([xs[m] for m in metrics]) + off
        if e["lo"] is not None:
            for xi, a, b in zip(px, e["lo"], e["hi"]):
                ax.plot([xi, xi], [a, b], color=e["color"], lw=2.6, zorder=2, solid_capstyle="butt")
            ys += list(e["lo"]) + list(e["hi"])
        ys += list(e["values"])
        ax.scatter(px, e["values"], s=230 if e["big"] else 150, marker=e["marker"], zorder=4 if e["big"] else 3,
                   facecolors=e["color"] if e["face"] == "full" else "white", edgecolors=e["color"] if e["face"] != "full" else "white",
                   linewidths=2.2 if e["face"] != "full" else 1.0)
    ax.axhline(1, color="black", lw=1.6, zorder=1)
    ax.set_yscale("log")
    lo, hi = min(min(ys), 1) / 1.12, max(max(ys), 1) * 1.12
    ours_e = [e for e in entries if e["big"]]
    if ours_e:  # Ours' value per metric, one aligned row along the bottom of the plot
        lo /= 1.45
        e = ours_e[0]
        for m, v in zip(metrics, e["values"]):
            ax.text(xs[m], 0.03, f"{v:.2f}", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=19, color=e["color"], fontweight="bold")
    ax.set_ylim(lo, hi)
    cand = [0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 10, 20, 30]
    ticks = [t for t in cand if lo <= t <= hi]
    if len(ticks) > 7:
        ticks = [t for t in ticks if t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20)]
    ax.set_yticks(ticks, [f"{t:g}×" for t in ticks])
    ax.minorticks_off()
    ax.set_xticks([xs[m] for m in metrics], [TICK[m] for m in metrics], fontsize=19)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.7, x - step + 0.7)
    for (g, _), c in zip(groups, centres):
        if g:
            ax.text(c, -0.11, g, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=22, fontweight="bold")
    ax.set_ylabel(f"Error ÷ {ref_label}")
    handles = [legend_handle(e["label"], e["color"], e["marker"], e["face"]) for e in entries]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=ncol or min(n, 3),
              handletextpad=0.3)
    return fig, ax


def metric_panels(plt, groups, entries, ref_label, ref_vals, width, height=6.4, ncol=None, label_size=21):
    """Absolute errors: one small axis per metric (each on its own log scale, so equal ratios look equal), one marker
    per method with its 95% CI, the reference (mixture or vehicle cells) as a dashed line, and Ours' value printed
    above each axis."""
    from matplotlib.lines import Line2D
    metrics = [m for _, ms in groups for m in ms]
    ref = dict(zip(metrics, ref_vals))
    fig = plt.figure(figsize=(width, height))
    ncol = ncol or min(len(entries) + 1, 3)
    rows = -(-(len(entries) + 1) // ncol)
    L, R, B = 0.07, 0.995, 1.05 / height   # bottom: metric names and group labels, in inches
    T = 1 - (0.5 * rows + 0.45) / height   # legend rows, then the row of Ours' values
    gap_in, gap_grp = 0.04, 0.045      # between axes (room for tick labels), extra between groups
    n_gaps = len(metrics) - 1
    n_grp = len(groups) - 1
    aw = (R - L - n_gaps * gap_in - n_grp * gap_grp) / len(metrics)
    n = len(entries)
    offs = np.linspace(-0.3, 0.3, n) if n > 1 else [0.0]
    x0, centres, axes = L, [], {}
    for gi, (g, ms) in enumerate(groups):
        start = x0
        for m in ms:
            axes[m] = fig.add_axes([x0, B, aw, T - B])
            x0 += aw + gap_in
        centres.append((g, (start + x0 - gap_in) / 2))
        x0 += gap_grp
    def log_ticks(lo, hi):
        pick = lambda cs: [c * 10.0 ** k for k in range(-5, 4) for c in cs if lo <= c * 10.0 ** k <= hi]
        for cs in ((1,), (1, 2, 5), (1, 1.5, 2, 3, 4, 5, 6, 7, 8)):
            t = pick(cs)
            if len(t) >= 2:
                return [t[0], t[-1]]  # two labelled ticks per axis
        return pick((1, 1.5, 2, 3, 4, 5, 6, 7, 8))
    for j, m in enumerate(metrics):
        ax = axes[m]
        top = bot = ref[m]
        for e, off in zip(entries, offs):
            v = e["values"][j]
            if e["lo"] is not None:
                ax.plot([off, off], [e["lo"][j], e["hi"][j]], color=e["color"], lw=2.4, zorder=2,
                        solid_capstyle="butt")
                top, bot = max(top, e["hi"][j]), min(bot, e["lo"][j])
            top, bot = max(top, v), min(bot, v)
            ax.scatter([off], [v], s=200 if e["big"] else 120, marker=e["marker"], zorder=4 if e["big"] else 3,
                       facecolors=e["color"] if e["face"] == "full" else "white",
                       edgecolors=e["color"] if e["face"] != "full" else "white",
                       linewidths=2.0 if e["face"] != "full" else 0.8)
        ax.axhline(ref[m], color="black", lw=1.6, ls=(0, (4, 2.5)), zorder=1)
        ax.set_xlim(-0.5, 0.5)
        ax.set_yscale("log")
        lo, hi = bot / 1.15, top * 1.15
        ax.set_ylim(lo, hi)
        tk = log_ticks(lo, hi)
        ax.set_yticks(tk, [f"{t:g}".replace("0.", ".", 1) if t < 1 else f"{t:g}" for t in tk])
        ax.minorticks_off()
        ax.tick_params(axis="y", labelsize=19, length=4, pad=2)
        ax.set_xticks([])
        ax.set_xlabel(TICK[m], fontsize=label_size, labelpad=14)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ours_e = [e for e in entries if e["big"]]
        if ours_e:
            v = ours_e[0]["values"][j]
            ax.text(0.5, 1.02, f"{v:.3f}".replace("0.", ".", 1), transform=ax.transAxes, ha="center", va="bottom", fontsize=21,
                    color=ours_e[0]["color"], fontweight="bold")
    for g, c in centres:
        if g:
            fig.text(c, 0.015, g, ha="center", va="bottom", fontsize=23, fontweight="bold")
    fig.text(0.006, (B + T) / 2, "Mean error", rotation=90, ha="left", va="center", fontsize=22)
    handles = [legend_handle(e["label"], e["color"], e["marker"], e["face"]) for e in entries]
    handles.append(Line2D([], [], color="black", lw=1.6, ls=(0, (4, 2.5)), label=ref_label[0].upper() + ref_label[1:]))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=ncol,
               handletextpad=0.3, columnspacing=1.2, frameon=False)
    return fig, axes


# ---- 01, 02: dose response --------------------------------------------------------------------------
def fig_dose_gain(plt, dose_dir: Path, out: Path) -> None:
    table = pd.read_csv(dose_dir / "gain_by_drug.csv")
    gain = table[(table.axis == "effect") & (table.seed == -1)].pivot(index="drug", columns="model", values="gain")
    median = pd.read_csv(dose_dir / "gain_median.csv").set_index(["axis", "model"])["gain"]
    order = ["replicate", "ours", "cellflow", "chemcpa"]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    rng = np.random.default_rng(1)
    jitter = dict(zip(gain.index, rng.uniform(-0.17, 0.17, len(gain))))
    ax.axvline(0, color="black", lw=1.2, zorder=1)
    ax.axvline(1, color="black", lw=1.2, ls=(0, (4, 3)), zorder=1)
    med = {}
    for i, k in enumerate(order):
        y = len(order) - 1 - i
        m = DOSE_MODEL[k]
        _, color, marker = METHOD[k]
        ax.scatter(gain[m], [y + jitter[d] for d in gain.index], s=110, color=color, marker=marker, alpha=0.75,
                   edgecolors="white", linewidths=1.0, zorder=3)
        med[k] = v = float(median.loc[("effect", m)])
        ax.plot([v, v], [y - 0.36, y + 0.36], color="black", lw=4, solid_capstyle="butt", zorder=4)
        ax.text(1.03, y, f"{v:.2f}", transform=ax.get_yaxis_transform(), va="center", ha="left",
                fontsize=20, fontweight="bold" if k == "ours" else "normal")
    ax.set_yticks(range(len(order)), [METHOD[k][0] for k in order][::-1])
    ax.get_yticklabels()[len(order) - 1 - order.index("ours")].set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(order) - 0.4)
    lo = min(-0.15, float(np.nanmin(gain[[DOSE_MODEL[k] for k in order]].to_numpy())) - 0.05)
    ax.set_xlim(lo, 1.35)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xlabel("Dose gain (0 = no dose response, 1 = measured)")
    ax.text(1.03, 1.0, "median", transform=ax.transAxes, ha="left", va="bottom", fontsize=16, color="#404040")
    wins = int((gain[ARM] > gain[["base", "gauss_v1"]].max(1)).sum())
    save(plt, fig, out, "01_dose_gain",
         f"Dose gain on the drug's top-50 DEG direction; one dot per validation drug ({len(gain)}), bar = median "
         f"(Ours {med['ours']:.2f}, CellFlow {med['cellflow']:.2f}, chemCPA {med['chemcpa']:.2f}, replicate wells "
         f"{med['replicate']:.2f}). Ours is above both baselines on {wins}/{len(gain)} drugs. Caveat: these are the "
         "validation drugs that Ours' configuration was selected on, and the gain is measured along the response "
         "direction the condition embedding already encodes.")


def fig_dose_case(plt, dose_dir: Path, out: Path) -> None:
    curves = pd.read_csv(dose_dir / "curves.csv")
    drug = json.loads((dose_dir / "gain_cases.json").read_text())["median"]
    fig, ax = plt.subplots(figsize=(8.0, 6.0))
    ax.axhline(0, color="#808080", lw=1.2, zorder=1)
    handles = []
    for k in ["chemcpa", "cellflow", "ours"]:
        part = curves[(curves.model == DOSE_MODEL[k]) & (curves.drug == drug)]
        by = part.groupby("dose").effect
        label, color, marker = METHOD[k]
        ax.fill_between(by.min().index, by.min(), by.max(), color=color, alpha=0.18, linewidths=0, zorder=2)
        (h,) = ax.plot(by.mean().index, by.mean(), color=color, lw=4 if k == "ours" else 3, marker=marker,
                       markersize=11, zorder=4 if k == "ours" else 3, label=label)
        handles.append(h)
    r = curves[(curves.model == "measured") & (curves.drug == drug)].sort_values("dose")
    (hm,) = ax.plot(r.dose, r.effect, color=MEASURED, lw=3, zorder=5, label="Measured")
    ax.scatter(r[~r.unseen].dose, r[~r.unseen].effect, s=130, color=MEASURED, zorder=6)
    ax.scatter(r[r.unseen].dose, r[r.unseen].effect, s=190, color="white", edgecolors=MEASURED, linewidths=3, zorder=6)
    ax.set_xscale("log")
    doses = sorted(r.dose.unique())
    ax.set_xticks(doses, [dose_text(t) for t in doses])
    ax.minorticks_off()
    ax.set_xlabel(f"{short_drug(drug)} dose")
    ax.set_ylabel("Response on top-50 DEGs")
    from matplotlib.lines import Line2D
    ho = Line2D([], [], marker="o", ls="none", markersize=13, markerfacecolor="white", markeredgecolor=MEASURED,
                markeredgewidth=3, label="Held-out dose")
    hs = [hm, ho, *handles[::-1]]
    ax.legend(hs, [h.get_label() for h in hs], loc="upper left")
    save(plt, fig, out, "02_dose_case",
         f"{short_drug(drug)}, the median validation drug by baseline dose gain (picked by a rule on the baselines, "
         "not on Ours). Mean response on its top-50 DEGs; band = range over 3 seeds; open circle = held-out dose.")


# ---- 03, 04: held-out-dose test panel ----------------------------------------------------------------
PANEL_COLS = ["mmd2", "rmse_mean_deg50", "rmse_mean_program"] + DOL_COLS


def fig_heldout_dose_metrics(plt, doloris_scores: Path, out: Path) -> None:
    # the two HDAC-only RMSEs (top-50, proliferation genes) are in the report's table but left off the poster plot
    cols = ["mmd2"] + DOL_COLS
    per = seed_mean(doloris_scores, cols)
    groups = [("", ["mmd2"])] + DOL_GROUPS
    keys = [("ours", "ours"), ("cellflow", "cellflow"), ("chemcpa", "chemcpa"), ("doloris", "doloris_v1_bestval")]
    entries = []
    for key, method in keys:
        e, n = raw_entry(per, method, "adjacent", cols, key, big=key == "ours")
        if key == "doloris":
            e["label"] = "DOLORIS"
        entries.append(e)
    mix = ref_values(per, "adjacent", "ours", cols)
    fig, ax = metric_panels(plt, groups, entries, "adjacent-dose mixture", mix, width=12.5, height=6.6, ncol=3,
                            label_size=20)
    best_other = np.minimum.reduce([e["values"] for e in entries[1:4]])
    ours = entries[0]["values"]
    beat_mix = [TICK[m].replace("\n", " ") for m, v, r in zip(cols, ours, mix) if v < r]
    lose_mix = [m for m, v, r in zip(cols, ours, mix) if v >= r]
    print(f"03: Ours below the mixture on {len(beat_mix)}/{len(cols)}; lowest generator on "
          f"{int((ours < best_other).sum())}/{len(cols)}; mixture lower on {lose_mix}", flush=True)
    save(plt, fig, out, "03_heldout_dose_metrics",
         f"Held-out doses, sci-Plex 3 ({n} test conditions, A549). Mean error over conditions in raw values, one "
         "axis per metric, with a 95% bootstrap CI over conditions; dashed line: the adjacent-dose mixture (real "
         "cells pooled from the two neighbouring measured doses, learning-free). Ours is the lowest generator on "
         f"{int((ours < best_other).sum())}/{len(cols)} metrics and below the mixture on {len(beat_mix)}; on the "
         "DE20/DE40 metrics the mixture stays lower and DOLORIS beats Ours on several. The report's table adds the "
         "top-50 and proliferation-gene RMSEs (12 metrics).")


def fig_motivation(plt, doloris_scores: Path, out: Path) -> None:
    """Motivation: raw errors of the adjacent-dose mixture and the existing generators (as in the report's pilot
    table); the shading of a generator's cell is its error divided by the mixture's."""
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    per = seed_mean(doloris_scores, PANEL_COLS)
    rows = [("Adjacent-dose\nmixture", "adjacent"), ("CellFlow", "cellflow"), ("chemCPA", "chemcpa"),
            ("DOLORIS", "doloris_v1_bestval")]
    ref = per.loc["adjacent"]
    raw = np.array([[per.loc[m].loc[ref.index, c].mean() for c in PANEL_COLS] for _, m in rows])
    R = raw / raw[0]
    fmt = ["{:.3f}"] * len(PANEL_COLS)  # 3 decimals, as the report's introduction quotes these values
    groups = [("", ["mmd2"]), ("RMSE", ["rmse_mean_deg50", "rmse_mean_program"])] + DOL_GROUPS
    xs, x, centres, seps = [], 0, [], []
    for gi, (g, ms) in enumerate(groups):
        start = x
        for _ in ms:
            xs.append(x)
            x += 1
        centres.append((g, (start + x - 1) / 2))
        if gi < len(groups) - 1:
            seps.append(x - 0.5 + 0.15)
            x += 0.3
    cmap = LinearSegmentedColormap.from_list("steel", ["#F2F2F2", "#9A9B9E", "#3A3B3E"])
    norm = LogNorm(1.0, 5.0)
    fig, ax = plt.subplots(figsize=(13.2, 3.9))
    for r, (row, vals) in enumerate(zip(R, raw)):
        for xi, v, val, f in zip(xs, row, vals, fmt):
            if r:
                ax.add_patch(__import__("matplotlib").patches.Rectangle((xi - 0.47, r - 0.45), 0.94, 0.9,
                             color=cmap(norm(min(v, 5.0))), lw=0))
            ax.text(xi, r, f.format(val), ha="center", va="center", fontsize=19, fontweight="bold" if r else "normal",
                    color="white" if r and norm(min(v, 5.0)) > 0.45 else "black")
    ax.axhline(0.5, color="black", lw=1.0, xmin=0.0, xmax=1.0)
    ax.set_xlim(-0.6, x - 0.4)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=21)
    ax.get_yticklabels()[0].set_fontsize(17)
    ax.set_xticks(xs, [TICK[m].replace("\n", " ").replace("E-dist.", "E-dist") for m in PANEL_COLS], fontsize=17)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for g, c in centres:
        if g:
            ax.text(c, 1.17, g, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=20,
                    fontweight="bold")
    worse = (R[1:] > 1).sum(1).tolist()
    print(f"00_motivation: worse than the mixture on {worse} of {len(PANEL_COLS)} metrics", flush=True)
    save(plt, fig, out, "00_motivation",
         f"Motivation, held-out doses on sci-Plex 3 (17 test conditions). Each cell: mean error in raw values, as in "
         f"the report's held-out dose table; shading: a generator's error divided by that of the adjacent-dose mixture (measured "
         f"cells of the two neighbouring doses pooled, no learning), darker = higher. "
         f"Worse on {worse} of {len(PANEL_COLS)} metrics.")


def fig_case(plt, data_dir: Path, out: Path, kind: str) -> None:
    """One example condition: per-cell PC1 of measured cells (grey) against each method's generated cells, with each
    method's Wasserstein-1 distance to the measured cells in the legend. The example is picked by a rule (collect)."""
    from scipy.stats import gaussian_kde
    z = np.load(data_dir / f"case_{kind}.npz")
    methods = [m for m in ["ours", "cellflow", "chemcpa", "doloris"] if m in z.files]
    measured = z["measured"]
    allv = np.concatenate([measured, *[z[m] for m in methods]])
    lo, hi = np.percentile(allv, [0.5, 99.5])
    pad = 0.08 * (hi - lo)
    grid = np.linspace(lo - pad, hi + pad, 500)
    fig, ax = plt.subplots(figsize=(12.5, 4.9))
    dm = gaussian_kde(measured)(grid)
    ax.fill_between(grid, 0, dm, color=MEASURED_FILL, lw=0, zorder=1)
    ax.plot(grid, dm, color="#595959", lw=1.8, zorder=2)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=MEASURED_FILL, edgecolor="#595959", label="Measured")]
    top = dm.max()
    for m in methods[::-1]:
        dv = gaussian_kde(z[m])(grid)
        top = max(top, dv.max())
        ax.plot(grid, dv, color=METHOD[m][1], lw=4.2 if m == "ours" else 2.8, zorder=5 if m == "ours" else 3)
    for m in methods:
        handles.append(Line2D([], [], color=METHOD[m][1], lw=4.5 if m == "ours" else 3,
                              label=f"{METHOD[m][0]}   {float(z[f'w1_{m}']):.2f}"))
    ax.plot([0, 0], [0, top * 1.08], color="black", lw=1.2, ls=(0, (4, 3)), zorder=0)
    ax.text(0, top * 1.12, "vehicle", ha="center", va="bottom", fontsize=18, color="#404040")
    ax.set_ylim(0, top * 1.25)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("PC1 of all genes (vehicle = 0)" if kind == "dose" else "PC1 of drug responses (vehicle = 0)")
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), title="Distance to measured",
              title_fontsize=19, alignment="left", handlelength=1.4)
    name = f"12_case_{kind}"
    what = (f"{str(z['drug'])}, {dose_text(float(z['dose']))} (held-out dose)" if kind == "dose" else
            f"{str(z['drug'])}, {str(z['cell_type'])}, {dose_text(float(z['dose']))} (unseen drug)")
    save(plt, fig, out, name,
         f"Example: {what}. Per-cell PC1 of measured (grey) and generated cells; legend = Wasserstein-1 distance to "
         f"the measured cells on PC1. Picked by a fixed rule (largest advantage over the best baseline among the stronger "
         f"half of responses), so it is a best case; Ours is closest on {int(z['n_best'])} of {int(z['n'])} conditions.")


def fig_effect_ridges(plt, panel_dir: Path, out: Path, n: int = 6, axis: str = "effect") -> None:
    conds = pd.read_csv(panel_dir / "conditions.csv").sort_values("mean_r_real", ascending=False).head(n)
    prof = np.load(panel_dir / "profiles.npz")
    files = set(prof.files)
    keys = [("chemcpa", "chemcpa"), ("cellflow", "cellflow"), ("ours", "arm")]

    def cells(method: str, cond: str) -> np.ndarray:
        return np.concatenate([prof[k] for s in range(3) if (k := f"{method}::{s}::{cond}::{axis}") in files])

    from scipy.stats import gaussian_kde
    data = [(row, cells("measured", row.condition), {k: cells(m, row.condition) for k, m in keys})
            for row in conds.itertuples()]
    allv = np.concatenate([np.concatenate([m, *g.values()]) for _, m, g in data])
    lo, hi = np.percentile(allv, [0.05, 99.95])
    grid = np.linspace(lo, hi, 400)
    fig, ax = plt.subplots(figsize=(9.0, 10.5))
    for i, (row, measured, gen) in enumerate(data):
        base = float(len(data) - 1 - i)
        dm = gaussian_kde(measured)(grid)
        dens = {k: gaussian_kde(gen[k])(grid) for k, _ in keys}
        scale = 0.92 / max(dm.max(), *(v.max() for v in dens.values()))  # no curve reaches the next row
        ax.fill_between(grid, base, base + dm * scale, color=MEASURED_FILL, lw=0, zorder=10 * i + 1)
        ax.plot(grid, base + dm * scale, color="#595959", lw=1.5, zorder=10 * i + 2)
        for k, _ in keys:
            ax.plot(grid, base + dens[k] * scale, color=METHOD[k][1],
                    lw=3.6 if k == "ours" else 2.6, zorder=10 * i + (5 if k == "ours" else 3))
        ax.axhline(base, color="black", lw=0.8, zorder=10 * i)
        ax.text(lo - 0.02 * (hi - lo), base + 0.15, f"{short_drug(row.drug)}\n{dose_text(row.dose)}",
                ha="right", va="bottom", fontsize=17, linespacing=1.05)
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.05, len(data) - 0.02)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Per-cell response on top-50 DEGs")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=MEASURED_FILL, edgecolor="#595959", label="Measured")] + \
              [Line2D([], [], color=METHOD[k][1], lw=4, label=METHOD[k][0]) for k, _ in keys[::-1]]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, handlelength=1.4)
    save(plt, fig, out, "04_effect_ridges",
         f"Whole distributions at held-out doses: per-cell response along each condition's top-50 DEG direction, "
         f"measured (grey) vs generated (lines, 3 seeds pooled). The {n} test conditions with the strongest measured "
         "response, where methods separate; weak responders overlap for every method.")


# ---- 05: condition response embedding geometry -------------------------------------------------------
def fig_embedding_path(plt, teacher_dir: Path, out: Path) -> None:
    v = pd.read_csv(teacher_dir / "vectors.csv")
    path = pd.read_csv(teacher_dir / "path.csv")
    fig, ax = plt.subplots(figsize=(8.4, 6.8))
    for _, g in v[v.split != "control"].groupby("drug"):
        g = g.sort_values("dose")
        ax.plot(g.c1, g.c2, color="#BDBDBD", lw=1.2, zorder=1)
    ax.plot(path.c1, path.c2, color="black", lw=3, ls=(0, (5, 3)), zorder=2)
    real = v[v.split.isin(["train", "val", "test"])]
    doses = sorted(real.dose.unique())
    from matplotlib.lines import Line2D
    handles = []
    for d, color in zip(doses, DOSE_RAMP[-len(doses):]):
        part = real[real.dose == d]
        ax.scatter(part.c1, part.c2, s=120, color=color, edgecolors="black", linewidths=0.8, zorder=3)
        handles.append(Line2D([], [], marker="o", ls="none", markersize=12, markerfacecolor=color,
                              markeredgecolor="black", label=dose_text(d)))
    ctrl = v[v.split == "control"]
    if len(ctrl):
        ax.scatter(ctrl.c1, ctrl.c2, s=380, marker="*", color="black", zorder=4)
        handles.insert(0, Line2D([], [], marker="*", ls="none", markersize=19, color="black", label="Vehicle"))
    handles.append(Line2D([], [], color="black", lw=3, ls=(0, (5, 3)), label="Fitted path"))
    ax.set_xlabel("Embedding coordinate 1")
    ax.set_ylabel("Embedding coordinate 2")
    ax.legend(handles=handles, loc="best")
    save(plt, fig, out, "05_embedding_path",
         "Condition response embedding (held-out-dose panel), first two coordinates. Dots = conditions, coloured by "
         "dose; grey lines = each drug's embedding across doses; dashed = one fitted curve that holds 92% of the "
         "embedding's variance. The embedding matches measured means at training doses (r ≥ 0.97), so this geometry is "
         "mostly the data's.")


# ---- 06-09: standard benchmarks, relative to vehicle ------------------------------------------------
def paper_entries(table: str, keep: list[str], vehicle: pd.Series) -> list[dict]:
    rows = json.loads((REPO / "configs" / "doloris_paper_tables.json").read_text())[table]["rows"]
    out = []
    for name in keep:
        if name not in rows:
            continue
        vals = np.array([float(t.split("±")[0]) for t in rows[name]] + [np.nan])  # raw, as published; no MMD²
        label, color, marker, face = PUB[name]
        out.append(entry(label, vals, color=color, marker=marker, face=face))
    return out


def fig_sciplex(plt, std_root: Path, out: Path, split: str) -> None:
    cols = DOL_COLS + ["mmd2"]  # the report's ten metrics; published rows have no MMD² (left blank)
    per = seed_mean(std_root / "scores" / f"{split}.jsonl", cols)
    vehicle = per.loc["vehicle"].mean()
    ours, n = raw_entry(per, STD_OURS, "vehicle", cols, "ours", big=True)
    dol, _ = raw_entry(per, "doloris_bestval", "vehicle", cols, "DOLORIS (retrained)",
                          color=METHOD["doloris"][1], marker="D", face="full")
    if split == "test":
        name, table, keep, width = "06_sciplex_unseen_combos", "table1", ["DOLORIS", "biolord", "chemCPA", "CPA", "GraphVCI"], 13.0
    else:
        name, table, keep, width = "07_sciplex_unseen_drugs", "table2", ["DOLORIS", "chemCPA", "GraphVCI"], 11.5
    retrained = retrained_baselines(per, "vehicle", cols, suffix="")
    if retrained:  # retrained baselines on the same conditions replace the extra published rows; published DOLORIS stays
        keep = ["DOLORIS"]
    pub = paper_entries(table, keep, vehicle)
    entries = [ours, dol, *retrained, *pub]
    for e in entries[1:]:
        print(f"  {e['label']}: " + " ".join(f"{v:.2f}" for v in e["values"]), flush=True)
    veh = ref_values(per, "vehicle", STD_OURS, cols)
    fig, ax = metric_panels(plt, DOL_GROUPS + [("", ["mmd2"])], entries, "vehicle cells", veh, width=width, height=5.6, ncol=3)
    dol_pub = pub[0]["values"]
    wins = int((ours["values"] < dol_pub).sum())
    best_pub = np.minimum.reduce([e["values"] for e in pub])
    print(f"{name}: Ours/vehicle {np.round(ours['values'] / veh, 2).tolist()}; lower than published DOLORIS on {wins}/9, "
          f"than every published row on {int((ours['values'] < best_pub).sum())}/9", flush=True)
    what = "unseen drug-cell-dose combinations" if split == "test" else "conditions of the 9 unseen drugs"
    caveat = ("Published rows are copied from DOLORIS (ICLR 2026) Table 1, scored on their own random 30% draw, "
              "which is not released: they are on different conditions and only roughly comparable."
              if split == "test" else
              "Published rows are copied from DOLORIS (ICLR 2026) Table 2, on the same 9 held-out drugs (chemCPA's "
              "split) but with their own control draws.")
    arm = "with target annotation" if STD_OURS == "ours_v2_cal_cv" else "structure only"
    extra = (" " + " and ".join(e["label"].split(" (")[0] for e in retrained) + " are retrained here on the same "
             "conditions with their own recipes, without the centring calibration that Ours and DOLORIS use; "
             f"Ours is lowest of all retrained models on {int((ours['values'] < np.minimum.reduce([e['values'] for e in [dol, *retrained]])).sum())}/{len(cols)}."
             if retrained else "")
    save(plt, fig, out, name,
         f"sci-Plex 3 standard benchmark, {n} {what}. Mean error over conditions in raw values, one axis per "
         f"metric; dashed line: 100 vehicle cells (predicting no drug effect). Ours ({arm}) and DOLORIS retrained here: 95% bootstrap CI over "
         f"conditions. Ours is lower than published DOLORIS on {wins}/9 metrics.{extra} {caveat}")


TAHOE_HEIGHT = {"test": float(os.environ.get("POSTER_TAHOE_H_DOSE", 5.0)),
                "ood": float(os.environ.get("POSTER_TAHOE_H_DRUG", 5.3))}


def fig_tahoe(plt, tahoe_root: Path, out: Path, split: str) -> None:
    cols = DOL_COLS + ["mmd2"]
    per = seed_mean(tahoe_root / "scores" / f"{split}.jsonl", cols)
    ours, n = raw_entry(per, TAHOE_OURS, "vehicle", cols, "ours", big=True)
    # Tahoe has no published rows, so legend labels stay bare (the poster footer says baselines are retrained here)
    dol, _ = raw_entry(per, TAHOE_DOLORIS, "vehicle", cols, "DOLORIS", color=METHOD["doloris"][1],
                          marker="D", face="full")
    groups = DOL_GROUPS + [("", ["mmd2"])]
    entries = [ours, dol, *retrained_baselines(per, "vehicle", cols, suffix="")]
    tm = None
    if TAHOE_TRAINMEAN in set(per.index.get_level_values(0)):  # reference, not a generator: grey, open marker
        tm, _ = raw_entry(per, TAHOE_TRAINMEAN, "vehicle", cols, "trainMean", color=REFERENCE,
                             marker="s", face="none")
        entries.append(tm)
    # one legend row; unseen drugs is drawn taller so it fills its poster row (beside the 12-metric sci-Plex plot)
    veh = ref_values(per, "vehicle", TAHOE_OURS, cols)
    fig, ax = metric_panels(plt, groups, entries, "vehicle cells", veh, width=12.0, height=TAHOE_HEIGHT[split],
                            ncol=3)
    name = "08_tahoe_heldout_dose" if split == "test" else "09_tahoe_unseen_drugs"
    order = [m for _, ms in groups for m in ms]
    lower = int((ours["hi"] < dol["lo"]).sum())
    print(f"{name}: Ours/vehicle " + ", ".join(f"{m} {v:.2f}" for m, v in zip(order, ours["values"] / veh)) +
          f"; DOLORIS/vehicle " + ", ".join(f"{v:.2f}" for v in dol["values"] / veh), flush=True)
    what = "held-out-dose conditions (0.5 µM of drugs seen at 0.05 and 5 µM)" if split == "test" else \
        "conditions of 38 unseen drugs"
    above = [TICK[m] for m, v, r in zip(order, ours["values"], veh) if v >= r]
    tm_note = ""
    if tm is not None:
        src = "the same drug's mean at its training doses" if split == "test" else \
            "the cell line's mean over all training drugs"
        beats = [f"{(g + ' ') if g else ''}{TICK[m]}" for g, ms in groups for m in ms
                 if tm["values"][order.index(m)] < ours["values"][order.index(m)]]
        print(f"  trainMean/vehicle " + ", ".join(f"{v:.2f}" for v in tm["values"] / veh) +
              f"; below Ours on {len(beats)}/{len(order)}: {beats}", flush=True)
        tm_note = (f" trainMean (grey, scPerturBench's reference) samples around {src} with control spread; "
                   + (f"it is below Ours on {len(beats)}/{len(order)} metrics ({', '.join(beats)})." if beats
                      else "Ours is below it on every metric."))
    save(plt, fig, out, name,
         f"Tahoe-100M (5 cell lines), {n} {what}. Mean error over conditions in raw values, one axis per metric; "
         f"dashed line: vehicle cells from the same plate (predicting no effect); 95% bootstrap CI over conditions; both models trained here with the "
         f"same centring calibration. CIs of Ours and DOLORIS separate on {lower}/{len(order)} metrics."
         + (f" Ours is not below the vehicle on: {', '.join(above)}." if above else "") + tm_note)


# ---- 10, 11: why unseen drugs are hard ---------------------------------------------------------------
def fig_noise_share(plt, data_dir: Path, out: Path) -> None:
    d = pd.read_csv(data_dir / "noise_share.csv")
    cats = [("sci-Plex 3", "train", "Train"), ("sci-Plex 3", "test", "Unseen\ncombos"),
            ("sci-Plex 3", "ood", "Unseen\ndrugs"), ("Tahoe-100M", "train", "Train"),
            ("Tahoe-100M", "test", "Held-out\ndose"), ("Tahoe-100M", "ood", "Unseen\ndrugs")]
    fig, ax = plt.subplots(figsize=(10.0, 6.4))
    pos, labels, meds = [], [], {}
    x = 0.0
    for i, (ds, sp, lab) in enumerate(cats):
        if i == 3:
            x += 0.8
        v = d[(d.dataset == ds) & (d.split == sp)].noise_share.to_numpy()
        if not len(v):
            continue
        color = "#404040" if sp == "ood" else "#A6A6A6"
        ax.boxplot([np.clip(v, 0, 1.5)], positions=[x], widths=0.6, whis=(5, 95), showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=color, edgecolor="black", lw=1.5), medianprops=dict(color="white" if sp == "ood" else "black", lw=3),
                   whiskerprops=dict(lw=1.5), capprops=dict(lw=1.5))
        med = float(np.median(v))
        meds[(ds, sp)] = med
        ax.text(x, min(np.percentile(v, 95), 1.1) + 0.02, f"{med:.2f}", ha="center", va="bottom", fontsize=18)
        pos.append(x)
        labels.append(lab)
        x += 1.0
    ax.set_xticks(pos, labels)
    ax.tick_params(axis="x", length=0)
    for ds, c in (("sci-Plex 3", np.mean(pos[:3])), ("Tahoe-100M", np.mean(pos[3:]))):
        ax.text(c, -0.17, ds, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=20, fontweight="bold")
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Noise share of measured response")
    save(plt, fig, out, "10_noise_share",
         "Share of each condition's measured mean shift that is sampling noise, Σ var(mean) / ‖shift‖² (box: "
         "quartiles, whiskers 5-95%, number = median). On sci-Plex 3 the training responses are "
         f"{meds.get(('sci-Plex 3', 'train'), np.nan):.0%} noise but the unseen drugs only "
         f"{meds.get(('sci-Plex 3', 'ood'), np.nan):.0%}, so response size learned from training drugs under-predicts "
         "them. Tahoe's training responses are mostly signal (median "
         f"{meds.get(('Tahoe-100M', 'train'), np.nan):.2f}), so this explanation is specific to sci-Plex 3.")


def fig_unseen_drug_direction(plt, data_dir: Path, out: Path) -> None:
    sh = pd.read_json(data_dir / "sciplex_ood_shifts.jsonl", lines=True)
    an = pd.read_csv(data_dir / "analogue_ood.csv").set_index("drug")
    by = sh.groupby(["method", "drug", "condition"]).cos.mean().groupby(["method", "drug"]).mean()
    ours = by.loc[STD_OURS]
    dol = by.loc["doloris_bestval"]
    drugs = ours.sort_values(ascending=False).index.tolist()
    y = np.arange(len(drugs))[::-1]
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    ax.axvline(0, color="black", lw=1.2, zorder=1)
    series = [("Best training drug (hindsight)", an.loc[drugs, "best_cos"], REFERENCE, "o", "none", 0.0),
              ("Chemical nearest neighbour", an.loc[drugs, "chem_nn_cos"], "#000000", "s", "none", 0.0),
              ("DOLORIS (retrained)", dol.loc[drugs], METHOD["doloris"][1], "D", "full", 0.0)]
    have = set(by.index.get_level_values(0))
    for key, method in BASELINE_RUNS.items():  # retrained CellFlow / chemCPA, once collected
        if method in have:
            series.append((f"{METHOD[key][0]} (retrained)", by.loc[method].reindex(drugs), METHOD[key][1],
                           METHOD[key][2], "full", 0.0))
    series.append(("Ours", ours.loc[drugs], OURS, "o", "full", 0.0))
    for i, d in enumerate(drugs):
        ax.plot([an.loc[d, "chem_nn_cos"], an.loc[d, "best_cos"]], [y[i]] * 2, color="#D0D0D0", lw=6, zorder=0,
                solid_capstyle="round")
    for label, vals, color, marker, face, _ in series:
        ax.scatter(vals, y, s=230 if label == "Ours" else 160, marker=marker, zorder=4 if label == "Ours" else 3,
                   facecolors=color if face == "full" else "white", edgecolors=color if face != "full" else "white",
                   linewidths=2.4 if face != "full" else 1.0)
    for yi, v in zip(y, ours.loc[drugs]):  # Ours' cosine, printed at the right edge
        ax.text(1.03, yi, f"{v:.2f}", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=20,
                color=OURS, fontweight="bold")
    ax.text(1.03, len(drugs) - 0.45, "Ours", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            fontsize=18, color="#404040")
    ax.set_yticks(y, drugs)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.15, 1.0)
    ax.set_ylim(-0.6, len(drugs) - 0.4)
    ax.set_xlabel("Cosine, predicted vs measured response")
    ax.legend(handles=[legend_handle(s[0], s[2], s[3], s[4]) for s in series[::-1]], loc="lower center",
              bbox_to_anchor=(0.45, 1.0), ncol=2 if len(series) <= 4 else 3, columnspacing=0.8)
    n_good = int((ours > 0.5).sum())
    save(plt, fig, out, "11_unseen_drug_direction",
         f"sci-Plex 3 unseen drugs: cosine between the predicted and measured mean shift from vehicle, averaged over "
         f"each drug's 12 conditions (3 cell lines × 4 doses). Ours mean {ours.mean():.2f} (DOLORIS {dol.mean():.2f}); "
         f"above 0.5 for {n_good}/{len(drugs)} drugs. Open markers copy a training drug's measured response: its Uni-Mol "
         "nearest neighbour (what structure retrieval gives) and the best training drug picked with hindsight (an upper "
         "reference). A good analogue exists for most drugs; finding it from structure is the bottleneck.")


# ---- main -------------------------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(REPO / "results" / "poster" / "fig"))
    p.add_argument("--data", default=str(REPO / "results" / "poster" / "data"))
    p.add_argument("--interp-root", default=str(REPO / "results" / "interp"))
    p.add_argument("--std-root", default=str(REPO / "results" / "standard"))
    p.add_argument("--tahoe-root", default=str(REPO / "results" / "tahoe" / "bench"))
    p.add_argument("--only", nargs="*", default=None)
    a = p.parse_args(argv)
    out, data = Path(a.out), Path(a.data)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(a.interp_root)
    dose_dir, teacher_dir = root / "figures" / "dose", root / "figures" / "teacher"
    panel_dir = root / "figures" / f"{ARM}_test"
    std, tahoe = Path(a.std_root), Path(a.tahoe_root)
    jobs = {
        "00_motivation": lambda plt: fig_motivation(plt, REPO / "results" / "doloris" / "scores" / "test.jsonl", out),
        "01_dose_gain": lambda plt: fig_dose_gain(plt, dose_dir, out),
        "12_case_dose": lambda plt: fig_case(plt, data, out, "dose"),
        "12_case_drug": lambda plt: fig_case(plt, data, out, "drug"),
        "02_dose_case": lambda plt: fig_dose_case(plt, dose_dir, out),
        "03_heldout_dose_metrics": lambda plt: fig_heldout_dose_metrics(plt, REPO / "results" / "doloris" / "scores" / "test.jsonl", out),
        "04_effect_ridges": lambda plt: fig_effect_ridges(plt, panel_dir, out),
        "05_embedding_path": lambda plt: fig_embedding_path(plt, teacher_dir, out),
        "06_sciplex_unseen_combos": lambda plt: fig_sciplex(plt, std, out, "test"),
        "07_sciplex_unseen_drugs": lambda plt: fig_sciplex(plt, std, out, "ood"),
        "08_tahoe_heldout_dose": lambda plt: fig_tahoe(plt, tahoe, out, "test"),
        "09_tahoe_unseen_drugs": lambda plt: fig_tahoe(plt, tahoe, out, "ood"),
        "10_noise_share": lambda plt: fig_noise_share(plt, data, out),
        "11_unseen_drug_direction": lambda plt: fig_unseen_drug_direction(plt, data, out),
    }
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
    cap = out / "captions.md"
    old = {}
    if cap.exists():  # keep captions of figures not redrawn this run
        for block in cap.read_text().split("\n## ")[1:]:
            k, _, v = block.partition("\n")
            old[k.strip()] = v.strip()
    old.update(CAPTIONS)
    cap.write_text("# Poster figure captions (suggested text and caveats)\n\n" +
                   "\n\n".join(f"## {k}\n{old[k]}" for k in sorted(old)) + "\n")
    if failed:
        raise SystemExit("failed figures:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main()
