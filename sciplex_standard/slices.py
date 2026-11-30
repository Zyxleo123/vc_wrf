"""Mean-level metrics and the held-out-dose slice of the standard benchmark, from saved predictions.

Two additions to report.md, neither retrains anything:

1. Mean-level metrics, the convention of chemCPA, CPA and biolord. Per condition, from the mean
   over the generated cells (p) and over the measured cells (t) of each gene, and the mean of all
   vehicle cells of the cell line (c):
     r2_all, r2_de50      R² of t by p across genes (sklearn r2_score(t, p)), all genes / the
                          condition's 50 DEGs (`lincs_DEGs`, the set chemCPA scores)
     pdelta_all, _de50    Pearson r across genes between the predicted change p - c and the
                          measured change t - c
   Higher is better for all four. R² of the raw means is dominated by each gene's baseline level,
   so a prediction of "no effect" already scores near 1 on all genes; the vehicle row shows how
   much of it is free. Pearson on the change from control is the check that the predicted effect
   points the right way.

2. Held-out dose. Table 1's conditions (a random 30% of drug x cell line x dose) are grouped by
   what training holds for the same drug in the same cell line, on that drug's own dose grid:
     interpolation   both neighbouring doses in training (middle doses only)
     end dose        lowest or highest dose, its one neighbour in training (extrapolation in dose)
     one-sided       a middle dose with exactly one neighbour in training
     non-adjacent    the drug is in training for this line, but at no neighbouring dose
     unseen in line  the drug is not in training for this cell line at any dose
   Many conditions barely move the cells, and there every method ties with "no effect", so each
   condition also gets its response strength: signal_rms = sqrt(max(shift² - noise², 0)), shift =
   RMS over genes of t - c, noise = RMS sampling error of t (sqrt(mean_g var_g / n)).

Stage `extract` (CPU, needs the expression matrix and the prediction files) writes
  <root>/means/<method>/seed_<s>/<split>.npz   per-condition means of the generated cells (cached)
  <root>/scores/<split>_mean.jsonl              rows {method, seed, condition, r2_*, pdelta_*}
  <root>/scores/<split>_conditions.csv          dose status, n_cells, shift / noise / signal RMS
and `report_lines` turns those (and <split>.jsonl from `evaluate score`) into markdown, so the
tables can be redrawn without touching the predictions.

usage: python -m sciplex_standard.slices extract --splits test ood
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from sciplex_doloris.metrics import COLUMNS

from .data import DEFAULT_FILE, StdData
from .evaluate import N_REF, ROOT

N_DE = 50
MEAN_COLUMNS = ["r2_all", "r2_de50", "pdelta_all", "pdelta_de50"]
HIGHER = set(MEAN_COLUMNS)
HEADS = {"r2_all": "R² all", "r2_de50": "R² DE50", "pdelta_all": "Pearson Δ all", "pdelta_de50": "Pearson Δ DE50"}
STATUS = [("interpolation", "both neighbouring doses in training"),
          ("end_dose", "end dose, its neighbour in training"),
          ("one_sided", "middle dose, one neighbour in training"),
          ("non_adjacent", "only non-neighbouring doses in training"),
          ("unseen_in_line", "drug not in training for this cell line")]
KEY_METRICS = ["rmse_all", "rmse_de20", "edist_de20", "mmd2", "r2_de50", "pdelta_de50"]
LABELS = {"replicate": "Replicate well (noise floor)", "vehicle": "Vehicle cells (no drug effect)"}


# ---------------------------------------------------------------- metrics from means

def r2(t: np.ndarray, p: np.ndarray) -> float:
    t, p = np.asarray(t, np.float64), np.asarray(p, np.float64)
    ss_tot = ((t - t.mean()) ** 2).sum()
    return float(1 - ((t - p) ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan")


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float64) - np.mean(a), np.asarray(b, np.float64) - np.mean(b)
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def mean_metrics(t: np.ndarray, p: np.ndarray, c: np.ndarray, de: list[int]) -> dict:
    de = list(de[:N_DE])
    return {"r2_all": r2(t, p), "r2_de50": r2(t[de], p[de]),
            "pdelta_all": pearson(p - c, t - c), "pdelta_de50": pearson(p[de] - c[de], t[de] - c[de])}


# ---------------------------------------------------------------- condition table

def dose_status(data: StdData, keys: list[str]) -> dict[str, str]:
    cond = data.cond
    out = {}
    for k in keys:
        c = cond.loc[k]
        same = cond[(cond.cell_type == c.cell_type) & (cond.drug == c.drug)]
        grid = sorted(same.dose_val.unique())
        train = set(same.dose_val[same.split == "train"])
        i = grid.index(c.dose_val)
        nb = [grid[j] for j in (i - 1, i + 1) if 0 <= j < len(grid)]
        n_tr = sum(d in train for d in nb)
        if not train:
            out[k] = "unseen_in_line"
        elif n_tr == 0:
            out[k] = "non_adjacent"
        elif len(nb) == 1:
            out[k] = "end_dose"
        else:
            out[k] = "interpolation" if n_tr == 2 else "one_sided"
    return out


# ---------------------------------------------------------------- extract stage

def pred_means(path: Path, cache: Path, genes: list[str], keys: list[str]) -> np.ndarray:
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        z = np.load(cache, allow_pickle=False)
        if list(z["conditions"]) == keys and list(z["genes"]) == genes:
            return z["mean"]
    from .evaluate import read_cells
    cells = read_cells(path, genes)
    missing = [k for k in keys if k not in cells]
    if missing:
        raise SystemExit(f"{path}: no cells for {len(missing)} conditions, e.g. {missing[:3]}")
    m = np.stack([cells[k].mean(0, dtype=np.float64) for k in keys]).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npz")
    np.savez(tmp, mean=m, conditions=np.array(keys), genes=np.array(genes))
    tmp.rename(cache)
    return m


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.rename(path)


def extract(data: StdData, split: str, root: Path) -> None:
    keys = data.keys(split)
    X, obs = data.X, data.obs
    ctrl_mean = {ct: X[data.ctrl_idx(ct)].mean(0, dtype=np.float64) for ct in data.cell_types}
    status = dose_status(data, keys)
    true, crow, recs = {}, {}, []
    for k in keys:
        x = X[data.idx(k)].astype(np.float64)
        c = ctrl_mean[data.cond.loc[k, "cell_type"]]
        true[k], crow[k] = x.mean(0), c
        shift = float(np.sqrt(((true[k] - c) ** 2).mean()))
        noise = float(np.sqrt((x.var(0, ddof=1) / len(x)).mean()))
        cd = data.cond.loc[k]
        recs.append({"condition": k, "cell_type": cd.cell_type, "drug": cd.drug, "dose_nM": cd.dose_nM,
                     "n_cells": int(cd.n_cells), "dose_status": status[k], "shift_rms": shift, "noise_rms": noise,
                     "signal_rms": float(np.sqrt(max(shift ** 2 - noise ** 2, 0.0)))})
    rows = []
    for pred_path in sorted((root / "preds").glob(f"*/seed_*/{split}.h5ad")):
        method, seed_dir = pred_path.parent.parent.name, pred_path.parent.name
        seed = int(seed_dir.split("_")[1])
        m = pred_means(pred_path, root / "means" / method / seed_dir / f"{split}.npz", data.genes, keys)
        rows += [{"method": method, "seed": seed, "condition": k, **mean_metrics(true[k], m[i], crow[k], data.de[k])}
                 for i, k in enumerate(keys)]
        print(f"{split}: {method} seed {seed}", flush=True)
    for k in keys:  # the same references as evaluate.score: the same 100 vehicle cells, and one well vs the other
        rng = np.random.default_rng([zlib.crc32(k.encode()), 1])
        veh = X[np.sort(rng.choice(data.ctrl_idx(data.cond.loc[k, "cell_type"]), N_REF, replace=False))]
        rows.append({"method": "vehicle", "seed": 0, "condition": k,
                     **mean_metrics(true[k], veh.mean(0, dtype=np.float64), crow[k], data.de[k])})
        idx = data.idx(k)
        reps = [idx[obs.replicate.to_numpy()[idx] == r] for r in ("rep1", "rep2")]
        if min(len(r) for r in reps) >= 2:
            a, b = (X[r].mean(0, dtype=np.float64) for r in reps)
            one, two = mean_metrics(a, b, crow[k], data.de[k]), mean_metrics(b, a, crow[k], data.de[k])
            rows.append({"method": "replicate", "seed": 0, "condition": k, **{c: (one[c] + two[c]) / 2 for c in one}})
    write_atomic(root / "scores" / f"{split}_mean.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    write_atomic(root / "scores" / f"{split}_conditions.csv", pd.DataFrame(recs).to_csv(index=False))
    df = pd.DataFrame(rows)
    print(df.groupby(["method", "condition"])[MEAN_COLUMNS].mean().groupby("method").mean()
          .to_string(float_format=lambda v: f"{v:.4f}"))
    print(pd.DataFrame(recs).groupby("dose_status").signal_rms.describe().to_string())
    print(f"wrote {split}: {len(rows)} rows, {len(keys)} conditions", flush=True)


# ---------------------------------------------------------------- report

def load(root: Path, split: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    paths = [root / "scores" / f"{split}.jsonl", root / "scores" / f"{split}_mean.jsonl",
             root / "scores" / f"{split}_conditions.csv"]
    if not all(p.exists() for p in paths):
        return None
    read = lambda p: pd.DataFrame([json.loads(l) for l in p.open()])
    df = read(paths[0]).merge(read(paths[1]), on=["method", "seed", "condition"], how="outer")
    return df, pd.read_csv(paths[2]).set_index("condition")


def per_condition(df: pd.DataFrame, m: str, cols: list[str]) -> pd.DataFrame:
    return df[df.method == m].groupby("condition")[cols].mean()  # seeds averaged per condition


def paired(df: pd.DataFrame, ref: str, other: str, metric: str, rng) -> dict:
    """paired_stats with the sign set so that Δ > 0 and n_win always favour ref."""
    from sciplex_analysis.analyze import paired_stats
    sign = -1.0 if metric in HIGHER else 1.0
    piv = lambda m: sign * df[df.method == m].pivot_table(index="condition", columns="seed", values=metric)
    return paired_stats(piv(other), piv(ref), rng, 5000)


def fmt_pair(s: dict) -> str:
    return f"{s['delta_mean']:+.4f} [{s['ci95_low']:+.4f}, {s['ci95_high']:+.4f}] {s['n_win']}/{s['n_conditions']}"


def paired_table(df: pd.DataFrame, ref: str, others: list[str], metrics: list[str]) -> list[str]:
    rng = np.random.default_rng(0)
    out = ["| metric | " + " | ".join(LABELS.get(o, o) for o in others) + " |", "|---" * (len(others) + 1) + "|"]
    for c in metrics:
        out.append(f"| {c} | " + " | ".join(fmt_pair(paired(df, ref, o, c, rng)) for o in others) + " |")
    return out


def tally(df: pd.DataFrame, ref: str, other: str, metrics: list[str]) -> str:
    """Of the metrics: how many favour ref with the CI clear of 0, how many the other, the rest ties."""
    rng = np.random.default_rng(0)
    w = l = 0
    for c in metrics:
        s = paired(df, ref, other, c, rng)
        w += s["ci95_low"] > 0
        l += s["ci95_high"] < 0
    return f"{w} / {l} / {len(metrics) - w - l}"


def strength_thirds(cond: pd.DataFrame, keys) -> pd.Series:
    s = cond.loc[list(keys), "signal_rms"]
    return pd.qcut(s.rank(method="first"), 3, labels=["weak", "middle", "strong"]).astype(str)


def grid(df: pd.DataFrame, groups: dict[str, list[str]], methods: list[str], metrics: list[str], cond) -> list[str]:
    """Rows metric x method, columns condition groups; cells mean over the group's conditions."""
    heads = [f"{g} ({len(ks)}, {cond.loc[ks, 'signal_rms'].median():.3f})" for g, ks in groups.items()]
    out = ["| metric | method | " + " | ".join(heads) + " |", "|---|---" + "|---" * len(heads) + "|"]
    for c in metrics:
        for m in methods:
            per = per_condition(df, m, [c])[c]
            out.append(f"| {c}{' ↑' if c in HIGHER else ''} | {LABELS.get(m, m)} | "
                       + " | ".join(f"{per.reindex(ks).mean():.4f}" for ks in groups.values()) + " |")
    return out


def report_lines(root: Path, ref: str, methods: list[str]) -> list[str]:
    md = []
    refs = [m for m in LABELS]
    # ---- 1. mean-level metrics, both tables
    for split, title in (("test", "Table 1, unseen combinations"), ("ood", "Table 2, OOD drugs")):
        got = load(root, split)
        if got is None:
            continue
        df, cond = got
        shown = [m for m in methods if m in set(df.method)] + [m for m in refs if m in set(df.method)]
        if not md:
            md += ["## Mean-level metrics (chemCPA / CPA / biolord convention)", "",
                   "Per condition, from the mean of the generated cells and of the measured cells: R² across genes "
                   "(sklearn `r2_score(measured, predicted)`) on all genes and on the condition's 50 DEGs, and the "
                   "Pearson correlation across genes of the predicted against the measured change from the cell "
                   "line's vehicle mean. **Higher is better.** R² on all genes is mostly each gene's baseline level: "
                   "the vehicle row predicts no effect and still scores near 1, so read it next to Pearson Δ, which "
                   "a no-effect prediction cannot fake. Mean ± SD over conditions, seeds averaged per condition.", ""]
        md += [f"### {title} ({cond.shape[0]} conditions)", "",
               "| | " + " | ".join(HEADS[c] for c in MEAN_COLUMNS) + " |", "|---" * (len(MEAN_COLUMNS) + 1) + "|"]
        for m in shown:
            per = per_condition(df, m, MEAN_COLUMNS)
            md.append(f"| {LABELS.get(m, m)} | "
                      + " | ".join(f"{per[c].mean():.4f} ± {per[c].std(ddof=1):.4f}" for c in MEAN_COLUMNS) + " |")
        if ref in set(df.method):
            md += ["", f"Paired against {ref}: Δ > 0 favours {ref} (Δ = {ref} − other for these higher-is-better "
                   f"metrics), [95% bootstrap CI over conditions], conditions where {ref} is better.", "",
                   *paired_table(df, ref, [m for m in shown if m != ref], MEAN_COLUMNS)]
        md.append("")
    # ---- 2. held-out dose slice of Table 1
    got = load(root, "test")
    if got is None:
        return md
    df, cond = got
    shown = [m for m in methods if m in set(df.method)] + [m for m in refs if m in set(df.method)]
    groups = {s: sorted(cond.index[cond.dose_status == s]) for s, _ in STATUS}
    groups = {s: ks for s, ks in groups.items() if ks}
    all_metrics = COLUMNS + ["mmd2"] + MEAN_COLUMNS
    md += ["## Held-out dose: Table 1 by what training holds for the same drug in the same cell line", "",
           "Table 1 holds out a random 30% of drug × cell line × dose conditions, so it already contains a dose "
           "setting. Each condition is placed by the training doses of the same drug in the same cell line, on that "
           "drug's dose grid (10 nM – 10 µM):", "",
           "| group | what training holds | conditions | median signal RMS |", "|---|---|---|---|"]
    for s, what in STATUS:
        if s in groups:
            md.append(f"| {s} | {what} | {len(groups[s])} | {cond.loc[groups[s], 'signal_rms'].median():.4f} |")
    md += ["", "Signal RMS = RMS over genes of the measured mean change from vehicle, with the sampling noise of "
           "that mean removed in quadrature. Columns below: group (conditions, median signal RMS). Mean over "
           "conditions, seeds averaged; lower is better except ↑.", "",
           *grid(df, groups, shown, KEY_METRICS, cond), ""]
    if ref in set(df.method):
        others = [m for m in shown if m != ref]
        md += [f"Per group, {ref} against each other row over all {len(all_metrics)} metrics: metrics where {ref} "
               f"is better with the 95% CI clear of 0 / where the other is / ties.", "",
               "| group | conditions | " + " | ".join(LABELS.get(o, o) for o in others) + " |",
               "|---|---" + "|---" * len(others) + "|"]
        for s, ks in groups.items():
            sub = df[df.condition.isin(ks)]
            md.append(f"| {s} | {len(ks)} | " + " | ".join(tally(sub, ref, o, all_metrics) for o in others) + " |")
        md.append("")
    interp = groups.get("interpolation", [])
    if interp:
        third = strength_thirds(cond, interp)
        by = {t: sorted(third.index[third == t]) for t in ("weak", "middle", "strong")}
        md += ["### Interpolation conditions by response strength", "",
               "The interpolation group in thirds of signal RMS. In the weak third the measured change is close to "
               "sampling noise, so every method, and the vehicle cells, should tie there.", "",
               *grid(df, by, shown, KEY_METRICS, cond), ""]
        if ref in set(df.method):
            others = [m for m in shown if m != ref]
            for name, ks in (("All interpolation conditions", interp), ("Strong third of interpolation", by["strong"])):
                md += [f"{name} ({len(ks)}), paired against {ref}: Δ > 0 favours {ref}, [95% bootstrap CI over "
                       f"conditions], conditions where {ref} is better.", "",
                       *paired_table(df[df.condition.isin(ks)], ref, others, all_metrics), ""]
    return md


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["extract"])
    p.add_argument("--splits", nargs="+", default=["test", "ood"])
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--file", default=DEFAULT_FILE)
    a = p.parse_args(argv)
    data = StdData(a.file)
    for split in a.splits:
        extract(data, split, Path(a.root))


if __name__ == "__main__":
    main()
