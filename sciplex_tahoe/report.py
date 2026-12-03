"""Tables for the Tahoe-100M benchmark from the saved scores (no model, no expression matrix).

Reads <root>/scores/{test,ood}.jsonl written by `sciplex_standard.evaluate score` and
<root>/diagnose/condition_shifts.csv written by `sciplex_tahoe.prep`, and writes <root>/report.md:

  * held-out dose (split "test": 0.5 uM of 102 drugs whose 0.05 and 5 uM are in training) and unseen
    drugs (split "ood": 38 drugs, every dose): DOLORIS's nine metrics + MMD², mean ± SD over
    conditions (seeds averaged per condition), with the references (plate-matched vehicle cells, and
    the condition's other plate where it has one);
  * the same by response strength: conditions in thirds of their measured signal, the RMS mean shift
    from the plate-matched DMSO cells with the sampling noise of that mean removed in quadrature. Many
    Tahoe drugs barely move the cells, and there every method ties with "no effect";
  * paired differences against REF (Ours): Δ = other − REF, bootstrap 95% CI resampling drug-dose wells, and the
    number of conditions where REF is lower.

usage: python -m sciplex_tahoe.report --root results/tahoe/bench [--ref ours_v2s]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sciplex_doloris.metrics import COLUMNS
from sciplex_standard.evaluate import table

LABELS = {"replicate": "Other plate (cross-plate floor)", "vehicle": "Vehicle cells, same plate (no drug effect)",
          "trainmean": "trainMean: training mean, control spread"}
SPLITS = (("test", "Held-out dose (0.5 µM of drugs seen at 0.05 and 5 µM)"),
          ("ood", "Unseen drugs (every dose)"))
KEY_METRICS = ["rmse_de20", "edist_all", "edist_de20", "emd_de20", "mmd2"]


def strength(root: Path) -> pd.Series:
    c = pd.read_csv(root / "diagnose" / "condition_shifts.csv").set_index("key")
    sig = np.sqrt(np.maximum(c.shift_rms_plate_ctrl ** 2 - c.sampling_rms ** 2, 0.0))
    return sig.rename("signal_rms")


def well_of(condition: str) -> str:
    """The drug-dose well a condition was measured in: every cell line of a drug and dose shares one well
    (Tahoe pools 50 lines per well), so conditions of one well are not independent (arXiv 2611.01604)."""
    return condition.split("|", 1)[1]


def cluster_ci(d: pd.Series, rng, n_boot: int = 5000) -> tuple[float, float]:
    """95% bootstrap CI of the mean of d over conditions, resampling whole drug-dose wells."""
    g = d.groupby(d.index.map(well_of))
    sums, counts = g.sum().to_numpy(), g.size().to_numpy()
    idx = rng.integers(0, len(sums), (n_boot, len(sums)))
    boots = sums[idx].sum(1) / counts[idx].sum(1)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def paired(df: pd.DataFrame, ref: str, others: list[str], metrics: list[str]) -> list[str]:
    rng = np.random.default_rng(0)
    per = lambda m, c: df[df.method == m].groupby("condition")[c].mean()
    out = ["| metric | " + " | ".join(others) + " |", "|---" * (len(others) + 1) + "|"]
    for c in metrics:
        cells = []
        r = per(ref, c)
        for o in others:
            x = per(o, c)
            conds = r.index.intersection(x.index)
            d = x[conds] - r[conds]
            lo, hi = cluster_ci(d, rng)
            cells.append(f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] {int((d > 0).sum())}/{len(d)}")
        out.append(f"| {c} | " + " | ".join(cells) + " |")
    return out


def report(root: Path, ref: str) -> str:
    sig = strength(root)
    md = ["# Tahoe-100M benchmark (5 cell lines, plate-matched controls)", "",
          "Subset v1 (A549, SW480, PANC-1, A498, A-172), split v1, controls matched by plate "
          "(docs/tahoe/README.md). DOLORIS's metrics + MMD² in the spec PCA; lower is better; "
          "100 generated cells per condition against up to 300 measured. Mean ± SD over conditions, each "
          "condition averaged over seeds.", ""]
    for split, title in SPLITS:
        path = root / "scores" / f"{split}.jsonl"
        if not path.exists():
            md += [f"## {title}", "", f"_no scores yet ({path})_", ""]
            continue
        df = pd.DataFrame([json.loads(l) for l in path.open()])
        gen = sorted(m for m in df.method.unique() if m not in LABELS)
        methods = gen + [m for m in LABELS if m in set(df.method)]
        md += [f"## {title} ({df.condition.nunique()} conditions)", "", *table(df, methods, LABELS, None), ""]
        others = [m for m in methods if m != ref]
        if ref in gen:
            md += [f"Paired against {ref}: Δ = other − {ref} (> 0 favours {ref}), [95% bootstrap CI resampling "
                   f"drug-dose wells, since a well holds all five lines], conditions where {ref} is lower. The cross-plate row covers only the "
                   "conditions measured on two plates.", "", *paired(df, ref, others, COLUMNS + ["mmd2"]), ""]
        conds = pd.Series(df.condition.unique())
        s = sig.reindex(conds.to_numpy())
        third = pd.qcut(s.rank(method="first"), 3, labels=["weak", "middle", "strong"])
        tier = dict(zip(conds, third))
        df["tier"] = df.condition.map(tier)
        rows = []
        for t in ("weak", "middle", "strong"):
            sub = df[df.tier == t]
            r = {"third": t, "conditions": sub.condition.nunique(),
                 "signal_rms": float(s[third.to_numpy() == t].median())}
            for m in methods:
                per = sub[sub.method == m].groupby("condition")[KEY_METRICS].mean()
                for c in KEY_METRICS:
                    r[f"{m}:{c}"] = per[c].mean()
            rows.append(r)
        tab = pd.DataFrame(rows)
        md += [f"### By response strength (median signal RMS per third)", "",
               "| metric | method | " + " | ".join(f"{r['third']} ({r['conditions']}, {r['signal_rms']:.3f})"
                                               for r in rows) + " |", "|---|---" + "|---" * len(rows) + "|"]
        for c in KEY_METRICS:
            for m in methods:
                md.append(f"| {c} | {LABELS.get(m, m)} | " + " | ".join(f"{v:.4f}" for v in tab[f"{m}:{c}"]) + " |")
        if ref in gen:
            strong = df[df.tier == "strong"]
            md += ["", f"Strong third only, paired against {ref}:", "",
                   *paired(strong, ref, [o for o in others if o != "replicate"], KEY_METRICS)]
        md.append("")
    return "\n".join(md) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--ref", default="ours_v2s")
    a = p.parse_args(argv)
    text = report(a.root, a.ref)
    (a.root / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
