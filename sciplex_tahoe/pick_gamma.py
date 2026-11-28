"""Choose the calibration gamma on `val` with a rule fixed before looking: the gamma whose ten metrics
(DOLORIS's nine + MMD²), each divided by its value at gamma = 0 (no calibration), have the lowest mean.

Reads <root>/diagnose/calibrate_<method>_cv.jsonl (sciplex_standard.calibrate --centre), writes
<root>/diagnose/gamma_<method>.json and prints the chosen gamma (the last line of stdout).

usage: python -m sciplex_tahoe.pick_gamma --root results/tahoe/bench --method ours_v2s
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from sciplex_doloris.metrics import COLUMNS

METRICS = COLUMNS + ["mmd2"]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--method", required=True)
    a = p.parse_args(argv)
    df = pd.read_json(a.root / "diagnose" / f"calibrate_{a.method}_cv.jsonl", lines=True)
    df = df[df.split == "val"]
    per = df.groupby(["gamma", "condition"])[METRICS].mean().groupby("gamma").mean()
    if 0.0 not in per.index:
        raise SystemExit("the sweep needs gamma = 0 as the reference")
    rel = per / per.loc[0.0]
    score = rel.mean(1)
    gamma = float(score.idxmin())
    out = {"rule": "argmin over gamma of mean_m(metric_m(gamma) / metric_m(0)) on val, metrics = DOLORIS nine + MMD2",
           "method": a.method, "chosen_gamma": gamma, "score": score.round(5).to_dict(),
           "val_means": per.round(5).to_dict(orient="index")}
    (a.root / "diagnose" / f"gamma_{a.method}.json").write_text(json.dumps(out, indent=1, default=str))
    print(rel.round(4).assign(mean=score.round(4)).to_string())
    print(gamma)


if __name__ == "__main__":
    main()
