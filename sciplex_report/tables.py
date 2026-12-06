"""Report tables in raw metric values, written as LaTeX `tabular` bodies, plus numbers.json with every
statistic the report text quotes. Reads saved score files only (no model, no cells).

  tab_dose_sciplex.tex    sci-Plex 3 held-out doses (A549 HDAC panel, 17 test conditions), 12 metrics
  tab_dose_tahoe.tex      Tahoe-100M held-out doses (509 conditions), 10 metrics
  tab_drug_sciplex.tex    sci-Plex 3 standard benchmark, 9 unseen drugs (108 conditions)
  tab_drug_tahoe.tex      Tahoe-100M, 38 unseen drugs (570 conditions)
  tab_combo_sciplex.tex   sci-Plex 3 standard benchmark, 650 unseen drug-dose-cell-line combinations
  numbers.json            row means, counts of metrics on which Ours is lowest, paired bootstrap CIs of
                          (other - Ours), dose-gain medians, case-study distances, embedding mean check

Each cell is the mean over conditions of the seed-averaged score; lower is better. Bold marks the lowest
generator trained here in a column; reference rows (real cells or a non-learned rule) and published rows are
never bold. Paired CIs resample conditions (sci-Plex 3) or drug-dose wells (Tahoe-100M, where one well holds
all five cell lines).

usage: python -m sciplex_report.tables --out vc_11781/tab
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .style import REPO

ARM = "z70_lr3e4_mv10_t"
STD_OURS = os.environ.get("REPORT_STD_OURS", "ours_v2_cal_cv")
STD_OURS_RAW = os.environ.get("REPORT_STD_OURS_RAW", "ours_v2")
STD_OURS_STRUCT = os.environ.get("REPORT_STD_OURS_STRUCT", "ours_v2s_cal_cv")   # structure-only drug descriptor
TAHOE_OURS = os.environ.get("REPORT_TAHOE_OURS", "ours_v2s_cal_cv")
TAHOE_OURS_RAW = os.environ.get("REPORT_TAHOE_OURS_RAW", "ours_v2s")
TAHOE_DOLORIS = os.environ.get("REPORT_TAHOE_DOLORIS", "doloris_bestval_cal_cv")
N_BOOT = 4000

DOL_GROUPS = [("All genes", ["rmse_all", "edist_all", "emd_all"]),
              ("Top-20 DE genes", ["rmse_de20", "edist_de20", "emd_de20"]),
              ("Top-40 DE genes", ["rmse_de40", "edist_de40", "emd_de40"])]
DOL_COLS = [m for _, ms in DOL_GROUPS for m in ms]
HEAD = {"mmd2": r"MMD$^2$", "rmse_mean_deg50": "Top-50", "rmse_mean_program": "Prolif."}
HEAD.update({m: {"rmse": "RMSE", "edist": "E-dist.", "emd": "EMD"}[m.split("_")[0]] for m in DOL_COLS})
PLAIN = {"mmd2": "MMD2", "rmse_mean_deg50": "RMSE top-50", "rmse_mean_program": "RMSE proliferation"}
PLAIN.update({m: f"{g.split(' genes')[0]} {HEAD[m]}" for g, ms in DOL_GROUPS for m in ms})


def seed_mean(path: Path, cols: list[str]) -> pd.DataFrame:
    df = pd.read_json(path, lines=True)
    return df.groupby(["method", "condition"])[cols].mean()


def paired_ci(a: pd.Series, b: pd.Series, cluster=None, seed: int = 0) -> dict:
    """mean(b - a) over shared conditions (positive: a is lower), 95% bootstrap CI, conditions where a is lower."""
    conds = a.index.intersection(b.index)
    d = (b.loc[conds] - a.loc[conds])
    rng = np.random.default_rng(seed)
    if cluster is None:
        v = d.to_numpy()
        idx = rng.integers(0, len(v), (N_BOOT, len(v)))
        boots = v[idx].mean(1)
    else:
        g = d.groupby(d.index.map(cluster))
        sums, counts = g.sum().to_numpy(), g.count().to_numpy()
        idx = rng.integers(0, len(sums), (N_BOOT, len(sums)))
        boots = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"delta": float(d.mean()), "lo": float(lo), "hi": float(hi), "n_lower": int((d > 0).sum()), "n": int(len(d))}


def fmt(v: float, dec: int) -> str:
    return f"{v:.{dec}f}"


def build(name: str, per: pd.DataFrame, groups, rows, out: Path, first_col: str, cluster=None, paper=None) -> dict:
    """rows: (label, method key, kind) with kind in gen | ours | ref | pub; a None entry is a \\midrule."""
    cols = [m for _, ms in groups for m in ms]
    means, n_cond = {}, {}
    for r in rows:
        if r is None:
            continue
        label, key, kind = r
        if kind == "pub":
            # published tables hold the nine DOLORIS metrics in DOL_COLS order (no MMD2)
            means[label] = np.array([paper[key][DOL_COLS.index(m)] if m in DOL_COLS else np.nan for m in cols])
        else:
            means[label] = per.loc[key][cols].mean().to_numpy()
            n_cond[label] = int(len(per.loc[key]))
    gens = [r[0] for r in rows if r and r[2] in ("gen", "ours")]
    best = np.nanmin(np.stack([means[g] for g in gens]), axis=0)
    top = np.nanmax(np.stack([v for v in means.values()]), axis=0)
    dec = [3 if (m.startswith("edist") or t >= 0.1) else 4 for m, t in zip(cols, top)]
    lines = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule"]
    if any(g for g, _ in groups):
        h1, cm, pos = [""], [], 2
        for g, ms in groups:
            h1.append(rf"\multicolumn{{{len(ms)}}}{{c}}{{{g}}}" if g else "" if len(ms) == 1 else rf"\multicolumn{{{len(ms)}}}{{c}}{{}}")
            if g:
                cm.append(rf"\cmidrule(lr){{{pos}-{pos + len(ms) - 1}}}")
            pos += len(ms)
        lines += [" & ".join(h1) + r" \\", "".join(cm)]
    lines.append(first_col + " & " + " & ".join(HEAD[m] for m in cols) + r" \\")
    lines.append(r"\midrule")
    for r in rows:
        if r is None:
            lines.append(r"\midrule")
            continue
        label, key, kind = r
        cells = []
        for j, v in enumerate(means[label]):
            if np.isnan(v):
                cells.append("--")
            elif kind in ("gen", "ours") and np.isclose(v, best[j], rtol=0, atol=1e-12):
                cells.append(rf"\textbf{{{fmt(v, dec[j])}}}")
            else:
                cells.append(fmt(v, dec[j]))
        shown = rf"\textbf{{{label}}}" if kind == "ours" else rf"\textit{{{label}}}" if kind == "pub" else label
        lines.append(shown + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {out / name}.tex", flush=True)

    # statistics for the text
    ours_label = next(r[0] for r in rows if r and r[2] == "ours")
    ours_key = next(r[1] for r in rows if r and r[2] == "ours")
    others = [g for g in gens if g != ours_label and not g.startswith(ours_label)]
    ours = means[ours_label]
    stat = {"n_conditions": n_cond[ours_label], "metrics": cols,
            "means": {k: dict(zip(cols, map(float, v))) for k, v in means.items()},
            "ours_lowest_generator": [PLAIN[m] for j, m in enumerate(cols)
                                      if ours[j] < min(means[g][j] for g in others)],
            "ours_not_lowest_generator": {PLAIN[m]: min(others, key=lambda g: means[g][j]) for j, m in enumerate(cols)
                                          if ours[j] >= min(means[g][j] for g in others)},
            "vs": {}}
    for r in rows:
        if r is None or r[0] == ours_label:
            continue
        label, key, kind = r
        below = [PLAIN[m] for j, m in enumerate(cols) if not np.isnan(means[label][j]) and ours[j] < means[label][j]]
        valid = int((~np.isnan(means[label])).sum())
        entry = {"ours_lower_on": f"{len(below)}/{valid}",
                 "ours_not_lower": [PLAIN[m] for j, m in enumerate(cols)
                                    if not np.isnan(means[label][j]) and ours[j] >= means[label][j]]}
        if kind != "pub":
            ci = {m: paired_ci(per.loc[ours_key][m], per.loc[key][m], cluster) for m in cols}
            entry["ci_excludes_zero_favouring_ours"] = [PLAIN[m] for m in cols if ci[m]["lo"] > 0]
            entry["ci_excludes_zero_against_ours"] = [PLAIN[m] for m in cols if ci[m]["hi"] < 0]
            entry["paired"] = {PLAIN[m]: ci[m] for m in cols}
        stat["vs"][label] = entry
    print(f"  {name}: Ours lowest generator on {len(stat['ours_lowest_generator'])}/{len(cols)}; " +
          "; ".join(f"vs {k}: lower on {v['ours_lower_on']}" for k, v in stat["vs"].items()), flush=True)
    return stat


def paper_rows(table: str) -> dict:
    rows = json.loads((REPO / "configs" / "doloris_paper_tables.json").read_text())[table]["rows"]
    return {k: [float(t.split("±")[0]) for t in v] for k, v in rows.items()}


def dose_numbers() -> dict:
    d = REPO / "results" / "interp" / "figures" / "dose"
    med = pd.read_csv(d / "gain_median.csv")
    med = med[med.axis == "effect"].set_index("model")
    pm = pd.read_csv(d / "gain_paired_median.csv")
    pm = pm[pm.axis == "effect"]
    table = pd.read_csv(d / "gain_by_drug.csv")
    gain = table[(table.axis == "effect") & (table.seed == -1)].pivot(index="drug", columns="model", values="gain")
    names = {"ours": ARM, "cellflow": "base", "chemcpa": "gauss_v1", "replicate": "oracle"}
    out = {"median_gain": {k: float(med.loc[m, "gain"]) for k, m in names.items()},
           "seed_range": {k: [float(med.loc[m, "seed_low"]), float(med.loc[m, "seed_high"])] for k, m in names.items()
                          if k != "replicate"},
           "median_gain_heldout_step": {k: float(med.loc[m, "unseen"]) for k, m in names.items()},
           "n_drugs": int(len(gain)),
           "ours_above_both_on": int((gain[ARM] > gain[["base", "gauss_v1"]].max(1)).sum()),
           "paired_median": {}}
    for k, m in (("cellflow", "base"), ("chemcpa", "gauss_v1")):
        for measure in ("gain", "unseen"):
            r = pm[(pm.ref == m) & (pm.measure == measure)].iloc[0]
            out["paired_median"][f"{measure}_vs_{k}"] = {"delta": float(r.delta), "lo": float(r.ci95_low),
                                                         "hi": float(r.ci95_high)}
    cases = json.loads((d / "gain_cases.json").read_text())
    out["case_drug"] = cases["median"]
    curves = pd.read_csv(d / "curves.csv")
    c = curves[curves.drug == cases["median"]]
    out["case_curve"] = {k: c[c.model == m].groupby("dose").effect.mean().round(2).to_dict()
                         for k, m in {**names, "measured": "measured"}.items() if k != "replicate"}
    return out


def case_numbers(data: Path) -> dict:
    out = {}
    for kind in ("dose", "drug"):
        z = np.load(data / f"case_{kind}.npz")
        out[kind] = {"condition": str(z["condition"]), "drug": str(z["drug"]), "dose_nM": float(z["dose"]),
                     "n_ours_closest": int(z["n_best"]), "n": int(z["n"]),
                     "w1": {m: float(z[f"w1_{m}"]) for m in ("ours", "cellflow", "chemcpa", "doloris") if f"w1_{m}" in z.files}}
        if "cell_type" in z.files:
            out[kind]["cell_type"] = str(z["cell_type"])
    z = np.load(data / "mean_check.npz")
    out["mean_check"] = {"examples": [f"{d} {s:g} nM ({q})" for d, s, q in zip(z["drug"], z["dose"], z["quantile"])],
                         "median_r_embedding": float(np.median(z["r_pred"])), "median_r_interpolation": float(np.median(z["r_adj"])),
                         "embedding_r_higher_on": int((z["r_pred"] > z["r_adj"]).sum()), "n": int(len(z["r_pred"]))}
    m = np.load(data / "method.npz")
    out["basis_fit"] = float(m["fit"])
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(REPO / "vc_11781" / "tab"))
    p.add_argument("--data", default=str(REPO / "results" / "poster" / "data"))
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from sciplex_tahoe.report import well_of
    numbers = {}

    cols = ["mmd2", "rmse_mean_deg50", "rmse_mean_program"] + DOL_COLS
    per = seed_mean(REPO / "results" / "doloris" / "scores" / "test.jsonl", cols)
    groups = [("", ["mmd2"]), ("RMSE of the mean", ["rmse_mean_deg50", "rmse_mean_program"])] + DOL_GROUPS
    numbers["dose_sciplex"] = build("tab_dose_sciplex", per, groups, [
        ("Adjacent-dose mixture", "adjacent", "ref"), None,
        ("CellFlow", "cellflow", "gen"), ("chemCPA", "chemcpa", "gen"), ("DOLORIS", "doloris_v1_bestval", "gen"),
        ("Ours", "ours", "ours")], out, "")

    tcols = DOL_COLS + ["mmd2"]
    tgroups = DOL_GROUPS + [("", ["mmd2"])]
    for split, name in (("test", "dose_tahoe"), ("ood", "drug_tahoe")):
        per = seed_mean(REPO / "results" / "tahoe" / "bench" / "scores" / f"{split}.jsonl", tcols)
        numbers[name] = build(f"tab_{name}", per, tgroups, [
            ("Vehicle cells", "vehicle", "ref"), ("trainMean", "trainmean", "ref"), None,
            ("CellFlow", "cellflow", "gen"), ("chemCPA", "chemcpa", "gen"), ("DOLORIS", TAHOE_DOLORIS, "gen"),
            ("Ours, uncalibrated", TAHOE_OURS_RAW, "gen"), ("Ours", TAHOE_OURS, "ours")], out, "", cluster=well_of)

    for split, name, table in (("ood", "drug_sciplex", "table2"), ("test", "combo_sciplex", "table1")):
        per = seed_mean(REPO / "results" / "standard" / "scores" / f"{split}.jsonl", tcols)
        numbers[name] = build(f"tab_{name}", per, tgroups, [
            ("Vehicle cells", "vehicle", "ref"), ("DOLORIS (published)", "DOLORIS", "pub"), None,
            ("CellFlow", "cellflow", "gen"), ("chemCPA", "chemcpa", "gen"), ("DOLORIS", "doloris_bestval", "gen"),
            ("Ours, uncalibrated", STD_OURS_RAW, "gen"), ("Ours, structure only", STD_OURS_STRUCT, "gen"),
            ("Ours", STD_OURS, "ours")], out, "", paper=paper_rows(table))

    numbers["dose_gain"] = dose_numbers()
    numbers["cases"] = case_numbers(Path(a.data))
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1))
    print(f"wrote {out / 'numbers.json'}", flush=True)


if __name__ == "__main__":
    main()
