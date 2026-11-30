"""Small tables the poster figures need that no earlier stage wrote. Reads saved predictions and shift
arrays; trains nothing. Output: results/poster/data/

  sciplex_ood_shifts.jsonl   per unseen-drug condition and seed: gain and cosine of the generated mean
                             shift against the measured one (Ours, DOLORIS retrained here, vehicle cells)
  analogue_ood.csv           per unseen drug: cosine of the measured response of (a) its chemical nearest
                             training neighbour (Uni-Mol, from diagnose/chem.json) and (b) the best training
                             drug picked with hindsight, both copied over as the prediction (same cosine)
  noise_share.csv            per condition, both datasets: share of the measured mean shift that is
                             sampling noise, sum(sem2) / ||shift||^2

usage: python -m sciplex_poster.collect [--skip-shifts]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .style import REPO

STD = REPO / "results" / "standard"
TAHOE = REPO / "results" / "tahoe" / "bench"
STD_OURS = os.environ.get("POSTER_STD_OURS", "ours_v2_cal_cv")


def cos_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    return (a * b).sum(-1) / np.maximum(na * nb, 1e-12)


def noise_share(out: Path) -> None:
    rows = []
    for name, root in (("sci-Plex 3", STD), ("Tahoe-100M", TAHOE)):
        z = np.load(root / "diagnose" / "shifts.npz")
        share = z["sem2"].astype(np.float64).sum(1) / np.maximum((z["shift"].astype(np.float64) ** 2).sum(1), 1e-12)
        rows.append(pd.DataFrame({"dataset": name, "condition": z["keys"], "drug": z["drug"], "split": z["split"],
                                  "dose_nM": z["dose_nM"], "noise_share": share}))
    d = pd.concat(rows)
    d.to_csv(out / "noise_share.csv", index=False)
    print(d.groupby(["dataset", "split"]).noise_share.median().round(3).to_string(), flush=True)


def analogues(out: Path) -> None:
    z = np.load(STD / "diagnose" / "shifts.npz")
    keys = pd.DataFrame({"drug": z["drug"], "cell": z["cell_type"], "dose": z["dose_nM"], "split": z["split"]})
    S = z["shift"].astype(np.float64)
    pos = {(r.drug, r.cell, r.dose): i for i, r in enumerate(keys.itertuples())}
    train_drugs = sorted(set(keys.drug[keys.split == "train"]))
    chem = json.loads((STD / "diagnose" / "chem.json").read_text())["ood"]
    rows = []
    for drug in sorted(set(keys.drug[keys.split == "ood"])):
        conds = keys[(keys.drug == drug) & (keys.split == "ood")]

        def mean_cos(other: str) -> float:
            c = [cos_rows(S[i], S[pos[(other, r.cell, r.dose)]]) for i, r in conds.iterrows()
                 if (other, r.cell, r.dose) in pos]
            return float(np.mean(c)) if c else np.nan

        score = {t: mean_cos(t) for t in train_drugs}
        best = max(score, key=lambda t: -np.inf if np.isnan(score[t]) else score[t])
        nn = chem.get(drug, {}).get("chem_nn")
        rows.append({"drug": drug, "best_drug": best, "best_cos": score[best], "chem_nn": nn,
                     "chem_nn_cos": score.get(nn, np.nan) if nn else np.nan, "n_conditions": len(conds)})
    d = pd.DataFrame(rows)
    d.to_csv(out / "analogue_ood.csv", index=False)
    print(d.round(3).to_string(), flush=True)


def shifts(out: Path) -> None:
    from sciplex_standard.data import StdData
    from sciplex_standard.diagnose import shift_rows
    data = StdData()
    methods = [STD_OURS, "doloris_bestval", "vehicle"]
    # retrained CellFlow / chemCPA, once their unseen-drug predictions exist
    methods += [m for m in (os.environ.get("POSTER_CELLFLOW", "cellflow"), os.environ.get("POSTER_CHEMCPA", "chemcpa"))
                if (STD / "preds" / m).exists()]
    rows = shift_rows(data, STD, ["ood"], methods)
    rows.to_json(out / "sciplex_ood_shifts.jsonl", orient="records", lines=True)
    print(rows.groupby("method")[["gain", "cos", "cos_de20"]].mean().round(3).to_string(), flush=True)


def _w1(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import wasserstein_distance
    return float(wasserstein_distance(a, b))


def _pick(w1: pd.DataFrame, strength: pd.Series, ours: str, baselines: list[str]) -> str:
    """The example shown: among the stronger half of responses, the condition where Ours' PC1 distance to the
    measured cells is smallest relative to the best baseline's. A fixed rule, reported as the best case."""
    strong = strength[strength >= strength.median()].index
    ratio = w1.loc[strong, baselines].min(1) / w1.loc[strong, ours]
    return str(ratio.idxmax())


def case_dose(out: Path) -> None:
    """Held-out-dose example (sci-Plex 3 A549 panel): per-cell PC1 of measured and generated cells."""
    import anndata as ad
    from sciplex_interp.core import SPEC_DIR
    from sciplex_eval import EvalSpec
    panel = REPO / "results" / "interp" / "figures" / "z70_lr3e4_mv10_t_test"
    prof = np.load(panel / "profiles.npz")
    conds = pd.read_csv(panel / "conditions.csv").set_index("condition")
    files = set(prof.files)

    def pooled(method, c):
        return np.concatenate([prof[k] for s in range(3) if (k := f"{method}::{s}::{c}::pc1") in files])

    cells = {c: {"measured": prof[f"measured::0::{c}::pc1"], "ours": pooled("arm", c), "cellflow": pooled("cellflow", c),
                 "chemcpa": pooled("chemcpa", c)} for c in conds.index}
    # DOLORIS was not in the profile collect: project its generated cells the same way (spec PCA, PC1 axis)
    spec = EvalSpec.load(SPEC_DIR)
    axis = json.loads((REPO / "results" / "interp" / "figures" / "axes.json").read_text())
    for p in sorted((REPO / "results" / "doloris" / "preds" / "doloris_v1_bestval").glob("seed_*/test_sample_s0/preds.h5ad")):
        a = ad.read_h5ad(p)
        X = a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X)
        z = spec.project(np.asarray(spec.align(X, a.var_names), dtype=np.float32))
        pc1 = axis["sign"] * (z[:, 0] - axis["centre"])
        lab = a.obs["condition"].astype(str).to_numpy()
        for c in conds.index:
            cells[c].setdefault("doloris", []).append(pc1[lab == c])
    for c in conds.index:
        cells[c]["doloris"] = np.concatenate(cells[c]["doloris"])
    methods = ["ours", "cellflow", "chemcpa", "doloris"]
    w1 = pd.DataFrame({m: {c: _w1(cells[c][m], cells[c]["measured"]) for c in conds.index} for m in methods})
    w1.rename_axis("condition").to_csv(out / "case_dose_w1.csv")
    pick = _pick(w1, conds.mean_r_real, "ours", methods[1:])
    best = (w1["ours"] < w1[methods[1:]].min(1)).sum()
    print(f"case_dose: Ours closest on PC1 in {best}/{len(w1)} held-out-dose conditions; shown: {pick}", flush=True)
    print(w1.loc[pick].round(3).to_string(), flush=True)
    np.savez(out / "case_dose.npz", condition=np.array(pick), drug=np.array(conds.loc[pick, "drug"]),
             dose=np.array(float(conds.loc[pick, "dose"])), n_best=np.array(int(best)), n=np.array(len(w1)),
             **{m: cells[pick][m] for m in ["measured", *methods]}, **{f"w1_{m}": np.array(w1.loc[pick, m]) for m in methods})


def case_drug(out: Path) -> None:
    """Unseen-drug example (sci-Plex 3 standard benchmark, 9 held-out drugs): per-cell position on PC1 of the
    training drugs' responses (vehicle of the cell line = 0), measured vs generated."""
    from sciplex_standard.data import StdData
    from sciplex_standard.evaluate import read_cells
    data = StdData()
    z = np.load(STD / "diagnose" / "shifts.npz")
    S = z["shift"][z["split"] == "train"].astype(np.float64)
    u = np.linalg.svd(S - 0, full_matrices=False)[2][0]
    if (S @ u).mean() < 0:
        u = -u
    m0 = {c: data.X[data.ctrl_idx(c)].mean(0, dtype=np.float64) for c in data.cell_types}
    keys = data.keys("ood")
    proj = lambda X, k: (np.asarray(X, dtype=np.float64) - m0[data.cond.cell_type[k]]) @ u
    cells = {k: {"measured": proj(data.X[data.idx(k)], k)} for k in keys}
    methods = {"ours": STD_OURS, "doloris": "doloris_bestval",
               "cellflow": os.environ.get("POSTER_CELLFLOW", "cellflow"), "chemcpa": os.environ.get("POSTER_CHEMCPA", "chemcpa")}
    have = []
    for key, m in methods.items():
        paths = sorted((STD / "preds" / m).glob("seed_*/ood.h5ad"))
        if len(paths) < 3:  # a run still writing its seeds is left out until all three exist
            continue
        have.append(key)
        for p in paths:
            gen = read_cells(p, data.genes)
            for k in keys:
                cells[k].setdefault(key, []).append(proj(gen[k], k))
    for k in keys:
        for key in have:
            cells[k][key] = np.concatenate(cells[k][key])
    w1 = pd.DataFrame({m: {k: _w1(cells[k][m], cells[k]["measured"]) for k in keys} for m in have})
    w1.rename_axis("condition").to_csv(out / "case_drug_w1.csv")
    strength = pd.Series({k: float(np.linalg.norm(data.X[data.idx(k)].mean(0) - m0[data.cond.cell_type[k]])) for k in keys})
    base = [m for m in have if m != "ours"]
    pick = _pick(w1, strength, "ours", base)
    best = (w1["ours"] < w1[base].min(1)).sum()
    print(f"case_drug: methods {have}; Ours closest in {best}/{len(w1)} unseen-drug conditions; shown: {pick}", flush=True)
    print(w1.loc[pick].round(3).to_string(), flush=True)
    np.savez(out / "case_drug.npz", condition=np.array(pick), drug=np.array(data.cond.drug[pick]),
             cell_type=np.array(data.cond.cell_type[pick]), dose=np.array(float(data.cond.dose_nM[pick])),
             n_best=np.array(int(best)), n=np.array(len(w1)), methods=np.array(have),
             **{m: cells[pick][m] for m in ["measured", *have]}, **{f"w1_{m}": np.array(w1.loc[pick, m]) for m in have})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(REPO / "results" / "poster" / "data"))
    p.add_argument("--skip-shifts", action="store_true")
    p.add_argument("--only", nargs="*", default=None, help="steps: noise analogues shifts case_dose case_drug")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    steps = {"noise": noise_share, "analogues": analogues, "shifts": shifts, "case_dose": case_dose, "case_drug": case_drug}
    todo = a.only or [s for s in steps if not (a.skip_shifts and s == "shifts")]
    for s in todo:
        steps[s](out)


if __name__ == "__main__":
    main()
