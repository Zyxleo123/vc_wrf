"""scPerturBench / StateXDiff metrics on the Tahoe benchmark, from saved predictions (no retraining).

Published Tahoe results (StateXDiff, arXiv 2605.16104, Table 1) use the scPerturBench protocol
(github.com/bm2-lab/scPerturBench, Perturbation_generalization/calPerformance_chemical.py), whose
metrics are pertpy 0.7 `Distance` calls. This module computes the same quantities on our split, so the
metric definitions match; the test set cannot (StateXDiff releases no split, cell-line list or code).

Per held-out condition, with groups "control" (all DMSO cells of the condition's line on its plate, our
plate-matched control population), "stimulated" (the measured cells) and "imputed" (the prediction):

  DEGs          top 100 genes by |Welch t| of stimulated vs control (scanpy rank_genes_groups,
                method="t-test", ranked by abs(scores)); "all" = every gene (our 2,000 per-line HVGs,
                the analogue of scPerturBench's top-5000 = all 5,000 HVGs)
  mse           pertpy MeanSquaredDistance: ||mean(imputed) - mean(stimulated)||² / n_genes
  pcc_delta     1 - pertpy PearsonDistance after subtracting the control mean from both groups,
                i.e. Pearson r of the predicted and measured mean change (higher is better)
  edist         pertpy Edistance: 2·mean d(X,Y) - mean d(X,X) - mean d(Y,Y), d = squared Euclidean,
                self-pairs included in the within-group means
  edist_u       the same without self-pairs. pertpy's version adds about (within-group spread)/n per
                group, which is large for our 100 generated cells against scPerturBench's ~2,000
                (predictions there are one per control cell); edist_u estimates the same quantity at
                any n and is the one to compare across setups
  kl            log2(1 + pertpy SymmetricKLDivergence): Gaussian per gene, symmetrised, averaged
  wd            pertpy WassersteinDistance: entropic OT cost (ott Sinkhorn, default settings,
                squared-Euclidean point cloud), top-100 DEGs only, as in scPerturBench
  common_degs   |top-100 DEGs of imputed vs control  ∩  top-100 of stimulated vs control| / 100
                (StateXDiff's definition; scPerturBench's code does not include it)
Groups are capped at 2,000 cells (seed 42) for edist, kl and wd, as scPerturBench does.

Reference predictions, 100 cells each (the generated count) and three seeds:
  vehicle     "baseControl": control cells of the condition's line on its plate
  trainmean   "trainMean" (scPerturBench trainMean.py): cells ~ N(training mean, control SD) per gene;
              the training mean is the same drug in the same line at its training doses (held-out
              dose), or all training drugs of the line (unseen drugs, where the drug was never seen)

usage: python -m sciplex_tahoe.scperturbench score --method ours_v2s      (one method, every split/seed)
       python -m sciplex_tahoe.scperturbench preds --method trainmean   (reference cells -> preds/, for report.md)
       python -m sciplex_tahoe.scperturbench report
Writes <root>/scores/spb/<method>.jsonl (resumable) and <root>/scperturbench.md.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ("test", "ood")
SEEDS = (0, 1, 2)
N_REF = 100
N_DEG = 100
CAP = 2000
REFERENCES = ("vehicle", "trainmean")
METRICS = ["edist", "edist_u", "mse", "pcc_delta", "kl", "wd", "common_degs"]


def welch_t(m1, v1, n1, m0, v0, n0):
    """scanpy's t-test: Welch t from group means and ddof=1 variances."""
    return (m1 - m0) / np.sqrt(v1 / n1 + v0 / n0 + 1e-12)


def stats(X: np.ndarray):
    return X.mean(0, dtype=np.float64), X.var(0, ddof=1, dtype=np.float64), len(X)


def top_genes(X: np.ndarray, ctrl: tuple, k: int = N_DEG) -> np.ndarray:
    t = welch_t(*stats(X), *ctrl)
    return np.argsort(-np.abs(t), kind="stable")[:k]


def cap(X: np.ndarray, rng) -> np.ndarray:
    return X if len(X) <= CAP else X[rng.choice(len(X), CAP, replace=False)]


def sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a, b = (A ** 2).sum(1), (B ** 2).sum(1)
    return np.maximum(a[:, None] + b[None, :] - 2 * A @ B.T, 0.0)


def edistances(X: np.ndarray, Y: np.ndarray) -> tuple[float, float]:
    X, Y = X.astype(np.float64), Y.astype(np.float64)
    dxy, dxx, dyy = sqdist(X, Y).mean(), sqdist(X, X), sqdist(Y, Y)
    nx, ny = len(X), len(Y)
    with_self = 2 * dxy - dxx.mean() - dyy.mean()
    no_self = 2 * dxy - dxx.sum() / (nx * (nx - 1)) - dyy.sum() / (ny * (ny - 1))
    return float(with_self), float(no_self)


def sym_kl(X: np.ndarray, Y: np.ndarray, eps: float = 1e-8) -> float:
    xm, xs = X.mean(0, dtype=np.float64), X.std(0, dtype=np.float64) + eps
    ym, ys = Y.mean(0, dtype=np.float64), Y.std(0, dtype=np.float64) + eps
    kl = np.log(ys / xs) + (xs ** 2 + (xm - ym) ** 2) / (2 * ys ** 2) - 0.5
    klr = np.log(xs / ys) + (ys ** 2 + (ym - xm) ** 2) / (2 * xs ** 2) - 0.5
    return float(np.log2(np.mean(kl + klr) + 1))


_WD = {}


def wasserstein(X: np.ndarray, Y: np.ndarray) -> float:
    import jax
    from ott.geometry.pointcloud import PointCloud
    from ott.problems.linear.linear_problem import LinearProblem
    from ott.solvers.linear.sinkhorn import Sinkhorn
    if "f" not in _WD:
        _WD["f"] = jax.jit(lambda x, y: Sinkhorn()(LinearProblem(PointCloud(x, y))).reg_ot_cost)
    return float(_WD["f"](X.astype(np.float32), Y.astype(np.float32)))


def score(pred: np.ndarray, true: np.ndarray, ctrl_X: np.ndarray, ctrl_stats: tuple, deg: np.ndarray, rng) -> list[dict]:
    out = []
    for name, g in (("deg100", deg), ("all", None)):
        P, T = (pred, true) if g is None else (pred[:, g], true[:, g])
        cm = ctrl_stats[0] if g is None else ctrl_stats[0][g]
        pm, tm = P.mean(0, dtype=np.float64), T.mean(0, dtype=np.float64)
        Pc, Tc = cap(P, rng), cap(T, rng)
        e, eu = edistances(Pc, Tc)
        r = {"genes": name, "edist": e, "edist_u": eu, "mse": float(((pm - tm) ** 2).mean()),
             "pcc_delta": float(np.corrcoef(pm - cm, tm - cm)[0, 1]), "kl": sym_kl(Pc, Tc)}
        if g is not None:
            r["wd"] = wasserstein(Pc, Tc)
            r["common_degs"] = len(set(top_genes(pred, ctrl_stats)) & set(deg)) / N_DEG
        out.append(r)
    return out


def load_method(root: Path, method: str, seed: int, split: str, genes: list[str]):
    from sciplex_standard.evaluate import read_cells
    return read_cells(root / "preds" / method / f"seed_{seed}" / f"{split}.h5ad", genes)


def reference_cells(method: str, data, k: str, seed: int, ctrl_X: np.ndarray, train_means: dict) -> np.ndarray:
    rng = np.random.default_rng([seed, 31337, zlib.crc32(k.encode())])
    if method == "vehicle":
        return ctrl_X[rng.choice(len(ctrl_X), N_REF, replace=False)]
    c = data.cond.loc[k]
    line = c.cell_type.split("@")[0]
    mu = train_means.get((line, c.drug)) if c.split in ("test", "val") else None
    if mu is None:
        mu = train_means[(line, None)]
    sd = ctrl_X.std(0, dtype=np.float64)
    return (mu[None, :] + rng.standard_normal((N_REF, len(mu))) * sd[None, :]).astype(np.float32)


def training_means(data) -> dict:
    """Mean expression of training cells per (line, drug) and per line over all training drugs."""
    tr = data.cond[data.cond.split == "train"]
    out, pooled = {}, {}
    for (ct, drug), g in tr.groupby(["cell_type", "drug"], observed=True):
        line = ct.split("@")[0]
        rows = np.concatenate([data.idx(k) for k in g.index])
        s = data.X[rows].sum(0, dtype=np.float64)
        for key in ((line, drug), (line, None)):
            a, n = pooled.get(key, (0.0, 0))
            pooled[key] = (a + s, n + len(rows))
    return {k: (a / n).astype(np.float32) for k, (a, n) in pooled.items()}


def score_method(root: Path, path: str, method: str) -> None:
    from sciplex_standard.data import StdData
    data = StdData(path)
    dest = root / "scores" / "spb" / f"{method}.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if dest.exists():
        for line in dest.open():
            r = json.loads(line)
            done.add((r["split"], r["seed"], r["condition"]))
    ctrl = {c: data.X[data.ctrl_idx(c)] for c in data.cell_types}
    cstats = {c: stats(X) for c, X in ctrl.items()}
    train_means = training_means(data) if method == "trainmean" else {}
    with dest.open("a", buffering=1) as fh:
        for split in SPLITS:
            keys = data.keys(split)
            degs = {k: top_genes(data.X[data.idx(k)], cstats[data.cond.cell_type[k]]) for k in keys}
            for seed in SEEDS:
                todo = [k for k in keys if (split, seed, k) not in done]
                if not todo:
                    continue
                cells = None if method in REFERENCES else load_method(root, method, seed, split, data.genes)
                for k in todo:
                    ct = data.cond.cell_type[k]
                    pred = (reference_cells(method, data, k, seed, ctrl[ct], train_means) if cells is None else cells[k])
                    rng = np.random.default_rng(42)
                    for r in score(pred, data.X[data.idx(k)], ctrl[ct], cstats[ct], degs[k], rng):
                        fh.write(json.dumps({"method": method, "split": split, "seed": seed, "condition": k,
                                             "n_imputed": len(pred), "n_stimulated": len(data.idx(k)), **r}) + "\n")
                print(f"{method} {split} seed {seed}: {len(todo)} conditions", flush=True)


# StateXDiff (arXiv 2605.16104v1) Table 1, Tahoe-100M, perturbation generalization (unseen drug), top-100
# DEGs, as printed (mean; columns E-dist, MSE, PCCΔ, KL, WD, Common-DEGs). Its split, cell lines and gene
# universe (18,961 genes) are not released; its KL values are not on scPerturBench's log2(1 + KL) scale.
STATEXDIFF_UD = {
    "trainMean": (4.109, 0.16, 0.7, 25.41, 24.87, 0.0),
    "baseControl": (2.955, 0.082, -0.003, 22.99, 12.09, 0.004),
    "CellFlow": (2.1649, 0.0972, 0.4187, 13.8104, 15.5211, 0.0902),
    "chemCPA": (7.565, 0.715, 0.694, 38.81, 28.52, 0.089),
    "STATE": (3.565, 0.117, 0.489, 23.81, 15.52, 0.029),
    "scDFM": (1.355, 0.108, 0.689, 16.81, 11.12, 0.029),
    "StateXDiff": (0.614, 0.077, 0.756, 9.744, 2.242, 0.14),
}
LABELS = {"vehicle": "baseControl (vehicle cells)", "trainmean": "trainMean"}
ORDER = ["trainmean", "vehicle", "chemcpa", "cellflow", "doloris_bestval", "doloris_bestval_cal_cv",
         "ours_v2s", "ours_v2s_cal_cv"]


def report(root: Path) -> str:
    rows = [json.loads(l) for f in sorted((root / "scores" / "spb").glob("*.jsonl")) for l in f.open()]
    df = pd.DataFrame(rows)
    methods = [m for m in ORDER if m in set(df.method)] + sorted(set(df.method) - set(ORDER))
    md = ["# Tahoe benchmark in scPerturBench / StateXDiff metrics", "",
          "Metric definitions as in scPerturBench (pertpy 0.7 Distance) and StateXDiff; see "
          "`sciplex_tahoe/scperturbench.py`. Mean over conditions of the seed-averaged value; ± is the SD over "
          "conditions. Lower is better except PCCΔ and Common-DEGs. edist (pertpy) counts self-pairs and is "
          "inflated for small groups (100 generated cells here); edist_u does not.", ""]
    for split, title in (("test", "Held-out dose (0.5 µM)"), ("ood", "Unseen drugs")):
        for genes, cols in (("deg100", ["edist", "edist_u", "mse", "pcc_delta", "kl", "wd", "common_degs"]),
                            ("all", ["edist", "edist_u", "mse", "pcc_delta", "kl"])):
            sub = df[(df.split == split) & (df.genes == genes)]
            if sub.empty:
                continue
            per = sub.groupby(["method", "condition"])[cols].mean()
            md += [f"## {title}, {'top-100 DEGs' if genes == 'deg100' else 'all 2,000 genes'} "
                   f"({sub.condition.nunique()} conditions)", "",
                   "| method | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
            for m in methods:
                if m not in per.index.get_level_values(0):
                    continue
                g = per.loc[m]
                md.append(f"| {LABELS.get(m, m)} | " + " | ".join(f"{g[c].mean():.4g} ± {g[c].std():.3g}" for c in cols) + " |")
            md.append("")
        if split == "ood":
            md += normalised(df)
    return "\n".join(md) + "\n"


def normalised(df: pd.DataFrame) -> list[str]:
    """Unseen drugs, top-100 DEGs: distances as a ratio to baseControl on the same test set, beside the same
    ratio from StateXDiff's Table 1. The ratio removes the scale of the gene universe and test set; it does
    not make the test sets equal, so read it as a coarse placement, anchored by the methods both have."""
    sub = df[(df.split == "ood") & (df.genes == "deg100")]
    per = sub.groupby(["method", "condition"])[METRICS].mean().groupby("method").mean()
    if "vehicle" not in per.index:
        return []
    base = per.loc["vehicle"]
    md = ["## Unseen drugs, normalised to baseControl (beside StateXDiff's Tahoe Table 1)", "",
          "Ratio = method / baseControl on the same test set (lower is better; 1 = no better than predicting "
          "control cells). PCCΔ and Common-DEGs are already scale-free and are shown as they are. Our E-dist "
          "ratio uses edist_u. StateXDiff's KL is not on log2(1 + KL), so only its own ratio is comparable.", "",
          "| setting | method | E-dist | MSE | KL | WD | PCCΔ | Common-DEGs |", "|---|---|---|---|---|---|---|---|"]
    for m in [x for x in ORDER if x in per.index]:
        r = per.loc[m]
        md.append(f"| ours | {LABELS.get(m, m)} | {r.edist_u / base.edist_u:.2f} | {r.mse / base.mse:.2f} | "
                  f"{r.kl / base.kl:.2f} | {r.wd / base.wd:.2f} | {r.pcc_delta:.3f} | {r.common_degs:.3f} |")
    b = STATEXDIFF_UD["baseControl"]
    for m, v in STATEXDIFF_UD.items():
        md.append(f"| StateXDiff Table 1 | {m} | {v[0] / b[0]:.2f} | {v[1] / b[1]:.2f} | {v[3] / b[3]:.2f} | "
                  f"{v[4] / b[4]:.2f} | {v[2]:.3f} | {v[5]:.3f} |")
    return md + [""]


def write_preds(root: Path, path: str, method: str = "trainmean") -> None:
    """The reference cells as a prediction set, <root>/preds/<method>/seed_<s>/{val,test,ood}.h5ad, so the
    standard scoring (sciplex_standard.evaluate) and report.md treat it like any method. Same cells as above."""
    import anndata as ad
    from sciplex_standard.data import StdData
    data = StdData(path)
    ctrl = {c: data.X[data.ctrl_idx(c)] for c in data.cell_types}
    train_means = training_means(data) if method == "trainmean" else {}
    for seed in SEEDS:
        for split in ("val",) + SPLITS:
            dest = root / "preds" / method / f"seed_{seed}" / f"{split}.h5ad"
            if dest.exists():
                continue
            keys = data.keys(split)
            X = np.vstack([reference_cells(method, data, k, seed, ctrl[data.cond.cell_type[k]], train_means) for k in keys])
            labels = np.repeat(keys, N_REF)
            A = ad.AnnData(X.astype(np.float32), obs=pd.DataFrame({"condition": labels}, index=[f"g{i}" for i in range(len(labels))]),
                           var=pd.DataFrame(index=data.genes))
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.stem + ".tmp.h5ad")
            A.write_h5ad(tmp, compression="gzip")
            tmp.rename(dest)
            print(f"wrote {dest}: {len(keys)} conditions", flush=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["score", "report", "preds"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--file")
    p.add_argument("--method")
    a = p.parse_args(argv)
    if a.stage == "score":
        score_method(a.root, a.file, a.method)
    elif a.stage == "preds":
        write_preds(a.root, a.file, a.method or "trainmean")
    else:
        text = report(a.root)
        (a.root / "scperturbench.md").write_text(text)
        print(text)


if __name__ == "__main__":
    main()
