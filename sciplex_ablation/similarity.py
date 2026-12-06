"""Which similarity, and how sharp: the similarity-weighted condition response embedding, taken apart.

For a drug with no measured response the embedding is  z_c = gain * sum_d' w_d' z_{d',s}  with
w_d' proportional to exp(sim(d, d') / tau), over the seen drugs d' at the same cell line and dose s
(sciplex_standard.teacher2). Two choices in it are not self-evident: the drug description behind sim, and
the temperature tau. This script scores the embedding alone -- no flow model, no cells generated -- for each
description and each tau, on

  train   training drugs, leave-one-drug-out (what the method may look at to choose)
  ood     the 9 unseen drugs (108 conditions)
  test    unseen drug-dose-cell combinations (the drug's own other conditions are never retrieved)

Score per condition: cosine between the predicted and measured mean shift, the RMSE of the predicted mean
over all genes, and the RMSE of predicting no shift (the vehicle mean) for reference. Also scored: a ridge
regression from the same description (no retrieval), the uniform average of all seen drugs (tau -> inf),
and the embedding files the trained models actually used.

Reads only the cached mean shifts and the drug descriptions; fits on `train` rows only.

usage: python -m sciplex_ablation.similarity --root results/standard --out results/report/ablation/tables
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sciplex_standard.data import DEFAULT_FILE
from sciplex_standard.represent import annotations, representations, similarity
from sciplex_standard.teacher2 import K_BASIS, denoise, loo_ridge, ridge_fit

TAUS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
REPS = ("unimol_pc32", "rdkit", "morgan", "structure3", "target", "pathway2", "structure3_target")
FILES = {"regression MLP on structure (v1)": "std_autodec.npz",
         "similarity, structure only (as trained)": "std_autodec_v2s.npz",
         "similarity, structure + annotation (as trained, Ours)": "std_autodec_v2.npz"}


def score(pred: np.ndarray, S: np.ndarray) -> dict:
    n1, n2 = np.linalg.norm(pred, axis=1), np.linalg.norm(S, axis=1)
    return {"cos": (pred * S).sum(1) / np.maximum(n1 * n2, 1e-12), "rmse": np.sqrt(((pred - S) ** 2).mean(1)),
            "rmse_no_effect": np.sqrt((S ** 2).mean(1)), "size": n1 / np.maximum(n2, 1e-12)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="the standard-benchmark root (diagnose/, teacher/, smiles.csv)")
    p.add_argument("--file", default=DEFAULT_FILE)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sh = {k: (v.astype(str) if v.dtype.kind in "OU" else v) for k, v in np.load(root / "diagnose" / "shifts.npz", allow_pickle=True).items()}
    drugs = sorted(set(sh["drug"]))
    d_of = {d: i for i, d in enumerate(drugs)}
    drug_i = np.array([d_of[d] for d in sh["drug"]])
    S = sh["shift"].astype(np.float64)
    split = sh["split"]
    is_train = split == "train"
    group = np.array([f"{str(c).split('@')[0]}|{d:g}" for c, d in zip(sh["cell_type"], sh["dose_nM"])])
    V = np.linalg.svd(S[is_train], full_matrices=False)[2][:K_BASIS]
    Y_all = S @ V.T
    noise2 = (sh["sem2"].astype(np.float64) @ (V ** 2).T).sum(1)
    Y_signal = denoise(Y_all, noise2)
    ann = annotations(a.file, root / "diagnose" / "drug_annotations.csv")
    reps = representations(drugs, str(root / "unimol_embed.npz"), str(root / "smiles.csv"), ann)

    def gain_of(D, Y):
        return float((D * Y).sum() / max((D * D).sum(), 1e-12))

    rows = []

    def add(kind: str, rep: str, tau, pred: np.ndarray, gains: list[float]):
        s = score(pred @ V, S)
        for sp in ("train", "ood", "test", "val"):
            m = (split == sp) & (np.abs(pred).sum(1) > 0 if kind != "file" else np.ones(len(S), bool))
            rows.append({"kind": kind, "representation": rep, "tau": tau, "split": sp, "n": int(m.sum()),
                         "cos": float(s["cos"][m].mean()), "rmse": float(s["rmse"][m].mean()),
                         "rmse_no_effect": float(s["rmse_no_effect"][m].mean()), "size": float(s["size"][m].mean()),
                         "gain": float(np.mean(gains)) if gains else np.nan})

    for rep in REPS:
        F = np.asarray(reps[rep], np.float64)
        sim = similarity(F, rep)
        settings = [("similarity", t) for t in TAUS] + [("uniform average", np.inf), ("ridge regression", np.nan)]
        for kind, tau in settings:
            pred, gains = np.zeros_like(Y_all), []
            for g in sorted(set(group)):
                in_g = group == g
                tr = np.flatnonzero(in_g & is_train)
                if len(tr) < 10:
                    continue
                di, Y, Ys = drug_i[tr], Y_all[tr], Y_signal[tr]
                q = np.flatnonzero(in_g & ~is_train)
                dq = drug_i[q]
                if kind == "ridge regression":
                    D = loo_ridge(F[di], Ys)
                    W, xm, ym, _ = ridge_fit(F[di], Ys)
                    Dq = (F[dq] - xm) @ W + ym
                else:
                    w = np.ones((len(tr), len(tr))) if np.isinf(tau) else np.exp(sim[np.ix_(di, di)] / tau)
                    np.fill_diagonal(w, 0.0)                       # leave-one-drug-out inside the group
                    D = (w / np.maximum(w.sum(1, keepdims=True), 1e-12)) @ Ys
                    wq = np.ones((len(q), len(tr))) if np.isinf(tau) else np.exp(sim[np.ix_(dq, di)] / tau)
                    wq = np.where(dq[:, None] == di[None, :], 0.0, wq)   # a drug never retrieves itself
                    Dq = (wq / np.maximum(wq.sum(1, keepdims=True), 1e-12)) @ Ys
                gain = gain_of(D, Y)                               # one scalar per (cell line, dose), from train LOO
                gains.append(gain)
                pred[tr], pred[q] = gain * D, gain * Dq
            add(kind, rep, tau, pred, gains)
        print(f"{rep}: done", flush=True)
    for label, name in FILES.items():
        path = root / "teacher" / name
        if not path.exists():
            print(f"skip {name}: not found", flush=True)
            continue
        t = np.load(path, allow_pickle=True)
        order = {k: i for i, k in enumerate(t["keys"].astype(str))}
        coef = t["coef"].astype(np.float64)[[order[k] for k in sh["keys"]]]
        s = score(coef @ t["basis"].astype(np.float64), S)
        for sp in ("train", "ood", "test", "val"):
            m = split == sp
            rows.append({"kind": "file", "representation": label, "tau": np.nan, "split": sp, "n": int(m.sum()),
                         "cos": float(s["cos"][m].mean()), "rmse": float(s["rmse"][m].mean()),
                         "rmse_no_effect": float(s["rmse_no_effect"][m].mean()), "size": float(s["size"][m].mean()), "gain": np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(out / "similarity.csv", index=False)
    oracle = score((Y_all @ V), S)   # the best any embedding in this k-dimensional basis can do
    meta = {"k": K_BASIS, "oracle_projection": {sp: {"cos": float(oracle["cos"][split == sp].mean()),
                                                      "rmse": float(oracle["rmse"][split == sp].mean())} for sp in ("ood", "test")},
            "chosen": {n: json.loads((root / "teacher" / f"{Path(f).stem}_selection.json").read_text())["chosen"]
                       for n, f in FILES.items() if (root / "teacher" / f"{Path(f).stem}_selection.json").exists()}}
    (out / "similarity_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    show = df[df.split.isin(["train", "ood"])].pivot_table(index=["kind", "representation", "tau"], columns="split", values=["cos", "rmse"])
    print(show.round(4).to_string(), flush=True)
    print(json.dumps(meta, indent=1), flush=True)
    print(f"wrote {out / 'similarity.csv'}", flush=True)


if __name__ == "__main__":
    main()
