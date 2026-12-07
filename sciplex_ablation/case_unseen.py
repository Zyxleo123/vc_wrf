"""Case study: predicted mean shifts of unseen drugs (the unseen-drug counterpart of report Figure 2b).

Because each coordinate of the condition response embedding multiplies a fixed gene direction, the embedding of a
condition maps back to a gene-wise mean shift V^T z_c, which can be compared with the measured shift without the
flow. For the 108 conditions of the 9 unseen drugs of the standard sci-Plex 3 benchmark this script compares

  measured        mean of the condition's cells minus the vehicle mean of its cell line (cached in diagnose/shifts.npz)
  embedding       V^T z_c from the embedding file the model of Ours used (similarity-weighted, Eq. unseen)
  seen-drug mean  the plain average of the measured shifts of all training drugs at the same cell line and dose:
                  the estimate available without any information on the drug (tau -> infinity, no gain)

and keeps two examples picked by the size of the measured shift (median and upper quartile of its norm over the
108 conditions, the rule of the held-out-dose case study), so independently of prediction error.

Per condition: RMSE over all genes, gene-wise Pearson r with the measured shift, and the norm of the prediction
relative to the measured one. Reads cached arrays only.

usage: python -m sciplex_ablation.case_unseen --root results/standard --out results/report/ablation
Also scores the 17 held-out test doses of the HDAC panel the same way (embedding against log-dose interpolation of
the neighbouring doses), so the two settings share one table.
Writes <out>/tables/case_unseen.{csv,json}, <out>/tables/case_dose.{csv,json}, <out>/case_unseen.npz and
<out>/fig/abl_case_unseen.{pdf,png}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

EMBEDDING = "std_autodec_v2.npz"


def collect(root: Path, out: Path) -> dict:
    sh = np.load(root / "diagnose" / "shifts.npz", allow_pickle=True)
    keys, S = sh["keys"].astype(str), sh["shift"].astype(np.float64)
    split, cell, dose, drug = sh["split"].astype(str), sh["cell_type"].astype(str), sh["dose_nM"], sh["drug"].astype(str)
    t = np.load(root / "teacher" / EMBEDDING, allow_pickle=True)
    order = {k: i for i, k in enumerate(t["keys"].astype(str))}
    P = t["coef"].astype(np.float64)[[order[k] for k in keys]] @ t["basis"].astype(np.float64)
    rows, recs = [], []
    for i in np.flatnonzero(split == "ood"):
        seen = (split == "train") & (cell == cell[i]) & (dose == dose[i])
        base = S[seen].mean(0)
        truth = S[i]
        rec = {"key": keys[i], "drug": drug[i], "cell_type": cell[i], "dose_nM": float(dose[i]), "n_seen": int(seen.sum()),
               "norm_measured": float(np.linalg.norm(truth))}
        for name, pred in (("embedding", P[i]), ("seen_mean", base)):
            rec[f"rmse_{name}"] = float(np.sqrt(((pred - truth) ** 2).mean()))
            rec[f"r_{name}"] = float(np.corrcoef(pred, truth)[0, 1])
            rec[f"size_{name}"] = float(np.linalg.norm(pred) / max(np.linalg.norm(truth), 1e-12))
        rec["rmse_no_shift"] = float(np.sqrt((truth ** 2).mean()))
        rows.append(rec)
        recs.append((truth, P[i], base))
    df = pd.DataFrame(rows)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "tables" / "case_unseen.csv", index=False)
    ranked = np.argsort(df.norm_measured.to_numpy(), kind="stable")
    picks = [int(ranked[round(q * (len(ranked) - 1))]) for q in (0.5, 0.75)]
    np.savez(out / "case_unseen.npz", key=df.key.to_numpy()[picks], drug=df.drug.to_numpy()[picks],
             cell_type=df.cell_type.to_numpy()[picks], dose=df.dose_nM.to_numpy()[picks],
             quantile=np.array(["median", "upper quartile"]),
             truth=np.stack([recs[p][0] for p in picks]), pred=np.stack([recs[p][1] for p in picks]),
             base=np.stack([recs[p][2] for p in picks]))
    summ = {"n_conditions": len(df), "embedding_file": EMBEDDING,
            "rmse_mean": {k: float(df[f"rmse_{k}"].mean()) for k in ("embedding", "seen_mean", "no_shift")},
            "embedding_lower_rmse_than_seen_mean": int((df.rmse_embedding < df.rmse_seen_mean).sum()),
            "embedding_lower_rmse_than_no_shift": int((df.rmse_embedding < df.rmse_no_shift).sum()),
            "r_median": {k: float(df[f"r_{k}"].median()) for k in ("embedding", "seen_mean")},
            "embedding_higher_r_than_seen_mean": int((df.r_embedding > df.r_seen_mean).sum()),
            "size_median": {k: float(df[f"size_{k}"].median()) for k in ("embedding", "seen_mean")},
            "per_drug": df.groupby("drug").agg(rmse_embedding=("rmse_embedding", "mean"), rmse_seen_mean=("rmse_seen_mean", "mean"),
                                               r_embedding=("r_embedding", "median"), r_seen_mean=("r_seen_mean", "median"),
                                               size_embedding=("size_embedding", "median")).round(4).to_dict(orient="index"),
            "examples": [{k: (v.item() if hasattr(v, "item") else v) for k, v in df.iloc[p].to_dict().items()} for p in picks]}
    (out / "tables" / "case_unseen.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ, indent=1), flush=True)
    return summ


def heldout_dose(out: Path, panel: str | None) -> dict:
    """The same per-condition scores on the 17 held-out test doses of the HDAC panel (embedding of Eq. seen against
    log-dose interpolation of the two neighbouring measured doses), as in sciplex_poster.method.collect_mean."""
    from sciplex_interp.core import DEFAULT_PANEL, Data
    from sciplex_poster.method import TEACHER
    saved = np.load(TEACHER)
    basis = saved["basis"].astype(np.float64)
    lookup = {tuple(json.loads(k)): c.astype(np.float64) for k, c in zip(saved["keys"], saved["coef"])}
    data = Data(panel or DEFAULT_PANEL)
    control = data.ctrl_mean
    rows = []
    for task in data.tasks("test"):
        truth = data.mean(task.target) - control
        preds = {"embedding": lookup[(task.drug, task.dose)] @ basis,
                 "interpolation": ((1 - task.w_logdose) * data.mean(data.condition_of(task.drug, task.low))
                                   + task.w_logdose * data.mean(data.condition_of(task.drug, task.high)) - control)}
        rec = {"drug": task.drug, "dose_nM": float(task.dose), "norm_measured": float(np.linalg.norm(truth)),
               "rmse_no_shift": float(np.sqrt((truth ** 2).mean()))}
        for name, pred in preds.items():
            rec[f"rmse_{name}"] = float(np.sqrt(((pred - truth) ** 2).mean()))
            rec[f"r_{name}"] = float(np.corrcoef(pred, truth)[0, 1])
            rec[f"size_{name}"] = float(np.linalg.norm(pred) / max(np.linalg.norm(truth), 1e-12))
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(out / "tables" / "case_dose.csv", index=False)
    summ = {"n_conditions": len(df),
            "rmse_mean": {k: float(df[f"rmse_{k}"].mean()) for k in ("embedding", "interpolation", "no_shift")},
            "embedding_lower_rmse_than_reference": int((df.rmse_embedding < df.rmse_interpolation).sum()),
            "r_median": {k: float(df[f"r_{k}"].median()) for k in ("embedding", "interpolation")},
            "embedding_higher_r_than_reference": int((df.r_embedding > df.r_interpolation).sum()),
            "size_median": {k: float(df[f"size_{k}"].median()) for k in ("embedding", "interpolation")}}
    (out / "tables" / "case_dose.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ, indent=1), flush=True)
    return summ


def figure(out: Path) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    try:
        from sciplex_report.style import MEASURED_FILL, OURS, SMALL, TEXT_W, setup_mpl
        plt = setup_mpl()
    except Exception as e:                                       # pragma: no cover - style fallback
        print(f"report style unavailable ({e}); using matplotlib defaults", flush=True)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        MEASURED_FILL, OURS, SMALL, TEXT_W = "#D9D9D9", "#C41230", 7, 6.75
    z = np.load(out / "case_unseen.npz", allow_pickle=True)
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W * 0.52, 1.75), sharey=True, gridspec_kw=dict(wspace=0.08))
    for i, ax in enumerate(axes):
        t, p, b = z["truth"][i], z["pred"][i], z["base"][i]
        lo, hi = np.percentile(np.concatenate([t, p, b]), [0.02, 99.98])
        bins = np.linspace(lo, hi, 50)
        ax.hist(t, bins=bins, density=True, histtype="stepfilled", facecolor=MEASURED_FILL, edgecolor="#595959", lw=0.6, zorder=1)
        ax.hist(p, bins=bins, density=True, histtype="step", color=OURS, lw=1.1, zorder=2)
        ax.hist(b, bins=bins, density=True, histtype="step", color="#404040", lw=0.9, ls=(0, (3, 2)), zorder=3)
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        dose = float(z["dose"][i])
        dtxt = f"{dose / 1000:g} µM" if dose >= 1000 else f"{dose:g} nM"
        ax.set_title(f"{z['drug'][i]}, {z['cell_type'][i]}, {dtxt}", fontsize=SMALL, pad=3)
        ax.set_xlabel("Gene mean shift from vehicle", fontsize=SMALL)
        ax.minorticks_off()
    axes[0].set_ylabel("Density of genes", fontsize=SMALL)
    handles = [Patch(facecolor=MEASURED_FILL, edgecolor="#595959", lw=0.6, label="Measured"),
               Line2D([], [], color=OURS, lw=1.3, label="Embedding"),
               Line2D([], [], color="#404040", lw=1.0, ls=(0, (3, 2)), label="Mean of seen drugs")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=3, fontsize=SMALL, handlelength=1.3,
               columnspacing=0.8, handletextpad=0.4, frameon=False)
    (out / "fig").mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / "fig" / f"abl_case_unseen.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / 'fig' / 'abl_case_unseen'}.{{pdf,png}}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="standard-benchmark root (diagnose/shifts.npz, teacher/)")
    p.add_argument("--out", required=True, help="ablation root")
    p.add_argument("--panel", default=None, help="HDAC panel h5ad (default: sciplex_interp.core.DEFAULT_PANEL)")
    p.add_argument("--figure-only", action="store_true", help="redraw from <out>/case_unseen.npz")
    a = p.parse_args(argv)
    out = Path(a.out)
    if not a.figure_only:
        collect(Path(a.root), out)
        heldout_dose(out, a.panel)
    figure(out)


if __name__ == "__main__":
    main()
