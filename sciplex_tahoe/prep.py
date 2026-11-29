"""Write the Tahoe subset in the chemCPA layout the standard benchmark reads, plus a plate-effect check.

The standard pipeline (sciplex_standard: teacher2, Ours, DOLORIS port, scoring) reads chemCPA's
`sciplex_complete_middle_subset.h5ad` layout through `sciplex_standard.data.StdData`. This writes the
Tahoe subset in that layout so the same code runs on it:

  obs   cell_type = "<line>@<plate>": the control population (see below), cell_line, condition (drug; "control" for DMSO), control (0/1), dose_val (dose / 10 uM,
        chemCPA's scale), cov_drug_dose_name (the split's "line|drug|dose" key), replicate ("rep1"/"rep2" =
        the condition's first / second plate, so the replicate reference is a cross-plate floor), SMILES,
        target / pathway_level_1 / pathway_level_2 (Tahoe's targets / moa-broad / moa-fine), plate
  X     log1p(CP10K) on the 2,000 per-line HVGs (as built)
  uns   deg_keys / deg_gene_idx: top 50 genes per condition by |Welch t| against the DMSO cells of the same
        line on the condition's own plates (chemCPA's lincs_DEGs, which DOLORIS's DE20/DE40 read, are a
        t-test against vehicle cells; a "/" in a drug name rules out a dict keyed by condition)

Drug annotations (SMILES, targets, MOA) are looked up in drug_metadata by the stripped name: two drug
names carry a trailing space in sample_metadata ("Erdafitinib ", "Selinexor "), which the subset's join
missed. Drugs with no structure in the release (Sacubitril/Valsartan, a two-drug combination, and
Verteporfin; both train-only in split v1) are dropped, since every method here encodes the structure.

Cells: at most TRAIN_CAP per training condition and EVAL_CAP per held-out condition (seeded), every DMSO
cell. The split file is the frozen configs/tahoe_split_v1.json re-expressed in the standard format.

The plate check measures what the plate confound costs if controls are matched by cell line only: per
line, how far each plate's DMSO mean sits from the line's DMSO mean, against the sampling error of that
plate mean and against the size of the drug responses. On subset v1 the offsets are ~5x their sampling
error and make up about half of a typical line-matched "drug shift", so controls are matched by plate.

Plate matching through the standard code: everywhere it uses `cell_type` it means "the control
population a condition is compared with" (control-cell matching in CellFlow, generation sources, the
teacher's mean shifts, DOLORIS's control inversion, the vehicle reference). So cell_type is written as
"<line>@<plate>", the plate holding most of the condition's cells (DMSO cells: their own plate); cells
of a two-plate condition on its minority plate keep the majority label. The cell line stays in
`cell_line` and in the condition key.

usage: python -m sciplex_tahoe.prep --subset SUBSET.h5ad --split configs/tahoe_split_v1.json
                                     --out FILE.h5ad --split-out configs/tahoe_bench_split_v1.json
                                     --report results/tahoe/bench/diagnose/plate_effect.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sciplex_standard.data import sha256
from .split import condition_key

TRAIN_CAP, EVAL_CAP, SEED, N_DEG = 200, 300, 0, 50


def _stats(X) -> tuple[np.ndarray, np.ndarray, int]:
    X = np.asarray(X.toarray() if hasattr(X, "toarray") else X, np.float64)
    return X.mean(0), X.var(0, ddof=1) if len(X) > 1 else np.zeros(X.shape[1]), len(X)


def _pool(parts: list[tuple[np.ndarray, np.ndarray, int]]) -> tuple[np.ndarray, np.ndarray, int]:
    """Mean / variance of the union of groups from their own means, variances and sizes."""
    n = sum(p[2] for p in parts)
    m = sum(p[0] * p[2] for p in parts) / n
    ss = sum((p[2] - 1) * p[1] + p[2] * (p[0] - m) ** 2 for p in parts)
    return m, ss / max(n - 1, 1), n


def main(argv=None) -> None:
    import anndata as ad

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subset", required=True)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split-out", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--drug-metadata", type=Path, default=Path("/zfsauton/scratch/yixiz/tahoe100m/metadata/drug_metadata.parquet"))
    a = p.parse_args(argv)

    split = json.loads(a.split.read_text())
    src = ad.read_h5ad(a.subset)
    del src.layers["counts"]
    o = src.obs
    ctrl = o["control"].to_numpy().astype(bool)
    line = o["cell_name"].astype(str).to_numpy()
    drug = o["drug"].astype(str).to_numpy()
    dose = o["dose_uM"].astype(float).to_numpy()
    plate = o["plate"].astype(str).to_numpy()
    key = np.array(["" if c else condition_key(l, d, x) for c, l, d, x in zip(ctrl, line, drug, dose)], dtype=object)
    sp = np.array(["control" if c else split["conditions"][k]["split"] for c, k in zip(ctrl, key)])

    # annotations by stripped drug name; drugs without a structure are dropped (all train-only)
    meta = pd.read_parquet(a.drug_metadata)
    meta = meta.assign(name=meta.drug.str.strip()).drop_duplicates("name").set_index("name")
    ann = {c: {d: (meta.at[d.strip(), c] if d.strip() in meta.index else None) for d in set(drug)}
           for c in ("canonical_smiles", "targets", "moa-broad", "moa-fine")}
    no_structure = sorted(d for d in set(drug[~ctrl]) if not isinstance(ann["canonical_smiles"][d], str)
                          or not ann["canonical_smiles"][d].strip())
    held = sorted({split["drug_role"][d] for d in no_structure} - {"train"})
    if held:
        raise SystemExit(f"held-out drugs without a structure: {no_structure} ({held})")
    print(f"dropping drugs without a structure (train-only): {no_structure}", flush=True)

    # seeded per-condition cap; every DMSO cell kept
    rng = np.random.default_rng(SEED)
    r = rng.random(len(o))
    df = pd.DataFrame({"key": key, "split": sp, "r": r})
    rank = df.groupby("key").r.rank(method="first").to_numpy()
    cap = np.where(sp == "train", TRAIN_CAP, EVAL_CAP)
    keep = (ctrl | (rank <= cap)) & ~np.isin(drug, no_structure)
    rows = np.flatnonzero(keep)
    print(f"keeping {len(rows)} of {len(o)} cells ({int(ctrl.sum())} DMSO)", flush=True)

    X = src.X[rows].tocsr()
    genes = np.asarray(src.var_names.astype(str))
    o = o.iloc[rows]
    line, drug, dose, plate, key, ctrl, sp = (v[rows] for v in (line, drug, dose, plate, key, ctrl, sp))
    del src

    # DMSO statistics per (line, plate) and per line
    cstat = {}
    for (l, pl), idx in pd.Series(np.arange(len(rows)))[ctrl].groupby([line[ctrl], plate[ctrl]]).groups.items():
        cstat[(l, pl)] = _stats(X[np.asarray(idx)])
    lstat = {l: _pool([v for (ll, _), v in cstat.items() if ll == l]) for l in sorted(set(line))}

    # replicate label = rank of the cell's plate within its condition (two-plate conditions only get rep2)
    rep = np.full(len(rows), "rep1", dtype=object)
    groups = pd.Series(np.arange(len(rows)))[~ctrl].groupby(key[~ctrl]).groups
    deg_keys, deg_genes, recs = [], [], []
    for k, idx in groups.items():
        idx = np.asarray(idx)
        info = split["conditions"][k]
        pls = sorted(info["plates"], key=lambda q: (-info["plates"][q], q))
        for i, q in enumerate(pls[:2]):
            rep[idx[plate[idx] == q]] = f"rep{i + 1}"
        l = k.split("|")[0]
        m1, v1, n1 = _stats(X[idx])
        m0, v0, n0 = _pool([cstat[(l, q)] for q in info["plates"]])
        t = (m1 - m0) / np.sqrt(v1 / n1 + v0 / n0 + 1e-12)
        top = np.argsort(-np.abs(t), kind="stable")[:N_DEG]
        deg_keys.append(k)
        deg_genes.append(top.astype(np.int32))
        ml = lstat[l][0]
        recs.append({"key": k, "split": info["split"], "n": int(n1), "n_plates": len(info["plates"]),
                     "shift_rms_plate_ctrl": float(np.sqrt(((m1 - m0) ** 2).mean())),
                     "shift_rms_line_ctrl": float(np.sqrt(((m1 - ml) ** 2).mean())),
                     "plate_offset_rms": float(np.sqrt(((m0 - ml) ** 2).mean())),
                     "sampling_rms": float(np.sqrt((v1 / n1).mean()))})

    # plate effect report
    plates = []
    for (l, pl), (m, v, n) in cstat.items():
        ml = lstat[l][0]
        plates.append({"line": l, "plate": pl, "n_dmso": int(n), "offset_rms": float(np.sqrt(((m - ml) ** 2).mean())),
                       "sampling_rms": float(np.sqrt((v / n).mean()))})
    pdf, cdf = pd.DataFrame(plates), pd.DataFrame(recs)
    cdf["offset_share"] = cdf.plate_offset_rms ** 2 / np.maximum(cdf.shift_rms_line_ctrl ** 2, 1e-12)
    q = lambda s: s.quantile([0.1, 0.5, 0.9]).round(4).tolist()
    report = {
        "what": "RMS over genes of mean differences (log1p CP10K). offset = plate DMSO mean - line DMSO mean; "
                "offset_share = offset^2 / (condition mean - line DMSO mean)^2, i.e. how much of a line-matched "
                "'drug shift' is plate, not drug.",
        "plate_offset_rms_p10_50_90": q(pdf.offset_rms), "plate_sampling_rms_p10_50_90": q(pdf.sampling_rms),
        "plate_offset_over_sampling_median": float((pdf.offset_rms / pdf.sampling_rms).median()),
        "condition_shift_rms_line_ctrl_p10_50_90": q(cdf.shift_rms_line_ctrl),
        "condition_shift_rms_plate_ctrl_p10_50_90": q(cdf.shift_rms_plate_ctrl),
        "condition_offset_share_p10_50_90": q(cdf.offset_share),
        "conditions_where_offset_share_over_half": float((cdf.offset_share > 0.5).mean()),
        "per_plate": plates,
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=1))
    cdf.to_csv(a.report.with_name("condition_shifts.csv"), index=False)
    print(json.dumps({k: v for k, v in report.items() if k != "per_plate"}, indent=1), flush=True)

    # chemCPA-layout file
    # control population per cell: line @ (the condition's majority plate | the DMSO cell's own plate)
    major = {k: sorted(v["plates"], key=lambda q: (-v["plates"][q], q))[0] for k, v in split["conditions"].items()}
    group = np.array([f"{l}@{pl}" if c else f"{l}@{major[k]}" for c, l, pl, k in zip(ctrl, line, plate, key)])
    obs = pd.DataFrame({
        "cell_type": group, "cell_line": line, "condition": np.where(ctrl, "control", drug), "control": ctrl.astype(int),
        "dose_val": np.where(ctrl, 0.0, dose / 10.0),
        "cov_drug_dose_name": np.where(ctrl, [f"{g}|control|0" for g in group], key),
        "replicate": rep, "SMILES": [str(ann["canonical_smiles"][d]) for d in drug],
        "target": [str(ann["targets"][d]) for d in drug], "pathway_level_1": [str(ann["moa-broad"][d]) for d in drug],
        "pathway_level_2": [str(ann["moa-fine"][d]) for d in drug], "plate": plate, "split": sp,
    }, index=o.index.astype(str))
    for c in obs.columns:
        if obs[c].dtype == object:
            obs[c] = obs[c].astype("category")
    out = ad.AnnData(X=X.astype(np.float32), obs=obs,
                     var=pd.DataFrame(index=pd.Index(genes)))
    out.uns["deg_keys"] = np.array(deg_keys, dtype=object)
    out.uns["deg_gene_idx"] = np.stack(deg_genes)  # column indices into var_names, most significant first
    out.uns["source"] = {"subset": str(a.subset), "split": str(a.split), "train_cap": TRAIN_CAP, "eval_cap": EVAL_CAP,
                         "seed": SEED, "deg": f"top {N_DEG} by |Welch t| vs plate-matched DMSO of the same line",
                         "cell_type": "<line>@<majority plate of the condition>: plate-matched control population",
                         "dropped_drugs_no_structure": no_structure}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.stem + ".tmp.h5ad")
    out.write_h5ad(tmp, compression="gzip")
    tmp.rename(a.out)
    present = set(deg_keys)
    conds = {k: v["split"] for k, v in split["conditions"].items() if k in present}
    counts = pd.Series(conds).value_counts().to_dict()
    std = {"version": "tahoe_bench_split_v1", "source": str(a.out), "source_sha256": sha256(a.out),
           "rule": f"configs/tahoe_split_v1.json re-expressed; cells capped at {TRAIN_CAP} (train) / {EVAL_CAP} "
                   f"(held out) per condition, seed {SEED}; all DMSO cells are controls",
           "derived_from": str(a.split), "dropped_drugs_no_structure": no_structure, "counts": counts,
           "conditions": conds}
    a.split_out.write_text(json.dumps(std, indent=1) + "\n")
    print(f"wrote {a.out} ({out.n_obs} cells) and {a.split_out}: {counts}")


if __name__ == "__main__":
    main()
