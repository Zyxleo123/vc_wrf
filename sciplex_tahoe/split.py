"""Frozen split for the Tahoe-100M subset: unseen drugs and a held-out middle dose, on one draw.

Drugs (seeded, one draw) are assigned a role:
  ood       OOD_FRAC of all drugs: every dose, every cell line held out           -> split "ood"
  test_dose TEST_FRAC of the remaining drugs: 0.5 uM held out (0.05, 5 uM train)   -> split "test"
  val_dose  VAL_FRAC of the remaining drugs: 0.5 uM held out (0.05, 5 uM train)    -> split "val"
  train     everything else at all doses                                           -> split "train"
Drugs with a dose spread over more than MAX_PLATES plates (reference compounds) are train-only.
DMSO cells are split "control".

Dose is confounded with plate (each plate holds essentially one dose), so every condition records the
plates its cells came from and how many; its control is the DMSO cells of those plates in the same cell
line, weighted by those counts.

Writes configs/tahoe_split_v1.json (refuses to overwrite a different split) and a summary.

usage: python -m sciplex_tahoe.split --out OUT [--split-file configs/tahoe_split_v1.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

OOD_FRAC, TEST_FRAC, VAL_FRAC, SEED = 0.10, 0.30, 0.10, 0
HELD_DOSE = 0.5
MAX_PLATES = 2


def condition_key(line: str, drug: str, dose: float) -> str:
    return f"{line}|{drug}|{dose:g}"


def build(out: Path, samples_csv: Path) -> dict:
    keep = pd.read_parquet(out / "keep.parquet")
    for c in ("cell_name", "sample", "plate", "drug"):
        keep[c] = keep[c].astype(str)
    samples = pd.read_csv(samples_csv)[["sample", "conc"]]
    cells = keep.merge(samples, on="sample", how="left")
    if cells.conc.isna().any():
        raise SystemExit("samples without a concentration")
    treated = cells[cells.drug != "DMSO_TF"]
    plates_per = treated.groupby(["drug", "conc"]).plate.nunique()
    ref_drugs = sorted(plates_per[plates_per > MAX_PLATES].index.get_level_values(0).unique())
    doses = sorted(treated.conc.unique())
    assert HELD_DOSE in doses and doses[0] < HELD_DOSE < doses[-1], doses
    full = treated.groupby("drug").conc.nunique()
    incomplete = sorted(full[full < len(doses)].index)

    drugs = np.array(sorted(set(treated.drug) - set(ref_drugs) - set(incomplete)))
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(drugs)
    n_ood = int(round(OOD_FRAC * len(drugs)))
    rest = perm[n_ood:]
    n_test, n_val = int(round(TEST_FRAC * len(rest))), int(round(VAL_FRAC * len(rest)))
    role = {d: "train" for d in sorted(set(treated.drug))}
    role |= {d: "ood" for d in perm[:n_ood]}
    role |= {d: "test_dose" for d in rest[:n_test]}
    role |= {d: "val_dose" for d in rest[n_test:n_test + n_val]}

    def split_of(drug: str, dose: float) -> str:
        r = role[drug]
        if r == "ood":
            return "ood"
        if r in ("test_dose", "val_dose") and dose == HELD_DOSE:
            return r.split("_")[0]
        return "train"

    conditions = {}
    for (line, drug, dose), g in treated.groupby(["cell_name", "drug", "conc"]):
        conditions[condition_key(line, drug, dose)] = {
            "split": split_of(drug, dose), "n_cells": int(len(g)),
            "plates": g.plate.value_counts().sort_index().to_dict()}
    controls = {f"{line}|{plate}": int(len(g)) for (line, plate), g in
                cells[cells.drug == "DMSO_TF"].groupby(["cell_name", "plate"])}
    for k, c in conditions.items():
        line = k.split("|")[0]
        missing = [p for p in c["plates"] if f"{line}|{p}" not in controls]
        if missing:
            raise SystemExit(f"{k}: no DMSO cells on plates {missing}")
    return {"seed": SEED, "fractions": {"ood": OOD_FRAC, "test_dose": TEST_FRAC, "val_dose": VAL_FRAC},
            "held_dose_uM": HELD_DOSE, "doses_uM": doses, "reference_drugs_train_only": ref_drugs,
            "incomplete_drugs_train_only": incomplete, "drug_role": role,
            "conditions": conditions, "control_cells": controls,
            "keep_sha256": hashlib.sha256((out / "keep.parquet").read_bytes()).hexdigest()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--samples-csv", type=Path, required=True)
    p.add_argument("--split-file", type=Path, required=True)
    p.add_argument("--summary", type=Path, required=True)
    a = p.parse_args()
    split = build(a.out, a.samples_csv)
    if a.split_file.exists():
        old = json.loads(a.split_file.read_text())
        if old != json.loads(json.dumps(split)):
            raise SystemExit(f"{a.split_file} exists and differs; move it away to redraw")
        print(f"{a.split_file} already holds this split")
    else:
        a.split_file.parent.mkdir(parents=True, exist_ok=True)
        a.split_file.write_text(json.dumps(split, indent=0, sort_keys=True))
    conds = pd.DataFrame([{"key": k, "line": k.split("|")[0], "drug": k.split("|")[1],
                           "dose": float(k.split("|")[2]), **{x: v[x] for x in ("split", "n_cells")},
                           "n_plates": len(v["plates"])} for k, v in split["conditions"].items()])
    roles = pd.Series(split["drug_role"])
    summary = {"drugs_per_role": roles.value_counts().to_dict(),
               "conditions_per_split": conds.split.value_counts().to_dict(),
               "conditions_per_split_and_dose": {f"{s}|{d:g}": int(n) for (s, d), n in
                                                 conds.groupby(["split", "dose"]).size().items()},
               "cells_per_condition_by_split": conds.groupby("split").n_cells.describe()
                   [["min", "25%", "50%", "max"]].round(0).to_dict(orient="index"),
               "held_out_conditions_under_100_cells": int(((conds.split != "train") & (conds.n_cells < 100)).sum()),
               "two_plate_conditions_by_split": conds[conds.n_plates > 1].split.value_counts().to_dict(),
               "reference_drugs_train_only": split["reference_drugs_train_only"],
               "incomplete_drugs_train_only": split["incomplete_drugs_train_only"],
               "ood_drugs": sorted(roles[roles == "ood"].index),
               "test_dose_drugs": sorted(roles[roles == "test_dose"].index),
               "val_dose_drugs": sorted(roles[roles == "val_dose"].index)}
    a.summary.parent.mkdir(parents=True, exist_ok=True)
    a.summary.write_text(json.dumps(summary, indent=1))
    conds.to_csv(a.summary.with_name("conditions.csv"), index=False)
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("_drugs")}, indent=1))
    print("ood drugs:", summary["ood_drugs"])


if __name__ == "__main__":
    main()
