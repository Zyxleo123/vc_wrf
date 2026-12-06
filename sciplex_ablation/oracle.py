"""Oracle condition response embedding: each held-out condition's embedding is the projection of its own
measured mean shift on the embedding basis (training conditions keep the embedding the model was trained on).

This is not a prediction -- it reads the cells it is scored against -- and exists only as a reference: fed to the
trained full model at generation time, it shows how much of the remaining error is the embedding's.

usage: python -m sciplex_report.oracle --shifts results/standard/diagnose/shifts.npz \
           --teacher results/standard/teacher/std_autodec_v2.npz --out <root>/teacher/std_autodec_oracle.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shifts", required=True)
    p.add_argument("--teacher", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    sh = np.load(a.shifts, allow_pickle=True)
    t = {k: v for k, v in np.load(a.teacher, allow_pickle=True).items()}
    if not (sh["keys"].astype(str) == t["keys"].astype(str)).all():
        raise SystemExit("shift table and embedding file list different conditions")
    V = t["basis"].astype(np.float64)
    if not np.allclose(V @ V.T, np.eye(len(V)), atol=1e-4):
        raise SystemExit("embedding basis is not orthonormal")
    measured = sh["shift"].astype(np.float64) @ V.T
    held = sh["split"].astype(str) != "train"
    coef = t["coef"].astype(np.float64).copy()
    before = np.linalg.norm(coef[held], axis=1).mean()
    coef[held] = measured[held]
    t["coef"] = coef.astype(np.float32)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **t)
    print(f"wrote {out}: {int(held.sum())} held-out conditions replaced by their measured coordinates "
          f"(mean norm {before:.3f} -> {np.linalg.norm(coef[held], axis=1).mean():.3f}); "
          f"{int((~held).sum())} training conditions unchanged", flush=True)


if __name__ == "__main__":
    main()
