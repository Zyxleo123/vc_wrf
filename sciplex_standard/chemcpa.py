"""chemCPA (the vendored model of sciplex_baselines.chemcpa) on the standard benchmark.

The model, losses, optimiser and hyperparameters are those of configs/chemcpa_gauss_v1.json, the
paper-era Gaussian decoder over log1p(CP10K) that is the project's chemCPA baseline. What changes
for the standard data:

  * drug input: the same standardised Uni-Mol embedding that Ours, CellFlow and DOLORIS receive
    (frozen, as chemCPA's pretrained molecule embeddings are), so unseen drugs can be encoded;
    vehicle cells get a zero embedding and dose 0, which the doser gates off;
  * covariates: the cell type as chemCPA's categorical covariate; a "<line>@<plate>" control population
    (sciplex_tahoe.prep) is two covariates, line and plate, as Ours encodes it. The covariate adversary
    weight stays at the config's 0;
  * training rows: training conditions + vehicle cells (`StdData.train_rows`); the val conditions are
    held out and choose the checkpoint, by lowest mean MMD² in the spec PCA (checked every
    `validate_every` epochs), the selection rule of Ours;
  * generation: 100 cells per condition (DOLORIS's protocol) from the same 100 vehicle cells of the
    condition's cell type that Ours uses (`centre.source_rows`), decoded by sampling the Gaussian
    likelihood. As published, the samples are not clipped at zero.

usage (chemCPA environment, GPU): python -m sciplex_standard.chemcpa train --seed 0
                                 python -m sciplex_standard.chemcpa generate --seed 0
Writes <root>/runs/chemcpa/seed_<s>/ and <root>/preds/chemcpa/seed_<s>/{val,test,ood}.h5ad.
A finished seed is skipped; an unfinished one restarts.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sciplex_baselines.chemcpa import decode, encode_dose, make_model, minibatches
from sciplex_eval.metrics import mmd2_rbf

from .centre import source_rows
from .data import DEFAULT_FILE, REPO, StdData, load_spec, project

ROOT = REPO / "results" / "standard"
CONFIG = REPO / "configs" / "chemcpa_gauss_v1.json"
SPLITS = ("val", "test", "ood")
TRANSFORM = "log1p_uM"


class Inputs:
    def __init__(self, data: StdData, mol_path: str):
        z = np.load(mol_path)
        names = [str(d) for d in z["drugs"]]
        E = z["emb"].astype(np.float64)
        E = ((E - E.mean(0)) / (E.std(0) + 1e-8)).astype(np.float32)
        self.drugs = ["control"] + list(data.drugs)
        self.embeddings = np.vstack([np.zeros(E.shape[1], np.float32)] + [E[names.index(d)] for d in data.drugs])
        self.drug_index = {d: i for i, d in enumerate(self.drugs)}
        if all("@" in c for c in data.cell_types):
            levels = [sorted({c.split("@")[0] for c in data.cell_types}), sorted({c.split("@")[1] for c in data.cell_types})]
            self.cov_of = {c: [levels[0].index(c.split("@")[0]), levels[1].index(c.split("@")[1])] for c in data.cell_types}
        else:
            levels = [list(data.cell_types)]
            self.cov_of = {c: [i] for i, c in enumerate(data.cell_types)}
        self.num_covariates = [len(l) for l in levels]

    def covariates(self, cell_types, device) -> list[torch.Tensor]:
        idx = np.array([self.cov_of[c] for c in cell_types])
        return [torch.nn.functional.one_hot(torch.as_tensor(idx[:, j]), n).float().to(device)
                for j, n in enumerate(self.num_covariates)]


def build(data: StdData, inp: Inputs, cfg: dict, seed: int, device: str):
    return make_model(len(data.genes), inp.embeddings, cfg, seed, device, n_outputs=len(data.genes),
                      num_covariates=inp.num_covariates)


@torch.inference_mode()
def generate(model, data: StdData, inp: Inputs, keys: list[str], seed: int, rng_seed: int) -> dict:
    model.eval()
    src = source_rows(data, seed)
    rng = np.random.default_rng(rng_seed)
    out = {}
    for k in keys:
        c = data.cond.loc[k]
        rows = src[c.cell_type]
        x = torch.as_tensor(data.X[rows], device=model.device)
        idx = torch.full((len(rows),), inp.drug_index[c.drug], dtype=torch.long, device=model.device)
        dose = torch.full((len(rows),), float(encode_dose(c.dose_nM, TRANSFORM)), device=model.device)
        output, _ = model.predict(x, drugs_idx=idx, dosages=dose, covariates=inp.covariates([c.cell_type] * len(rows), model.device))
        mean, spread = np.split(output.cpu().numpy().astype(np.float64), 2, axis=1)
        cells = decode(mean, spread, "gauss", "sample", rng)
        if not np.isfinite(cells).all():
            raise FloatingPointError(f"non-finite chemCPA cells for {k}")
        out[k] = cells.astype(np.float32)
    return out


def val_mmd(data: StdData, spec: dict, cells: dict) -> float:
    return float(np.mean([mmd2_rbf(project(spec, data.X[data.idx(k)]), project(spec, X), spec["mmd_sigmas"])
                          for k, X in cells.items()]))


def train(seed: int, root: Path, path: str, mol_path: str, tag: str, device: str) -> None:
    cfg = json.loads(CONFIG.read_text())
    out = root / "runs" / tag / f"seed_{seed}"
    done = out / "training_complete.json"
    if done.exists():
        print(f"seed {seed}: already trained")
        return
    if out.exists():
        print(f"seed {seed}: discarding unfinished run {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copyfile(CONFIG, out / "config.json")
    data, spec = StdData(path), load_spec()
    inp = Inputs(data, mol_path)
    model = build(data, inp, cfg, seed, device)
    rows = data.train_rows()
    o = data.obs.iloc[rows]
    X = torch.from_numpy(data.X[rows])
    idx = torch.as_tensor([inp.drug_index["control" if ctl else d] for d, ctl in zip(o.drug, o.control)], dtype=torch.long)
    dose = torch.as_tensor(np.where(o.control.to_numpy(), 0.0, encode_dose(o.dose_nM.to_numpy(np.float64), TRANSFORM)),
                           dtype=torch.float32)
    cov = np.array([inp.cov_of[c] for c in o.cell_type])
    covs = [torch.nn.functional.one_hot(torch.as_tensor(cov[:, j]), n).float() for j, n in enumerate(inp.num_covariates)]
    val_keys = data.keys("val")
    print(f"seed {seed}: {len(rows)} training rows, {len(inp.drugs) - 1} drugs, covariates {inp.num_covariates}, "
          f"{len(val_keys)} val conditions", flush=True)
    gen = torch.Generator().manual_seed(seed)
    best, start = float("inf"), time.monotonic()
    with open(out / "history.jsonl", "w", buffering=1) as hist:
        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            totals, steps = {}, 0
            for b in minibatches(len(rows), cfg["batch_size"], gen):
                stats = model.update(X[b].to(device), drugs_idx=idx[b].to(device), dosages=dose[b].to(device),
                                     covariates=[c[b].to(device) for c in covs])
                if not all(np.isfinite(v) for v in stats.values()):
                    raise FloatingPointError(f"non-finite chemCPA loss at epoch {epoch}: {stats}")
                for key, v in stats.items():
                    totals[key] = totals.get(key, 0.0) + v
                steps += 1
            for sch in (model.scheduler_autoencoder, model.scheduler_adversary, model.scheduler_dosers):
                sch.step()
            rec = {"epoch": epoch, **{k: v / steps for k, v in totals.items()}, "seconds": time.monotonic() - start}
            if epoch % cfg["validate_every"] == 0 or epoch == cfg["epochs"]:
                mmd = val_mmd(data, spec, generate(model, data, inp, val_keys, seed, seed + 10000))
                rec.update(val_mmd2=mmd, selected=mmd < best)
                if mmd < best:
                    best = mmd
                    torch.save(model.state_dict(), out / "model.pt")
                    (out / "selected.json").write_text(json.dumps({"epoch": epoch, "val_mmd2": mmd}, indent=1) + "\n")
                print(f"VALIDATION seed {seed} epoch {epoch} val mmd2 {mmd:.5f} selected {rec['selected']} "
                      f"recon {rec.get('loss_reconstruction', float('nan')):.4f} seconds {rec['seconds']:.0f}", flush=True)
            hist.write(json.dumps(rec) + "\n")
    done.write_text(json.dumps({"seed": seed, "epochs": cfg["epochs"], "seconds": time.monotonic() - start,
                                "job": os.environ.get("SLURM_JOB_ID"), "host": os.uname().nodename}, indent=1) + "\n")
    print("TRAINING_COMPLETE", seed, flush=True)


def generate_all(seed: int, root: Path, path: str, mol_path: str, tag: str, device: str) -> None:
    import anndata as ad
    run = root / "runs" / tag / f"seed_{seed}"
    if not (run / "training_complete.json").exists():
        raise SystemExit(f"{run} has not finished training")
    todo = [s for s in SPLITS if not (root / "preds" / tag / f"seed_{seed}" / f"{s}.h5ad").exists()]
    if not todo:
        return
    cfg = json.loads((run / "config.json").read_text())
    data = StdData(path)
    inp = Inputs(data, mol_path)
    model = build(data, inp, cfg, seed, device)
    model.load_state_dict(torch.load(run / "model.pt", map_location=device, weights_only=True))
    for split in todo:
        keys = data.keys(split)
        cells = generate(model, data, inp, keys, seed, seed + 20000)
        labels = np.concatenate([[k] * len(cells[k]) for k in keys])
        pred = ad.AnnData(np.vstack([cells[k] for k in keys]), obs=pd.DataFrame({"condition": labels},
                          index=[f"g{i}" for i in range(len(labels))]), var=pd.DataFrame(index=data.genes))
        dest = root / "preds" / tag / f"seed_{seed}" / f"{split}.h5ad"
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.stem + ".tmp.h5ad")
        pred.write_h5ad(tmp, compression="gzip")
        tmp.rename(dest)
        print(f"{tag} seed {seed} {split}: {len(keys)} conditions -> {dest}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["train", "generate"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--molecules", default=str(ROOT / "unimol_embed.npz"))
    p.add_argument("--file", default=DEFAULT_FILE)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--tag", default="chemcpa")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("no GPU visible to torch")
    (train if a.stage == "train" else generate_all)(a.seed, Path(a.root), a.file, a.molecules, a.tag, a.device)


if __name__ == "__main__":
    main()
