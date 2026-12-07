"""Convergence of the grouped velocity matching loss on the held-out-dose panel, with and without the embedding.

The panel version of sciplex_ablation.converge (A549, 26 HDAC inhibitors; one intermediate dose of each drug is
withheld). Here the condition response embedding comes from the per-drug auto-decoder and reproduces the measured
mean shift at training doses, so this is the setting in which the embedding carries the most information. The
model, sampler, update and seeds are those of sciplex_interp.cellflow; in addition the grouped velocity matching
loss is recorded on the training batches and, at fixed steps, on three fixed evaluation sets:

  train  the 78 training conditions         val  the 9 validation held-out doses         test  the 17 test held-out doses

Each (condition, replicate well) contributes 128 control cells of that replicate and 128 of its own measured
cells (drawn once, with replacement), coupled as in training, at 4 draws of the time t; identical for every arm
and seed. Held-out cells are read only to evaluate the loss; nothing is trained or selected on them.

usage (CellFlow environment, GPU):
  python -m sciplex_ablation.converge_panel --variant z70_lr3e4_mv10_t --name emb_gvm --seed 0 --root <abl_root> --src results/interp
Writes <root>/converge_panel/<name>/seed_<s>/{train_loss.csv, eval_loss.csv, done.json}.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from sciplex_interp.cellflow import (build, conditions, covariate_table, make_sampler, make_step, model_data,
                                     prediction_controls, read_config, target_means)
from sciplex_interp.core import DEFAULT_PANEL, Data

from .converge import EVAL_STEPS, K_EVAL, N_CELLS, T_DRAWS, WINDOW, make_eval


def eval_sets(cf, train_ad, data: Data) -> dict:
    from cellflow.data._dataloader import PredictionSampler
    rng = np.random.default_rng(0)
    lat = train_ad.uns["latent"]
    U, centre = np.asarray(lat["basis"]), np.asarray(lat["centre"])
    Zc = np.asarray(train_ad.obsm["X_latent"])
    ctrl = {rep: Zc[(train_ad.obs.is_control & train_ad.obs.replicate.eq(rep)).to_numpy()] for rep in ("rep1", "rep2")}
    src = prediction_controls(train_ad, 0, 0)
    out = {}
    for split in ("train", "val", "test"):
        conds = conditions(data, split)
        pred = cf._dm.get_prediction_data(src, sample_rep="X_latent", covariate_data=covariate_table(train_ad, conds),
                                          condition_id_key="model_condition")
        cond = PredictionSampler(pred).sample()["condition"]
        units = [(c["condition"], rep) for c in conds for rep in ("rep1", "rep2") if len(data.idx(c["condition"], rep)) >= 2]
        n_units = len(units)
        units += units[: (-len(units)) % K_EVAL]
        chunks = []
        for i in range(0, len(units), K_EVAL):
            part = units[i:i + K_EVAL]
            x0 = np.stack([ctrl[rep][rng.integers(0, len(ctrl[rep]), N_CELLS)] for _, rep in part])
            x1 = []
            for c, rep in part:
                z = (np.asarray(data.X[np.sort(data.idx(c, rep))], np.float32) - centre) @ U.T
                x1.append(z[rng.integers(0, len(z), N_CELLS)])
            keys = [f"{c}|{rep}" for c, rep in part]
            condition = {k: np.concatenate([np.asarray(cond[key][k]) for key in keys]) for k in cond[keys[0]]}
            chunks.append({"keys": keys, "source": x0.astype(np.float32), "target": np.stack(x1).astype(np.float32),
                           "condition": condition})
        out[split] = {"chunks": chunks, "n": n_units}
        print(f"eval set {split}: {len(conds)} conditions, {n_units} (condition, replicate) units in {len(chunks)} chunks", flush=True)
    return out


def run(variant: str, name: str, seed: int, root: Path, src_root: Path, panel: str, monitor_only: bool) -> None:
    import jax

    cfg, path = read_config(variant)
    if not cfg.get("latent"):
        raise SystemExit("the convergence run needs a latent-space arm")
    if monitor_only:
        cfg["aux"] = {"kind": "mean_velocity", "weight": 0.0, "every": 1, "start": 0}
    if (cfg.get("aux") or {}).get("kind") != "mean_velocity":
        raise SystemExit("the config has no grouped velocity matching term; pass --monitor-only to record it at weight 0")
    out = root / "converge_panel" / name / f"seed_{seed}"
    if (out / "done.json").exists():
        print(f"{out}: already done")
        return
    out.mkdir(parents=True, exist_ok=True)
    if not any(d.platform == "gpu" for d in jax.devices()):
        raise SystemExit(f"no GPU visible to JAX: {jax.devices()}")
    data = Data(panel)
    train_ad = model_data(data, cfg, src_root)
    cf, _ = build(train_ad, cfg, seed)
    sampler = make_sampler(cf, cfg["batch_size"])
    K = int(cfg.get("conditions_per_batch", 1))
    step_fn = make_step(cf.solver, cfg["aux"], target_means(cf), K)
    sets = eval_sets(cf, train_ad, data)
    evaluate = make_eval(cf.solver)
    eval_keys = jax.random.split(jax.random.PRNGKey(12345), T_DRAWS)

    def held_out(step: int, fh) -> None:
        params = cf.solver.vf_state.params
        for split, s in sets.items():
            fm, grouped, corr, seen = {}, {}, {}, set()
            for ci, chunk in enumerate(s["chunks"]):
                vals = [evaluate(params, jax.random.fold_in(k, ci), chunk["source"], chunk["target"], chunk["condition"]) for k in eval_keys]
                f, g, c = (np.mean([np.asarray(v[j]) for v in vals], 0) for j in range(3))
                for key, a, b, d in zip(chunk["keys"], f, g, c):
                    if key not in seen:
                        seen.add(key); fm[key] = float(a); grouped[key] = float(b); corr[key] = float(d)
            fh.write(f"{step},{split},{len(seen)},{np.mean(list(fm.values()))},{np.mean(list(grouped.values()))},"
                     f"{np.median(list(grouped.values()))},{np.mean(list(corr.values()))}\n")

    steps = int(cfg["training_steps"])
    rng_np, rng_jax = np.random.default_rng(seed), jax.random.PRNGKey(seed)
    win_fm, win_g, start = [], [], time.monotonic()
    with open(out / "train_loss.csv", "w", buffering=1) as tr, open(out / "eval_loss.csv", "w", buffering=1) as ev:
        tr.write("step,flow_matching_loss,grouped_loss\n")
        ev.write("step,split,n_conditions,flow_matching_loss,grouped_loss,grouped_loss_median,grouped_loss_corrected\n")
        for step in range(1, steps + 1):
            rng_jax, step_rng = jax.random.split(rng_jax)
            batch = sampler.sample(rng_np) if K == 1 else sampler.sample_many(rng_np, K)
            total, fm, term, _ = (float(v) for v in step_fn(step_rng, batch))
            if not np.isfinite(total):
                raise FloatingPointError(f"non-finite loss at step {step}: fm {fm} grouped {term}")
            win_fm.append(fm); win_g.append(term)
            if step % WINDOW == 0:
                tr.write(f"{step},{np.mean(win_fm)},{np.mean(win_g)}\n")
                win_fm, win_g = [], []
            if step in EVAL_STEPS:
                held_out(step, ev)
            if step == 1 or step % 2000 == 0:
                print(f"{name} seed {seed} step {step} fm {fm:.5f} grouped {term:.6f} seconds {time.monotonic() - start:.0f}", flush=True)
    (out / "done.json").write_text(json.dumps({
        "name": name, "variant": variant, "seed": seed, "config": str(path), "monitor_only": monitor_only,
        "covariates": cfg.get("covariates", ["drug", "dose"]), "weight": cfg["aux"]["weight"], "steps": steps,
        "seconds": time.monotonic() - start, "job": os.environ.get("SLURM_JOB_ID"), "host": os.uname().nodename}, indent=1) + "\n")
    print("CONVERGE_COMPLETE", name, seed, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", required=True, help="configs/interp/cellflow_<variant>.json")
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--root", required=True, help="ablation root (converge_panel/ is written here)")
    p.add_argument("--src", required=True, help="held-out-dose study root (teacher/)")
    p.add_argument("--panel", default=DEFAULT_PANEL)
    p.add_argument("--monitor-only", action="store_true")
    a = p.parse_args(argv)
    run(a.variant, a.name, a.seed, Path(a.root), Path(a.src), a.panel, a.monitor_only)


if __name__ == "__main__":
    main()
