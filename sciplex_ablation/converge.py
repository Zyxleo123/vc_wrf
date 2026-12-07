"""How the grouped velocity matching loss converges with and without the condition response embedding.

Trains the benchmark model exactly as sciplex_standard.ours does (same data, sampler, update, seeds) and, in
addition, records the grouped velocity matching loss

    L_group = mean over conditions and latent dimensions of ( mean over the condition's cells of (v_theta - u) )^2

  * on the training batches of every update (written as the mean of each 100-step window), and
  * at fixed steps on three fixed evaluation sets, with the current weights and dropout off:
      train  128 training conditions (drawn once)
      val    the held-out drug-dose-cell combinations used for checkpoint selection (142)
      ood    the conditions of the 9 unseen drugs (108)
    Each condition contributes 128 control cells of its cell line and 128 of its own measured cells (drawn once,
    with replacement), coupled by the same OT matching as in training, at 4 independent draws of the time t.
    The evaluation cells, couplings and times are identical for every arm and seed, so curves are comparable.
    Beside the loss as trained, a noise-corrected value is written: the average of 128 cells carries sampling
    variance var/128 even when the population mean is exact, and subtracting it leaves the squared error of the
    mean velocity itself.

The flow matching loss (per cell) is recorded beside it. With --monitor-only the grouped term is computed but
given weight 0, so the run trains as if the loss were absent: this shows what the embedding alone does to it.
Nothing is generated and no checkpoint is kept; generation quality of the same arms comes from the ablation runs.

usage (CellFlow environment, GPU):
  python -m sciplex_ablation.converge --config configs/ablation/std_full.json --name emb_gvm --seed 0 --root <abl_root> --src results/standard
Writes <root>/converge/<name>/seed_<s>/{train_loss.csv, eval_loss.csv, done.json}.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from sciplex_interp.cellflow import make_sampler, make_step, target_means
from sciplex_standard.data import DEFAULT_FILE, StdData, load_spec
from sciplex_standard.ours import build, covariates, model_data, sources

N_CELLS, K_EVAL, T_DRAWS, N_TRAIN_EVAL, WINDOW = 128, 8, 4, 128, 100
EVAL_STEPS = sorted({1, 100, 250, 500, 750, *range(1000, 30001, 1000)})


def eval_sets(cf, train_ad, data: StdData, seed_fixed: int = 0) -> dict:
    """Fixed evaluation batches per split: latent source/target cells (K_EVAL, N_CELLS, d) and condition inputs."""
    from cellflow.data._dataloader import PredictionSampler
    rng = np.random.default_rng(seed_fixed)
    lat = train_ad.uns["latent"]
    U, centre = np.asarray(lat["basis"]), np.asarray(lat["centre"])
    ctrl = {c: np.asarray(train_ad.obsm["X_latent"])[(train_ad.obs.is_control & train_ad.obs.cell_type.eq(c)).to_numpy()]
            for c in data.cell_types}
    keys = {"train": sorted(rng.choice(data.keys("train", min_cells=20), N_TRAIN_EVAL, replace=False)),
            "val": data.keys("val"), "ood": data.keys("ood")}
    src = sources(train_ad, data, 0, 0)
    out = {}
    for split, ks in keys.items():
        ks = list(ks)
        pred = cf._dm.get_prediction_data(src, sample_rep="X_latent", covariate_data=covariates(train_ad, data, ks),
                                          condition_id_key="model_condition")
        cond = PredictionSampler(pred).sample()["condition"]
        ks += ks[: (-len(ks)) % K_EVAL]                      # wrap to a multiple of K_EVAL; duplicates are dropped when averaging
        chunks = []
        for i in range(0, len(ks), K_EVAL):
            part = ks[i:i + K_EVAL]
            x0 = np.stack([ctrl[data.cond.cell_type[k]][rng.integers(0, len(ctrl[data.cond.cell_type[k]]), N_CELLS)] for k in part])
            x1 = []
            for k in part:
                rows = data.idx(k)
                X = np.asarray(data.X[np.sort(rows)], np.float32)
                z = (X - centre) @ U.T
                x1.append(z[rng.integers(0, len(z), N_CELLS)])
            condition = {c: np.concatenate([np.asarray(cond[k][c]) for k in part]) for c in cond[part[0]]}
            chunks.append({"keys": part, "source": x0.astype(np.float32), "target": np.stack(x1).astype(np.float32),
                           "condition": condition})
        out[split] = {"chunks": chunks, "n": len(set(ks))}
        print(f"eval set {split}: {len(set(ks))} conditions in {len(chunks)} chunks", flush=True)
    return out


def make_eval(solver):
    """Grouped and per-cell losses of one chunk, as in the training update but with dropout and encoder noise off."""
    import jax
    import jax.numpy as jnp
    from ott.solvers import utils as solver_utils

    cond_dim = solver.vf.condition_embedding_dim

    def resample(key, plan, source, target):
        si, ti = solver_utils.sample_joint(key, plan)
        return source[si], target[ti]

    @jax.jit
    def evaluate(params, rng, source, target, condition):
        K, n = source.shape[0], source.shape[1]
        rng_pair, rng_time, rng_flow = jax.random.split(rng, 3)
        plans = jax.vmap(solver.match_fn)(source, target)
        src, tgt = jax.vmap(resample)(jax.random.split(rng_pair, K), plans, source, target)
        flat = lambda a: a.reshape(K * n, a.shape[-1])
        per_cell = {c: jnp.repeat(v, n, axis=0) for c, v in condition.items()}
        t = solver.time_sampler(rng_time, K * n)
        xt = solver.probability_path.compute_xt(rng_flow, t, flat(src), flat(tgt))
        vt = solver.vf_state.apply_fn({"params": params}, t, xt, per_cell, jnp.zeros((K * n, cond_dim), xt.dtype), train=False)[0]
        ut = solver.probability_path.compute_ut(t, xt, flat(src), flat(tgt))
        res = (vt - ut).reshape(K, n, -1)
        grouped = jnp.mean(res.mean(1) ** 2, axis=1)
        # the mean over n cells carries sampling noise var/n even when the population mean is exact; subtracting it
        # gives an unbiased estimate of the squared error of the mean velocity (it can be slightly negative)
        corrected = jnp.mean(res.mean(1) ** 2 - res.var(1, ddof=1) / n, axis=1)
        return jnp.mean(res ** 2, axis=(1, 2)), grouped, corrected   # per condition

    return evaluate


def run(config: Path, name: str, seed: int, root: Path, src_root: Path, path: str, monitor_only: bool, teacher: str) -> None:
    import jax

    cfg = json.loads(Path(config).read_text())
    if monitor_only:
        cfg["aux"] = {"kind": "mean_velocity", "weight": 0.0, "every": 1, "start": 0}
    if (cfg.get("aux") or {}).get("kind") != "mean_velocity":
        raise SystemExit("the config has no grouped velocity matching term; pass --monitor-only to record it at weight 0")
    out = root / "converge" / name / f"seed_{seed}"
    if (out / "done.json").exists():
        print(f"{out}: already done")
        return
    out.mkdir(parents=True, exist_ok=True)
    if not any(d.platform == "gpu" for d in jax.devices()):
        raise SystemExit(f"no GPU visible to JAX: {jax.devices()}")
    data, spec = StdData(path), load_spec()
    train_ad = model_data(data, spec, cfg, src_root, str(src_root / "unimol_embed.npz"), teacher)
    cf, _ = build(train_ad, cfg, seed)
    sampler = make_sampler(cf, cfg["batch_size"])
    K = int(cfg.get("conditions_per_batch", 1))
    step_fn = make_step(cf.solver, cfg.get("aux"), target_means(cf), K)
    sets = eval_sets(cf, train_ad, data)
    evaluate = make_eval(cf.solver)
    eval_keys = jax.random.split(jax.random.PRNGKey(12345), T_DRAWS)   # the same draws for every arm, seed and step

    def held_out(step: int, fh) -> None:
        params = cf.solver.vf_state.params
        for split, s in sets.items():
            fm, grouped, corr, seen = {}, {}, {}, set()
            for ci, chunk in enumerate(s["chunks"]):
                vals = [evaluate(params, jax.random.fold_in(k, ci), chunk["source"], chunk["target"], chunk["condition"]) for k in eval_keys]
                f = np.mean([np.asarray(v[0]) for v in vals], 0)
                g = np.mean([np.asarray(v[1]) for v in vals], 0)
                c = np.mean([np.asarray(v[2]) for v in vals], 0)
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
            total, fm, term, _ = (float(v) for v in step_fn(step_rng, sampler.sample_many(rng_np, K)))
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
        "name": name, "seed": seed, "config": str(config), "monitor_only": monitor_only,
        "covariates": cfg.get("covariates", ["drug", "dose", "teacher"]), "weight": cfg["aux"]["weight"], "steps": steps,
        "seconds": time.monotonic() - start, "job": os.environ.get("SLURM_JOB_ID"), "host": os.uname().nodename}, indent=1) + "\n")
    print("CONVERGE_COMPLETE", name, seed, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--root", required=True, help="ablation root (converge/ is written here)")
    p.add_argument("--src", required=True, help="standard-benchmark root (teacher/, unimol_embed.npz)")
    p.add_argument("--file", default=DEFAULT_FILE)
    p.add_argument("--teacher", default="std_autodec_v2.npz")
    p.add_argument("--monitor-only", action="store_true", help="record the grouped loss at weight 0 (the run trains without it)")
    a = p.parse_args(argv)
    run(Path(a.config), a.name, a.seed, Path(a.root), Path(a.src), a.file, a.monitor_only, a.teacher)


if __name__ == "__main__":
    main()
