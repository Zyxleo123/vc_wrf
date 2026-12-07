"""Raw-number ablation tables and figures for the report's analysis section, from saved score rows only.

Everything is reported as the metric's own value (mean over conditions, each condition averaged over its
seeds); nothing is divided by a reference. Each row also carries its paired difference from the full method
with a 95% bootstrap interval over conditions.

Standard sci-Plex 3 benchmark (3 cell lines; unseen drugs = 108 conditions, unseen combinations = 650),
every arm generated and calibrated with the protocol of the main runs:
  components   flow-matching backbone / + embedding / + grouped velocity matching / + both (Ours, retrained here)
  weight       grouped-velocity-matching weight lambda = 0, 1, 10 (Ours), 100
  group        cells per condition group n = 32, 128 (Ours), 512
  embedding    how the embedding is built: regression MLP, similarity (structure), similarity (+ annotation, Ours),
               and the oracle embedding (measured, not a prediction) fed to the same trained model
  protocol     Ours with and without the generation protocol (centring + zero-rate transport); final checkpoint
Held-out-dose panel (A549, 26 HDAC inhibitors; validation 9 / test 17 conditions) and the dose gain (9 validation drugs):
  components, weight, and embedding size k = 10, 20 (Ours), 40, 78
Convergence of the grouped velocity matching loss with and without the embedding (sciplex_ablation.converge).

usage: python -m sciplex_ablation.collect [--skip-dose]
Writes <abl_root>/tables/*.csv, <abl_root>/fig/*.{pdf,png} and docs/ablation/tables.md.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ABL_ROOT = Path(os.environ.get("ABL_ROOT", REPO / "results" / "report" / "ablation"))
STD_SRC = Path(os.environ.get("STD_SRC", REPO / "results" / "standard"))
INTERP_SRC = Path(os.environ.get("INTERP_SRC", REPO / "results" / "interp"))
N_BOOT = 5000

STD_METRICS = [("rmse_all", "All RMSE"), ("edist_all", "All E-dist"), ("emd_all", "All EMD"), ("mmd2", "MMD²"),
               ("rmse_de20", "DE20 RMSE"), ("edist_de20", "DE20 E-dist"), ("emd_de20", "DE20 EMD"),
               ("rmse_de40", "DE40 RMSE"), ("edist_de40", "DE40 E-dist"), ("emd_de40", "DE40 EMD")]
PANEL_METRICS = [("mmd2", "MMD²"), ("rmse_mean_deg50", "Top-50 DEG RMSE"), ("rmse_mean_all", "All-gene RMSE"),
                 ("rmse_mean_program", "Proliferation RMSE")]
STD_SPLITS = [("ood", "Unseen drugs"), ("test", "Unseen drug-dose-cell combinations"), ("val", "Validation (held-out combinations, used for checkpoint selection)")]
FULL = "abl_full_cal_cv"
STD_TABLES = {
    "components": ("Component ablation", FULL, [
        ("Flow matching backbone", "abl_base_cal_cv"), ("+ condition response embedding", "abl_emb_cal_cv"),
        ("+ grouped velocity matching", "abl_gvm_cal_cv"), ("+ both (Ours)", FULL)]),
    "weight": ("Grouped velocity matching weight λ", FULL, [
        ("λ = 0", "abl_emb_cal_cv"), ("λ = 1", "abl_l1_cal_cv"), ("λ = 10 (Ours)", FULL), ("λ = 100", "abl_l100_cal_cv")]),
    "group": ("Cells per condition group n", FULL, [
        ("n = 32", "abl_n32_cal_cv"), ("n = 128 (Ours)", FULL), ("n = 512", "abl_n512_cal_cv")]),
    "embedding": ("How the embedding is built (main runs)", "ours_v2_cal_cv", [
        ("Regression MLP on structure", "ours_cal_cv"), ("Similarity-weighted, structure only", "ours_v2s_cal_cv"),
        ("Similarity-weighted, structure + annotation (Ours)", "ours_v2_cal_cv"),
        ("Ours, retrained for the ablations", FULL),
        ("Oracle embedding, same trained model (reference, not a prediction)", "abl_oracle_cal_cv")]),
    "protocol": ("Generation protocol and checkpoint", FULL, [
        ("Ours", FULL), ("without centring and zero-rate transport", "abl_full"),
        ("final checkpoint instead of best validation MMD², no protocol", "abl_full_final"),
        ("Vehicle cells (no drug effect; reference)", "vehicle"), ("Replicate well (reference)", "replicate")]),
}
P_FULL = "z70_lr3e4_mv10_t"
PANEL_TABLES = {
    "components": ("Component ablation", [
        ("Flow matching backbone", "z70_k8_res_lr3e4"), ("+ condition response embedding", "z70_lr3e4_t"),
        ("+ grouped velocity matching", "z70_lr3e4_mv10"), ("+ both (Ours)", P_FULL)]),
    "weight": ("Grouped velocity matching weight λ", [
        ("λ = 0", "z70_lr3e4_t"), ("λ = 1", "z70_lr3e4_mv1_t"), ("λ = 10 (Ours)", P_FULL), ("λ = 100", "z70_lr3e4_mv100_t")]),
    "size": ("Embedding size k", [
        ("k = 10", "z70_lr3e4_mv10_t10"), ("k = 20 (Ours)", P_FULL), ("k = 40", "z70_lr3e4_mv10_t40"), ("k = 78", "z70_lr3e4_mv10_t78")]),
}


def fmt(v: float, metric: str) -> str:
    return f"{v:.4f}" if (metric.startswith(("mmd", "rmse_all", "emd")) or abs(v) < 0.1) else f"{v:.3f}"


def paired(a: pd.Series, b: pd.Series, rng) -> tuple[float, float, float, int]:
    """mean(a - b) over shared conditions with a 95% bootstrap CI that resamples conditions."""
    idx = a.index.intersection(b.index)
    d = (a.loc[idx] - b.loc[idx]).to_numpy()
    boot = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), len(d)


def build(per: pd.DataFrame, rows, ref: str, metrics, extra: dict | None = None) -> pd.DataFrame:
    """One record per (row, metric): mean, per-seed SD when seeds exist, paired difference from `ref`."""
    rng = np.random.default_rng(0)
    have = set(per.index.get_level_values(0))
    out = []
    for label, method in rows:
        if method not in have:
            print(f"  (missing: {method})", flush=True)
            continue
        for m, name in metrics:
            a = per.loc[method][m].dropna()
            rec = {"row": label, "method": method, "metric": m, "metric_name": name, "mean": float(a.mean()), "n": len(a)}
            if ref in have and method != ref:
                d, lo, hi, n = paired(a, per.loc[ref][m].dropna(), rng)
                rec |= {"delta": d, "ci_low": lo, "ci_high": hi, "n_paired": n}
            out.append(rec)
    return pd.DataFrame(out)


def md(table: pd.DataFrame, metrics, extra_cols: dict | None = None) -> list[str]:
    """Rows x metrics; a cell is `mean (difference from Ours)`, starred when the 95% interval excludes 0."""
    if table.empty:
        return ["(no rows scored yet)", ""]
    heads = [n for _, n in metrics] + list((extra_cols or {}).keys())
    lines = ["| | " + " | ".join(heads) + " |", "|---" + "|---:" * len(heads) + "|"]
    for label in dict.fromkeys(table.row):
        part = table[table.row == label].set_index("metric")
        cells = []
        for m, _ in metrics:
            if m not in part.index:
                cells.append("")
                continue
            r = part.loc[m]
            cell = fmt(r["mean"], m)
            if "delta" in r and pd.notna(r.get("delta")):
                star = "*" if (r["ci_low"] > 0 or r["ci_high"] < 0) else ""
                cell += f" ({r['delta']:+.4f}{star})"
            cells.append(cell)
        for col in (extra_cols or {}).values():
            cells.append(col.get(part["method"].iloc[0], ""))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines + [""]


# ---- inputs -----------------------------------------------------------------------------------------
def std_scores(split: str) -> pd.DataFrame:
    cols = [m for m, _ in STD_METRICS]
    frames = []
    for root in (STD_SRC, ABL_ROOT):
        path = root / "scores" / f"{split}.jsonl"
        if path.exists():
            df = pd.read_json(path, lines=True)
            if root == STD_SRC:  # references are rescored identically under the ablation root; keep one copy
                df = df[~df.method.isin(["vehicle", "replicate"]) | (not (ABL_ROOT / "scores" / f"{split}.jsonl").exists())]
            frames.append(df[["method", "seed", "condition", *cols]])
        else:
            print(f"  (no scores at {path})", flush=True)
    return pd.concat(frames) if frames else pd.DataFrame(columns=["method", "seed", "condition", *cols])


def panel_scores(split: str, variants: list[str]) -> pd.DataFrame:
    rows = []
    for v in variants:
        for path in sorted((INTERP_SRC / "cellflow" / v).glob(f"seed_*/{split}_sample_s0/per_condition.jsonl")):
            seed = int(path.parent.parent.name.split("_")[1])
            rows += [{"method": v, "seed": seed, **json.loads(l)} for l in path.read_text().splitlines() if l.strip()]
    cols = ["method", "seed", "condition", *[m for m, _ in PANEL_METRICS]]
    return pd.DataFrame(rows)[cols] if rows else pd.DataFrame(columns=cols)


def dose_gain(panel: str) -> pd.DataFrame:
    """Median dose gain over the 9 validation drugs for every arm with a sweep, in the isolated study root."""
    from sciplex_interp import dose_gain as dg, dose_sweep
    root = ABL_ROOT / "interp"
    if not (root / "figures" / "dose" / P_FULL).exists():
        print(f"  (no dose sweeps under {root}; dose gain skipped)", flush=True)
        return pd.DataFrame()
    dose_sweep.collect(P_FULL, root, panel)
    curves = pd.read_csv(root / "figures" / "dose" / "curves.csv")
    models = [m for m in curves.model.unique() if m not in ("measured", "rep1", "rep2")]
    table = dg.by_drug(curves, models)
    summary, pairs = dg.medians(table, P_FULL)
    table.to_csv(ABL_ROOT / "tables" / "dose_gain_by_drug.csv", index=False)
    pairs.to_csv(ABL_ROOT / "tables" / "dose_gain_paired.csv", index=False)
    return summary


# ---- figures ----------------------------------------------------------------------------------------
def setup():
    try:  # the report's paper-size style when it is there, else the poster's at paper size
        from sciplex_report.style import setup_mpl
        return setup_mpl()
    except Exception:  # noqa: BLE001
        from sciplex_poster.style import setup_mpl
        plt = setup_mpl()
        plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                             "axes.linewidth": 0.8, "lines.linewidth": 1.4, "lines.markersize": 4, "xtick.major.size": 3,
                             "ytick.major.size": 3, "xtick.major.width": 0.8, "ytick.major.width": 0.8, "axes.labelpad": 3})
        return plt


def boot_ci(x: np.ndarray, rng) -> tuple[float, float]:
    b = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def fig_sensitivity(plt, std: dict, panel: dict, out: Path) -> None:
    """MMD² (raw) against each hyperparameter; bars = 95% bootstrap CI over conditions."""
    from sciplex_poster.style import CELLFLOW, OURS
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.0))
    sweeps = [("λ (grouped velocity matching weight)", STD_TABLES["weight"][2], ["0", "1", "10", "100"], "10", std),
              ("n (cells per condition group)", STD_TABLES["group"][2], ["32", "128", "512"], "128", std),
              ("k (embedding size)", PANEL_TABLES["size"][1], ["10", "20", "40", "78"], "20", panel)]
    for ax, (xlabel, rows, ticks, ours, src) in zip(axes, sweeps):
        series = ([("ood", "Unseen drugs", OURS, "o"), ("test", "Unseen combinations", CELLFLOW, "s")] if src is std
                  else [("test", "Held-out doses, test", OURS, "o"), ("val", "Held-out doses, validation", CELLFLOW, "s")])
        for split, label, color, marker in series:
            per = src.get(split)
            if per is None or per.empty:
                continue
            have = set(per.index.get_level_values(0))
            xs, ys, lo, hi = [], [], [], []
            for i, (_, method) in enumerate(rows):
                if method in have:
                    v = per.loc[method]["mmd2"].dropna().to_numpy()
                    a, b = boot_ci(v, rng)
                    xs.append(i); ys.append(v.mean()); lo.append(v.mean() - a); hi.append(b - v.mean())
            if xs:
                ax.errorbar(xs, ys, yerr=[lo, hi], color=color, marker=marker, label=label, capsize=0, zorder=3)
        ax.set_xticks(range(len(ticks)), ticks)
        ax.get_xticklabels()[ticks.index(ours)].set_fontweight("bold")
        ax.set_xlabel(xlabel)
        ax.set_ylim(bottom=0)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, handlelength=1.6)
    axes[0].set_ylabel("MMD² (lower is better)")
    fig.subplots_adjust(wspace=0.38)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"abl_sensitivity.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / 'abl_sensitivity'}.{{pdf,png}}", flush=True)


def fig_similarity(plt, out: Path) -> None:
    """Cosine between the embedding's predicted mean shift and the measured one against the temperature."""
    path = ABL_ROOT / "tables" / "similarity.csv"
    if not path.exists():
        print("  (no similarity.csv; figure skipped)", flush=True)
        return
    df = pd.read_csv(path)
    names = {"unimol_pc32": "Uni-Mol", "rdkit": "RDKit descriptors", "morgan": "Morgan fingerprint",
             "structure3": "All three structure views", "pathway2": "Annotated pathway", "target": "Annotated target"}
    colors = dict(zip(names, ["#043673", "#008F91", "#CC79A7", "#000000", "#C41230", "#8C8C8C"]))
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.3), sharey=True)
    for ax, (split, title) in zip(axes, [("train", "Seen drugs, leave-one-drug-out"), ("ood", "Unseen drugs")]):
        for rep, label in names.items():
            part = df[(df.kind == "similarity") & (df.representation == rep) & (df.split == split)].sort_values("tau")
            if part.empty:
                continue
            ax.plot(np.log10(part.tau), part.cos, color=colors[rep], marker="o", label=label)
            u = df[(df.kind == "uniform average") & (df.representation == rep) & (df.split == split)]
            if len(u):
                ax.plot([np.log10(part.tau.max()) + 0.45], u.cos, color=colors[rep], marker="o", markerfacecolor="white", ls="none")
        taus = sorted(df[df.kind == "similarity"].tau.unique())
        ax.set_xticks([*np.log10(taus), np.log10(max(taus)) + 0.45], [f"{t:g}" for t in taus] + ["∞"])
        ax.set_xlabel("Temperature τ of the similarity weights")
        ax.set_title(title, loc="left", fontsize=plt.rcParams["axes.labelsize"])
    axes[0].set_ylabel("Cosine, predicted vs measured\nmean shift")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"abl_similarity.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / 'abl_similarity'}.{{pdf,png}}", flush=True)


# ---- convergence of the grouped velocity matching loss ------------------------------------------------
CONVERGE = [("emb_gvm", "With embedding, trained with grouped velocity matching (Ours)"),
            ("noemb_gvm", "Without embedding, trained with grouped velocity matching"),
            ("emb_monitor", "With embedding, loss recorded only (λ = 0)"),
            ("noemb_monitor", "Without embedding, loss recorded only (λ = 0)")]
CONVERGE_SETS = {
    "converge": ("Standard sci-Plex 3 benchmark", "std", [("train", "Training conditions"), ("val", "Held-out combinations"), ("ood", "Unseen drugs")]),
    "converge_panel": ("Held-out-dose panel (A549, 26 HDAC inhibitors)", "panel",
                       [("train", "Training doses"), ("val", "Held-out doses, validation"), ("test", "Held-out doses, test")]),
}


def converge_rows(sub: str = "converge") -> pd.DataFrame:
    frames = []
    for name, _ in CONVERGE:
        for path in sorted((ABL_ROOT / sub / name).glob("seed_*/eval_loss.csv")):
            if not (path.parent / "done.json").exists():
                print(f"  (unfinished: {path.parent})", flush=True)
                continue
            df = pd.read_csv(path)
            df["arm"], df["seed"] = name, int(path.parent.name.split("_")[1])
            frames.append(df)
    return pd.concat(frames) if frames else pd.DataFrame()


def converge_md(df: pd.DataFrame, sub: str = "converge") -> list[str]:
    steps = [1000, 5000, 10000, 30000]
    dataset, _, splits = CONVERGE_SETS[sub]
    out = [f"## Convergence of the grouped velocity matching loss, with and without the condition response embedding: {dataset}", "",
           "Same model and training as Ours, 3 seeds. The loss is evaluated with the current "
           "weights on fixed sets of conditions (128 control and 128 measured cells per condition or replicate well, the same cells, couplings "
           "and times for every arm). Values are the noise-corrected loss (the squared error of the mean velocity, with "
           "the sampling variance of a 128-cell average removed), mean over seeds [lowest, highest seed]; in brackets after "
           "the last step, the loss as trained (not corrected).", ""]
    for split, title in splits:
        part = df[df.split == split]
        out += [f"### {title} ({int(part.n_conditions.iloc[0])} {'conditions' if sub == 'converge' else 'condition-replicate wells'})", "",
                "| | " + " | ".join(f"step {s:,}" for s in steps) + " | lowest (at step) | flow matching loss, step 30,000 |",
                "|---" + "|---:" * (len(steps) + 2) + "|"]
        for arm, label in CONVERGE:
            a = part[part.arm == arm]
            if a.empty:
                continue
            by = a.groupby("step")
            cells = []
            for st in steps:
                v = a[a.step == st].grouped_loss_corrected
                cell = f"{v.mean():.4f} [{v.min():.4f}, {v.max():.4f}]"
                if st == steps[-1]:
                    cell += f" ({a[a.step == st].grouped_loss.mean():.4f})"
                cells.append(cell)
            mean_curve = by.grouped_loss_corrected.mean()
            cells.append(f"{mean_curve.min():.4f} ({int(mean_curve.idxmin()):,})")
            cells.append(f"{a[a.step == steps[-1]].flow_matching_loss.mean():.4f}")
            out.append(f"| {label} | " + " | ".join(cells) + " |")
        out.append("")
    return out


def fig_convergence(plt, df: pd.DataFrame, out: Path, sub: str = "converge") -> None:
    """Loss as trained against the training step, on the three fixed evaluation sets; bands = range over seeds."""
    from sciplex_poster.style import CELLFLOW, OURS
    from matplotlib.lines import Line2D
    look = {"emb_gvm": (OURS, "-"), "noemb_gvm": (CELLFLOW, "-"), "emb_monitor": (OURS, (0, (3, 2))), "noemb_monitor": (CELLFLOW, (0, (3, 2)))}
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.1), sharey=True)
    _, tag, splits = CONVERGE_SETS[sub]
    for ax, (split, title) in zip(axes, splits):
        part = df[(df.split == split) & (df.step >= 100)]
        for arm, _ in CONVERGE:
            a = part[part.arm == arm]
            if a.empty:
                continue
            g = a.groupby("step").grouped_loss
            color, ls = look[arm]
            ax.fill_between(g.min().index, g.min(), g.max(), color=color, alpha=0.15, linewidth=0)
            ax.plot(g.mean().index, g.mean(), color=color, ls=ls)
        last = part[part.step == part.step.max()]
        floor = float((last.grouped_loss - last.grouped_loss_corrected).mean())
        ax.axhline(floor, color="#8C8C8C", lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Training step")
        ax.set_title(title, loc="left", fontsize=plt.rcParams["axes.labelsize"])
    axes[0].set_ylabel("Grouped velocity\nmatching loss")
    handles = [Line2D([], [], color=OURS, label="With embedding"), Line2D([], [], color=CELLFLOW, label="Without embedding"),
               Line2D([], [], color="black", label="Trained with the loss (λ = 10)"),
               Line2D([], [], color="black", ls=(0, (3, 2)), label="Recorded only (λ = 0)"),
               Line2D([], [], color="#8C8C8C", lw=0.8, ls=":", label="Sampling floor of a 128-cell mean")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"abl_convergence_{tag}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / f'abl_convergence_{tag}'}.{{pdf,png}}", flush=True)



# ---- main -------------------------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panel", default=os.environ.get("PANEL", "/zfsauton/scratch/yixiz/sciplex3/processed/a549_hdaci_v1.h5ad"))
    p.add_argument("--skip-dose", action="store_true")
    p.add_argument("--docs", default=str(REPO / "docs" / "ablation"))
    a = p.parse_args(argv)
    tables, figs, docs = ABL_ROOT / "tables", ABL_ROOT / "fig", Path(a.docs)
    for d in (tables, figs, docs):
        d.mkdir(parents=True, exist_ok=True)
    out = ["# Ablation and analysis tables (generated by `python -m sciplex_ablation.collect`)", "",
           "Raw metric values: mean over conditions, each condition averaged over 3 training seeds; lower is better. "
           "In brackets: the paired difference from the row marked Ours (row − Ours, so a positive number means Ours is "
           "lower), starred when its 95% bootstrap interval over conditions excludes 0.", ""]

    std = {}
    for split, title in STD_SPLITS:
        df = std_scores(split)
        if df.empty:
            continue
        per = df.groupby(["method", "condition"])[[m for m, _ in STD_METRICS]].mean()
        std[split] = per
        n = per.index.get_level_values(1).nunique()
        out += [f"## Standard sci-Plex 3 benchmark: {title.lower()} ({n} conditions)", ""]
        for key, (name, ref, rows) in STD_TABLES.items():
            print(f"std {split} {key}", flush=True)
            t = build(per, rows, ref, STD_METRICS)
            t.to_csv(tables / f"std_{split}_{key}.csv", index=False)
            out += [f"### {name}", "", *md(t, STD_METRICS)]

    gain = pd.DataFrame() if a.skip_dose else dose_gain(a.panel)
    gain_col = {}
    if len(gain):
        gain.to_csv(tables / "dose_gain_median.csv", index=False)
        g = gain[gain.axis == "effect"].set_index("model")
        gain_col = {"Dose gain (median of 9 validation drugs)": {
            m: f"{r.gain:.2f} [seeds {r.seed_low:.2f}–{r.seed_high:.2f}]" for m, r in g.iterrows()}}
    variants = sorted({m for _, rows in PANEL_TABLES.values() for _, m in rows})
    panel = {}
    for split, title in (("test", "test, 17 conditions"), ("val", "validation, 9 conditions")):
        df = panel_scores(split, variants)
        if df.empty:
            continue
        per = df.groupby(["method", "condition"])[[m for m, _ in PANEL_METRICS]].mean()
        panel[split] = per
        out += [f"## Held-out-dose panel (A549, 26 HDAC inhibitors): {title}", ""]
        for key, (name, rows) in PANEL_TABLES.items():
            print(f"panel {split} {key}", flush=True)
            t = build(per, rows, P_FULL, PANEL_METRICS)
            t.to_csv(tables / f"panel_{split}_{key}.csv", index=False)
            out += [f"### {name}", "", *md(t, PANEL_METRICS, gain_col if split == "val" else None)]
    if gain_col:
        out += ["Dose gain: 0 = the generated response ignores dose, 1 = it moves with dose as much as the measured "
                "response (on each drug's top-50 DEG direction). Replicate wells score "
                f"{float(gain[(gain.axis == 'effect') & (gain.model == 'oracle')].gain.iloc[0]):.2f}.", ""]

    sim = tables / "similarity.csv"
    if sim.exists():
        df = pd.read_csv(sim)
        meta = json.loads((tables / "similarity_meta.json").read_text())
        out += ["## Similarity weights of the condition response embedding (embedding alone, no flow model)", "",
                "Cosine between the embedding's predicted mean shift and the measured one / RMSE of the predicted mean over "
                "all genes. Seen drugs are scored leave-one-drug-out (what the method may use to choose); unseen drugs are "
                "the 9 held-out drugs. τ = ∞ is the plain average of all seen drugs.", ""]
        best = []
        for rep in dict.fromkeys(df[df.kind == "similarity"].representation):
            part = df[(df.kind == "similarity") & (df.representation == rep)]
            tr = part[part.split == "train"].set_index("tau")
            od = part[part.split == "ood"].set_index("tau")
            t_star = tr.cos.idxmax()
            rid = df[(df.kind == "ridge regression") & (df.representation == rep)].set_index("split")
            uni = df[(df.kind == "uniform average") & (df.representation == rep)].set_index("split")
            best.append(f"| {rep} | {t_star:g} | {tr.cos[t_star]:.3f} | {od.cos[t_star]:.3f} | {od.rmse[t_star]:.4f} | "
                        f"{od.cos.max():.3f} (τ = {od.cos.idxmax():g}) | {uni.cos['ood']:.3f} | {rid.cos['ood']:.3f} | {rid.rmse['ood']:.4f} |")
        no_eff = float(df[(df.split == "ood")].rmse_no_effect.iloc[0])
        out += ["| Drug description | τ chosen on seen drugs | cosine, seen drugs | cosine, unseen drugs | RMSE, unseen drugs | "
                "best cosine on unseen drugs (hindsight) | uniform average (τ = ∞), unseen | ridge regression, unseen cosine | ridge RMSE |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|", *best, "",
                f"RMSE of predicting no shift on the unseen drugs: {no_eff:.4f}. Oracle projection on the {meta['k']}-direction basis: "
                f"cosine {meta['oracle_projection']['ood']['cos']:.3f}, RMSE {meta['oracle_projection']['ood']['rmse']:.4f}.", ""]
        files = df[df.kind == "file"].pivot_table(index="representation", columns="split", values=["cos", "rmse", "size"])
        out += ["Embeddings the trained models used:", "", "| Embedding | cosine, unseen drugs | RMSE, unseen drugs | size ÷ measured, unseen drugs | cosine, unseen combinations |",
                "|---|---:|---:|---:|---:|"]
        out += [f"| {i} | {r[('cos', 'ood')]:.3f} | {r[('rmse', 'ood')]:.4f} | {r[('size', 'ood')]:.2f} | {r[('cos', 'test')]:.3f} |"
                for i, r in files.iterrows()] + [""]

    conv = {}
    for sub, (_, tag, _) in CONVERGE_SETS.items():
        df = converge_rows(sub)
        if len(df):
            conv[sub] = df
            df.to_csv(tables / f"convergence_eval_{tag}.csv", index=False)
            out += converge_md(df, sub)
        else:
            print(f"  (no finished convergence runs under {sub})", flush=True)

    (docs / "tables.md").write_text("\n".join(out) + "\n")
    print(f"wrote {docs / 'tables.md'}", flush=True)
    plt = setup()
    fig_sensitivity(plt, std, panel, figs)
    fig_similarity(plt, figs)
    for sub, df in conv.items():
        fig_convergence(plt, df, figs, sub)


if __name__ == "__main__":
    main()
