"""LaTeX tables of the analysis and ablation results for the report, drawn from saved CSV/JSON only.

Reads what sciplex_ablation.collect, .similarity, .case_unseen, .converge and .converge_panel wrote under the
ablation root and writes one tabular per file into the report's tab/ directory (booktabs, raw values, the style of
the report's main tables). A value carries a star when the 95% bootstrap interval over conditions of its paired
difference from the row of Ours excludes zero. Missing inputs leave '--' in the cell, so the tables can be rebuilt
as soon as further scores land.

  abl_components   flow matching backbone / + embedding / + grouped velocity matching / Ours, on test conditions
  abl_hparams      lambda, n and k sweeps
  abl_embedding    how the embedding of an unseen drug is built: embedding alone and generated cells
  abl_similarity   drug descriptor and temperature of the similarity weights (embedding alone)
  abl_checks       retraining, checkpoint selection and calibration checks
  abl_convergence  grouped velocity matching loss during training, with and without the embedding
  abl_case         mean shifts reconstructed from the embedding (results-section case study)

usage: python -m sciplex_ablation.latex [--root results/report/ablation] [--out vc_11781/tab]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DASH = "--"


def num(v) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return DASH
    a = abs(v)
    return f"{v:.4f}" if a < 0.1 else (f"{v:.3f}" if a < 10 else f"{v:.1f}")


class Csv:
    """One collect table: (row label, metric) -> mean and starred paired difference."""

    def __init__(self, path: Path):
        self.df = pd.read_csv(path) if path.exists() else None
        if self.df is None:
            print(f"  (missing {path.name})", flush=True)

    def cell(self, row: str, metric: str, ours: bool = False) -> str:
        if self.df is None:
            return DASH
        r = self.df[(self.df.row == row) & (self.df.metric == metric)]
        if r.empty or not np.isfinite(r["mean"].iloc[0]):
            return DASH
        r = r.iloc[0]
        s = num(float(r["mean"]))
        decimals = len(s.split(".")[1]) if "." in s else 0
        visible = abs(float(r.delta)) >= 0.5 * 10 ** (-decimals)
        if not ours and visible and np.isfinite(r.ci_low) and np.isfinite(r.ci_high) and (r.ci_low > 0 or r.ci_high < 0):
            s += "$^{*}$"
        return s

    def n(self, metric: str = "mmd2") -> int | None:
        if self.df is None:
            return None
        return int(self.df[self.df.metric == metric]["n"].max())


def write(out: Path, name: str, lines: list[str]) -> None:
    (out / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {out / name}.tex", flush=True)


def bold_row(cells: list[str]) -> list[str]:
    """Rows of Ours are marked by their label, not by bold (bold would read as 'lowest')."""
    return cells


# ---- components ------------------------------------------------------------------------------------------------
COMP_ROWS = [("Flow matching backbone", "Flow matching backbone"),
             ("+ condition response embedding", "+ condition response embedding"),
             ("+ grouped velocity matching", "+ grouped velocity matching"),
             ("Ours (both)", "+ both (Ours)")]


def components(T: Path, out: Path) -> None:
    pt, ood, val = Csv(T / "panel_test_components.csv"), Csv(T / "std_ood_components.csv"), Csv(T / "std_val_components.csv")
    combo = Csv(T / "std_test_components.csv")  # unseen drug-dose-cell-line combinations (the benchmark's test split)
    lines = ["\\begin{tabular}{lcccccccccc}", "\\toprule",
             f" & \\multicolumn{{3}}{{c}}{{HDAC panel, test doses ({pt.n() or 17})}} & "
             f"\\multicolumn{{3}}{{c}}{{sci-Plex~3, unseen drugs ({ood.n() or 108})}} & "
             f"\\multicolumn{{3}}{{c}}{{sci-Plex~3, unseen combinations ({combo.n() or 650})}} & "
             f"sci-Plex~3, val. ({val.n() or 142}) \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-11}",
             " & MMD$^2$ & RMSE top-50 & RMSE all & MMD$^2$ & RMSE all & RMSE DE20 & MMD$^2$ & RMSE all & RMSE DE20 & MMD$^2$ \\\\",
             "\\midrule"]
    for label, key in COMP_ROWS:
        ours = key.endswith("(Ours)")
        cells = [pt.cell(key, "mmd2", ours), pt.cell(key, "rmse_mean_deg50", ours), pt.cell(key, "rmse_mean_all", ours),
                 ood.cell(key, "mmd2", ours), ood.cell(key, "rmse_all", ours), ood.cell(key, "rmse_de20", ours),
                 combo.cell(key, "mmd2", ours), combo.cell(key, "rmse_all", ours), combo.cell(key, "rmse_de20", ours),
                 val.cell(key, "mmd2", ours)]
        lines.append(f"{label} & " + " & ".join(bold_row(cells) if ours else cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out, "abl_components", lines)


# ---- hyperparameters -------------------------------------------------------------------------------------------
def hparams(T: Path, out: Path) -> None:
    pv, pt = Csv(T / "panel_val_weight.csv"), Csv(T / "panel_test_weight.csv")
    kv, kt = Csv(T / "panel_val_size.csv"), Csv(T / "panel_test_size.csv")
    sw = {s: Csv(T / f"std_{s}_weight.csv") for s in ("val", "ood")}
    sg = {s: Csv(T / f"std_{s}_group.csv") for s in ("val", "ood")}
    gpath = T / "dose_gain_median.csv"
    gain = {}
    if gpath.exists():
        g = pd.read_csv(gpath)
        gain = {r.model: r.gain for r in g[g.axis == "effect"].itertuples()}
    G = lambda m: f"{gain[m]:.2f}" if m in gain else DASH
    lines = ["\\begin{tabular}{llcccccc}", "\\toprule",
             " & & \\multicolumn{3}{c}{HDAC panel (held-out doses)} & \\multicolumn{3}{c}{sci-Plex~3 standard} \\\\",
             "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
             " & & MMD$^2$, val. & MMD$^2$, test & Dose gain, val. & MMD$^2$, val. & MMD$^2$, unseen & RMSE DE20, unseen \\\\",
             "\\midrule"]
    lam = [("0", "λ = 0", "z70_lr3e4_t"), ("1", "λ = 1", "z70_lr3e4_mv1_t"), ("10", "λ = 10 (Ours)", "z70_lr3e4_mv10_t"),
           ("100", "λ = 100", "z70_lr3e4_mv100_t")]
    for i, (v, key, model) in enumerate(lam):
        ours = "(Ours)" in key
        cells = [pv.cell(key, "mmd2", ours), pt.cell(key, "mmd2", ours), G(model),
                 sw["val"].cell(key, "mmd2", ours), sw["ood"].cell(key, "mmd2", ours), sw["ood"].cell(key, "rmse_de20", ours)]
        head = "$\\lambda$" if i == 0 else ""
        lines.append(f"{head} & {v} & " + " & ".join(bold_row(cells) if ours else cells) + " \\\\")
    lines.append("\\midrule")
    for i, (v, key) in enumerate([("32", "n = 32"), ("128", "n = 128 (Ours)"), ("512", "n = 512")]):
        ours = "(Ours)" in key
        pkey = "λ = 10 (Ours)"
        cells = ([pv.cell(pkey, "mmd2", True), pt.cell(pkey, "mmd2", True), G("z70_lr3e4_mv10_t")] if ours else [DASH] * 3) + \
                [sg["val"].cell(key, "mmd2", ours), sg["ood"].cell(key, "mmd2", ours), sg["ood"].cell(key, "rmse_de20", ours)]
        head = "$n$" if i == 0 else ""
        lines.append(f"{head} & {v} & " + " & ".join(bold_row(cells) if ours else cells) + " \\\\")
    lines.append("\\midrule")
    ks = [("10", "k = 10", "z70_lr3e4_mv10_t10"), ("20", "k = 20 (Ours)", "z70_lr3e4_mv10_t"),
          ("40", "k = 40", "z70_lr3e4_mv10_t40"), ("78", "k = 78", "z70_lr3e4_mv10_t78")]
    for i, (v, key, model) in enumerate(ks):
        ours = "(Ours)" in key
        skey = "λ = 10 (Ours)"
        cells = [kv.cell(key, "mmd2", ours), kt.cell(key, "mmd2", ours), G(model)] + \
                ([sw["val"].cell(skey, "mmd2", True), sw["ood"].cell(skey, "mmd2", True), sw["ood"].cell(skey, "rmse_de20", True)]
                 if ours else [DASH] * 3)
        head = "$k$" if i == 0 else ""
        lines.append(f"{head} & {v} & " + " & ".join(bold_row(cells) if ours else cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out, "abl_hparams", lines)


# ---- embedding construction ------------------------------------------------------------------------------------
def embedding(T: Path, out: Path) -> None:
    sim = pd.read_csv(T / "similarity.csv") if (T / "similarity.csv").exists() else None
    meta = json.loads((T / "similarity_meta.json").read_text()) if (T / "similarity_meta.json").exists() else {}
    gen, prot = Csv(T / "std_ood_embedding.csv"), Csv(T / "std_ood_protocol.csv")

    def alone(kind: str, rep: str | None = None) -> list[str]:
        if sim is None:
            return [DASH] * 3
        r = sim[(sim.kind == kind) & (sim.split == "ood")]
        if rep is not None:
            r = r[r.representation == rep]
        if r.empty:
            return [DASH] * 3
        r = r.iloc[0]
        return [num(r.cos), num(r.rmse), num(r["size"])]

    no_shift = sim[(sim.split == "ood")].rmse_no_effect.iloc[0] if sim is not None else np.nan
    orc = meta.get("oracle_projection", {}).get("ood", {})
    sel = "pathway2"
    rows = [
        ("No shift (vehicle cells)", [DASH, num(no_shift), "0"],
         [prot.cell("Vehicle cells (no drug effect; reference)", m) for m in ("mmd2", "rmse_all", "rmse_de20")]),
        ("Uniform average of seen drugs ($\\tau \\to \\infty$)", alone("uniform average", sel), [DASH] * 3),
        ("Ridge regression on the descriptor", alone("ridge regression", sel), [DASH] * 3),
        ("Regression MLP on structure", alone("file", "regression MLP on structure (v1)"),
         [gen.cell("Regression MLP on structure", m) for m in ("mmd2", "rmse_all", "rmse_de20")]),
        ("Average and ridge regression (Eq.~\\ref{eq:combine}), structural descriptors", alone("file", "similarity, structure only (as trained)"),
         [gen.cell("Similarity-weighted, structure only", m) for m in ("mmd2", "rmse_all", "rmse_de20")]),
        ("Average and ridge regression (Eq.~\\ref{eq:combine}), selected descriptor (Ours)", alone("file", "similarity, structure + annotation (as trained, Ours)"),
         [gen.cell("Similarity-weighted, structure + annotation (Ours)", m, True) for m in ("mmd2", "rmse_all", "rmse_de20")]),
        ("\\textit{Measured shift projected on $V$ (oracle)}", [num(orc.get("cos")), num(orc.get("rmse")), DASH],
         [gen.cell("Oracle embedding, same trained model (reference, not a prediction)", m) for m in ("mmd2", "rmse_all", "rmse_de20")]),
    ]
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
             " & \\multicolumn{3}{c}{Embedding alone} & \\multicolumn{3}{c}{Generated cells} \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
             " & Cosine $\\uparrow$ & RMSE all & Mean size ratio & MMD$^2$ & RMSE all & RMSE DE20 \\\\", "\\midrule"]
    for i, (label, a, g) in enumerate(rows):
        if i in (1, 6):
            lines.append("\\midrule")
        lines.append(f"{label} & " + " & ".join(a + g) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out, "abl_embedding", lines)


# ---- similarity: descriptor and temperature --------------------------------------------------------------------
DESCRIPTORS = [("unimol_pc32", "Uni-Mol"), ("rdkit", "RDKit descriptors"), ("morgan", "Morgan fingerprint"),
               ("structure3", "All three structural"), ("target", "Annotated target"), ("pathway2", "Annotated pathway")]


def similarity(T: Path, out: Path) -> None:
    path = T / "similarity.csv"
    if not path.exists():
        print("  (missing similarity.csv)", flush=True)
        return
    sim = pd.read_csv(path)
    lines = ["\\begin{tabular}{lccccc}", "\\toprule",
             " & \\multicolumn{3}{c}{$\\tau$ selected on seen drugs} & \\multicolumn{2}{c}{Unseen drugs, for comparison} \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
             "Descriptor $\\phi$ & $\\tau$ & Seen (LOO) & Unseen & Best $\\tau$ in hindsight & Ridge regression \\\\", "\\midrule"]
    best_seen = None
    rows = []
    for rep, label in DESCRIPTORS:
        s = sim[(sim.kind == "similarity") & (sim.representation == rep)]
        tr, od = s[s.split == "train"].set_index("tau").cos, s[s.split == "ood"].set_index("tau").cos
        if tr.empty:
            continue
        tau = float(tr.idxmax())
        hind = float(od.idxmax())
        uni = sim[(sim.kind == "uniform average") & (sim.representation == rep) & (sim.split == "ood")].cos
        rid = sim[(sim.kind == "ridge regression") & (sim.representation == rep) & (sim.split == "ood")].cos
        rows.append((label, tau, float(tr.max()), float(od[tau]), float(od.max()), hind,
                     float(uni.iloc[0]) if len(uni) else np.nan, float(rid.iloc[0]) if len(rid) else np.nan))
        if best_seen is None or tr.max() > best_seen[1]:
            best_seen = (label, tr.max())
    for label, tau, seen, unseen, best, hind, uni, rid in rows:
        name = f"{label} (selected)" if best_seen and label == best_seen[0] else label
        lines.append(f"{name} & {tau:g} & {num(seen)} & {num(unseen)} & {num(best)} ($\\tau = {hind:g}$) & {num(rid)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out, "abl_similarity", lines)


# ---- rigor checks ----------------------------------------------------------------------------------------------
def checks(T: Path, out: Path) -> None:
    emb = {s: Csv(T / f"std_{s}_embedding.csv") for s in ("ood", "val")}
    prot = {s: Csv(T / f"std_{s}_protocol.csv") for s in ("ood", "val")}
    rows = [("Ours (main run)", emb, "Similarity-weighted, structure + annotation (Ours)", True),
            ("Ours, retrained with the ablation code", emb, "Ours, retrained for the ablations", False),
            ("Selected checkpoint, without calibration", prot, "without centring and zero-rate transport", False),
            ("Final checkpoint, without calibration", prot, "final checkpoint instead of best validation MMD², no protocol", False)]
    lines = ["\\begin{tabular}{lccccc}", "\\toprule",
             " & \\multicolumn{4}{c}{sci-Plex~3, unseen drugs} & Validation \\\\", "\\cmidrule(lr){2-5}\\cmidrule(lr){6-6}",
             " & MMD$^2$ & RMSE all & E-dist. all & RMSE DE20 & MMD$^2$ \\\\", "\\midrule"]
    for label, src, key, ours in rows:
        cells = [src["ood"].cell(key, m, ours) for m in ("mmd2", "rmse_all", "edist_all", "rmse_de20")] + [src["val"].cell(key, "mmd2", ours)]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out, "abl_checks", lines)


# ---- convergence -----------------------------------------------------------------------------------------------
ARMS = [("emb_gvm", "Embedding, $\\lambda = 10$ (Ours)"), ("noemb_gvm", "No embedding, $\\lambda = 10$"),
        ("emb_monitor", "Embedding, $\\lambda = 0$"), ("noemb_monitor", "No embedding, $\\lambda = 0$")]


def conv_value(root: Path, sub: str, arm: str, split: str, step: int) -> float:
    vals = []
    for f in sorted((root / sub / arm).glob("seed_*/eval_loss.csv")):
        d = pd.read_csv(f)
        r = d[(d.split == split) & (d.step == step)]
        if len(r):
            vals.append(float(r.grouped_loss_corrected.iloc[0]))
    return float(np.mean(vals)) if vals else np.nan


def convergence(root: Path, out: Path) -> None:
    cols = [("converge", "train", 5000), ("converge", "train", 30000), ("converge", "ood", 5000), ("converge", "ood", 30000),
            ("converge_panel", "train", 5000), ("converge_panel", "train", 30000),
            ("converge_panel", "test", 5000), ("converge_panel", "test", 30000)]
    lines = ["\\begin{tabular}{lcccccccc}", "\\toprule",
             " & \\multicolumn{4}{c}{sci-Plex~3 standard} & \\multicolumn{4}{c}{HDAC panel} \\\\",
             "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
             " & \\multicolumn{2}{c}{Training conditions} & \\multicolumn{2}{c}{Unseen drugs} & \\multicolumn{2}{c}{Training doses} & \\multicolumn{2}{c}{Held-out test doses} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
             "Step & 5k & 30k & 5k & 30k & 5k & 30k & 5k & 30k \\\\", "\\midrule"]
    for arm, label in ARMS:
        cells = [num(conv_value(root, sub, arm, split, step)) for sub, split, step in cols]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out, "abl_convergence", lines)


# ---- case study ------------------------------------------------------------------------------------------------
def case(T: Path, out: Path) -> None:
    pd_, pu = T / "case_dose.json", T / "case_unseen.json"
    if not (pd_.exists() and pu.exists()):
        print("  (missing case_dose.json / case_unseen.json)", flush=True)
        return
    d, u = json.loads(pd_.read_text()), json.loads(pu.read_text())
    lines = ["\\begin{tabular}{llcccc}", "\\toprule",
             "Setting & Estimate of the mean shift & RMSE all & Lower RMSE & Median $r$ & Median size ratio \\\\", "\\midrule"]
    nd, nu = d["n_conditions"], u["n_conditions"]
    lines += [f"Held-out doses ({nd}) & Embedding, $V^\\top z_c$ & {num(d['rmse_mean']['embedding'])} & "
              f"{d['embedding_lower_rmse_than_reference']}/{nd} & {d['r_median']['embedding']:.2f} & {d['size_median']['embedding']:.2f} \\\\",
              f" & Log-dose interpolation of neighbouring doses & {num(d['rmse_mean']['interpolation'])} & {DASH} & "
              f"{d['r_median']['interpolation']:.2f} & {d['size_median']['interpolation']:.2f} \\\\",
              f" & No shift & {num(d['rmse_mean']['no_shift'])} & {DASH} & {DASH} & 0 \\\\", "\\midrule",
              f"Unseen drugs ({nu}) & Embedding, $V^\\top z_c$ & {num(u['rmse_mean']['embedding'])} & "
              f"{u['embedding_lower_rmse_than_seen_mean']}/{nu} & {u['r_median']['embedding']:.2f} & {u['size_median']['embedding']:.2f} \\\\",
              f" & Average of seen drugs, same cell line and dose & {num(u['rmse_mean']['seen_mean'])} & {DASH} & "
              f"{u['r_median']['seen_mean']:.2f} & {u['size_median']['seen_mean']:.2f} \\\\",
              f" & No shift & {num(u['rmse_mean']['no_shift'])} & {DASH} & {DASH} & 0 \\\\",
              "\\bottomrule", "\\end{tabular}"]
    write(out, "abl_case", lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.environ.get("ABL_ROOT", str(REPO / "results" / "report" / "ablation")))
    p.add_argument("--out", default=str(REPO / "vc_11781" / "tab"))
    a = p.parse_args(argv)
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T = root / "tables"
    components(T, out)
    hparams(T, out)
    embedding(T, out)
    similarity(T, out)
    checks(T, out)
    convergence(root, out)
    case(T, out)


if __name__ == "__main__":
    main()
