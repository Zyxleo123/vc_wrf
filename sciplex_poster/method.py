"""Method figures from real data (held-out-dose panel, A549 HDAC inhibitors): the two additions drawn as
the matrices they operate on.

  m0_flow_matching         control and treated cells on PC1/PC2, paired by optimal transport; flow matching
                           learns the velocity along these straight paths
  m1_embedding_matrices    condition response embedding: training mean shifts (conditions x genes) =
                           coordinates (conditions x 20) x response directions (20 x genes); the network
                           predicts a condition's row of coordinates from its drug code and log dose
  m2_grouped_velocity      grouped velocity matching: per-cell target velocities u = x1 - x0 of one condition
                           (cells x genes) are mostly noise; their average is the condition's mean shift

collect (reads the panel, ~1 min) writes results/poster/data/method.npz; draw reads only that file.

usage: python -m sciplex_poster.method collect | draw [--out results/poster/fig]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .style import DOSE_RAMP, MEASURED, REPO, setup_mpl

DATA = REPO / "results" / "poster" / "data" / "method.npz"
N_GENES = 60     # genes shown in m1 (largest variance of training mean shifts)
N_CELLS = 40     # cells shown in m2
N_DEG = 50       # genes shown in m2 (largest |mean shift| of the condition)
N_SCATTER = 400  # cells per population in m0
N_PATHS = 40


def collect(out: Path) -> None:
    from scipy.optimize import linear_sum_assignment
    from sciplex_interp.core import Data
    data = Data()
    rng = np.random.default_rng(0)
    train = data.cond[data.cond.split == "train"]
    keys = list(train.index)
    delta = np.stack([data.mean(k) - data.ctrl_mean for k in keys])            # (C, G)
    basis = np.load(REPO / "results" / "interp" / "figures" / "teacher" / "loadings.npz")["basis"].astype(np.float64)
    gram = basis @ basis.T
    print(f"basis gram: max |V V^T - I| = {np.abs(gram - np.eye(len(gram))).max():.3g}", flush=True)
    coef = np.linalg.lstsq(basis.T, delta.T, rcond=None)[0].T                  # (C, K): delta ~ coef @ basis
    fit = 1 - ((delta - coef @ basis) ** 2).sum() / (delta ** 2).sum()
    print(f"20 directions hold {fit:.1%} of the training mean shifts", flush=True)
    genes = np.argsort(delta.var(0))[::-1][:N_GENES]
    genes = genes[np.argsort(basis[0, genes])]
    order = np.argsort(coef[:, 0])
    if np.corrcoef(coef[:, 0], np.linalg.norm(delta, axis=1))[0, 1] < 0:
        order = order[::-1]
    # one strong training condition for m0/m2
    strong = keys[int(np.argmax(np.linalg.norm(delta, axis=1)))]
    xi = data.idx(strong)
    ci = data.ctrl
    pick_t = rng.choice(xi, min(N_SCATTER, len(xi)), replace=False)
    pick_c = rng.choice(ci, N_SCATTER, replace=False)
    Zc, Zt = data.Z[pick_c, :2], data.Z[pick_t, :2]
    # OT pairing in the full spec PCA space, as minibatch OT in training
    a, b = pick_c[:N_CELLS], pick_t[:N_CELLS]
    cost = ((data.Z[a][:, None, :] - data.Z[b][None, :, :]) ** 2).sum(-1)
    r, c = linear_sum_assignment(cost)
    x0, x1 = data.X[a[r]].astype(np.float64), data.X[b[c]].astype(np.float64)
    u = x1 - x0
    d_c = data.mean(strong) - data.ctrl_mean
    deg = np.argsort(np.abs(d_c))[::-1][:N_DEG]
    deg = deg[np.argsort(d_c[deg])]
    r_cell = np.array([np.corrcoef(u[i, deg], d_c[deg])[0, 1] for i in range(len(u))])
    r_mean = float(np.corrcoef(u[:, deg].mean(0), d_c[deg])[0, 1])
    print(f"m2 condition {strong}: median single-cell r {np.median(r_cell):.2f}, average r {r_mean:.2f}", flush=True)
    paths = np.arange(min(N_PATHS, len(r)))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, delta=delta[order][:, genes], coef=coef[order], basis=basis[:, genes],
             dose=train.dose_nM.to_numpy()[order].astype(float), fit=fit,
             Zc=Zc, Zt=Zt, p0=data.Z[a[r]][paths, :2], p1=data.Z[b[c]][paths, :2],
             u=u[:, deg], u_mean=u[:, deg].mean(0), d_c=d_c[deg], r_cell=r_cell, r_mean=r_mean,
             strong=np.array(strong))
    print(f"wrote {out}", flush=True)


def _save(plt, fig, out: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print(f"wrote {out / name}.{{pdf,png}}", flush=True)


def draw(out: Path, data_path: Path = DATA) -> None:
    plt = setup_mpl()
    from matplotlib.colors import ListedColormap, TwoSlopeNorm
    z = np.load(data_path)
    cmap = "RdBu_r"

    # m0: flow matching on real cells ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    ax.scatter(z["Zc"][:, 0], z["Zc"][:, 1], s=14, color="#B8B8B8", lw=0, label="Control cells  $x_0$", zorder=1)
    ax.scatter(z["Zt"][:, 0], z["Zt"][:, 1], s=14, color=MEASURED, lw=0, label="Treated cells  $x_1$", zorder=2)
    for p0, p1 in list(zip(z["p0"], z["p1"]))[:18]:
        ax.annotate("", xy=p1, xytext=p0, zorder=3,
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.45", lw=1.4, color="#2B6CB0",
                                    alpha=0.85, shrinkA=0, shrinkB=2))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    from matplotlib.lines import Line2D
    handles = ax.get_legend_handles_labels()[0] + [Line2D([], [], color="#2B6CB0", lw=2.5, label="Learned velocity $v_\\theta$")]
    for h in handles[:2]:
        h.set_sizes([80])
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=18,
              columnspacing=1.0, handletextpad=0.3)
    _save(plt, fig, out, "m0_flow_matching")

    # m1: delta = coef x basis ----------------------------------------------------------------------
    delta, coef, basis, dose = z["delta"], z["coef"], z["basis"], z["dose"]
    C, G = delta.shape
    K = coef.shape[1]
    lim_d = np.percentile(np.abs(delta), 98)
    lim_a = np.percentile(np.abs(coef), 98)
    lim_v = np.percentile(np.abs(basis), 98)
    fig = plt.figure(figsize=(8.6, 5.6))
    # columns: dose strip | delta | "=" | coef | "x" | basis
    widths = [1.3, G, 7, K * 1.6, 7, G]
    gs = fig.add_gridspec(3, 6, width_ratios=widths, height_ratios=[(C - K) / 2, K, (C - K) / 2], wspace=0.05,
                          hspace=0.0, left=0.05, right=0.99, top=0.88, bottom=0.08)
    levels = sorted(set(dose))
    dcmap = ListedColormap(DOSE_RAMP[-len(levels):])
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(np.searchsorted(levels, dose)[:, None], aspect="auto", cmap=dcmap, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_ylabel(f"{C} training conditions")
    ax.set_title("dose", fontsize=20, pad=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax = fig.add_subplot(gs[:, 1])
    im = ax.imshow(delta, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0, -lim_d, lim_d), interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Mean shifts  $\\Delta$", fontsize=24, pad=10)
    ax.set_xlabel("genes")
    ax = fig.add_subplot(gs[:, 2]); ax.axis("off")
    ax.text(0.5, 0.5, "≈", ha="center", va="center", fontsize=54, transform=ax.transAxes)
    ax = fig.add_subplot(gs[:, 3])
    ax.imshow(coef, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0, -lim_a, lim_a), interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Coords  $a_c$", fontsize=24, pad=10)
    ax.set_xlabel(f"{K} coords")
    ax = fig.add_subplot(gs[:, 4]); ax.axis("off")
    ax.text(0.5, 0.5, "×", ha="center", va="center", fontsize=46, transform=ax.transAxes)
    ax = fig.add_subplot(gs[1, 5])
    ax.imshow(basis, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0, -lim_v, lim_v), interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Directions  $V$", fontsize=24, pad=10)
    ax.set_xlabel("genes")
    for s in fig.axes[1:]:
        for sp in s.spines.values():
            sp.set_linewidth(1.2)
    _save(plt, fig, out, "m1_embedding_matrices")

    # m2: per-cell targets vs their average ---------------------------------------------------------
    u, um, dc = z["u"], z["u_mean"], z["d_c"]
    lim = np.percentile(np.abs(u), 97)
    lim_m = np.abs(np.concatenate([um, dc])).max()
    fig = plt.figure(figsize=(8.0, 5.4))
    gs = fig.add_gridspec(4, 1, height_ratios=[u.shape[0], 3.0, 4.2, 4.2], hspace=0.22, left=0.2, right=0.98,
                          top=0.9, bottom=0.05)
    ax = fig.add_subplot(gs[0])
    ax.imshow(u, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_ylabel(f"{u.shape[0]} cells", labelpad=6)
    ax.set_title("Per-cell targets  $u_i$", fontsize=26, pad=12, loc="left")
    ax.text(1.0, 1.01, f"r = {np.median(z['r_cell']):.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=24)
    for i, (vals, lab, r) in enumerate([(um, "Average", z["r_mean"]), (dc, "Measured", None)]):
        ax = fig.add_subplot(gs[2 + i])
        ax.imshow(vals[None, :], aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0, -lim_m, lim_m), interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=24, labelpad=10)
        if r is not None:
            ax.text(1.0, 1.08, f"r = {float(r):.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=24)
    fig.axes[-1].set_xlabel(f"top {u.shape[1]} genes of the condition", fontsize=24)
    _save(plt, fig, out, "m2_grouped_velocity")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["collect", "draw", "all"])
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--out", default=str(REPO / "results" / "poster" / "fig"))
    a = p.parse_args(argv)
    if a.stage in ("collect", "all"):
        collect(Path(a.data))
    if a.stage in ("draw", "all"):
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        draw(out, Path(a.data))


if __name__ == "__main__":
    main()
