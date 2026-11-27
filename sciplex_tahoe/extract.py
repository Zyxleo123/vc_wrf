"""Extract a cell-line subset of Tahoe-100M into one h5ad, without storing the 338 GB expression table.

Every expression shard holds one plate and all 50 cell lines, so any cell-line subset needs one pass
over all 3,388 shards. Cells are chosen up front from obs_metadata (a seeded, per-condition cap), so
the shard pass is a pure filter and each shard can be processed, verified and deleted independently.

  keep      keep-list from obs_metadata: pass_filter == "full", cell lines in --lines, at most --cap
            cells per (cell line, sample) for drug wells and --cap-dmso for DMSO wells; also saves the
            shard listing (sizes, sha256) so extract tasks need not query the API.
  extract   array task: for shards i, i+N, ...: download to node-local tmp, verify sha256, keep listed
            cells, drop the CLS token, write <out>/cells/<shard>.parquet, delete the download. Resumable.
  genes     per-line, per-gene mean / variance of log1p(CP10K) (size factor = all genes) over kept cells
            (cached in gene_sums.npz) and Seurat-style highly variable genes (dispersion z-scored within
            20 mean bins), chosen within each cell line (default) or pooled; see genes().
  build     h5ad: X = log1p(CP10K) on the HVGs (size factor from all genes), layers["counts"] = raw counts,
            obs = cell line, plate, sample, drug, dose, control flag, SMILES, MOA, total counts.

usage: python -m sciplex_tahoe.extract keep --root DATA --out OUT --lines A549 SW480 ... [--cap 500]
       python -m sciplex_tahoe.extract extract --root DATA --out OUT --task I --n-tasks N
       python -m sciplex_tahoe.extract genes --root DATA --out OUT [--n-hvg 2000]
       python -m sciplex_tahoe.extract build --root DATA --out OUT
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .meta import N_SHARDS, RESOLVE, UA, _listing, _parse_conc, _sha256

N_TOKENS = 62713  # gene_metadata token_id runs 3..62712
SHARD = "data/train-{:05d}-of-{:05d}.parquet"


def keep(root: Path, out: Path, lines: list[str], cap: int, cap_dmso: int, seed: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    meta = root / "metadata"
    samples = pd.read_parquet(meta / "sample_metadata.parquet")[["sample", "drug"]]
    cols = ["BARCODE_SUB_LIB_ID", "sample", "cell_name", "plate", "pass_filter"]
    t = pq.read_table(meta / "obs_metadata.parquet", columns=cols,
                      filters=[("pass_filter", "=", "full"), ("cell_name", "in", lines)])
    obs = t.to_pandas()
    obs["cell_name"] = obs.cell_name.astype(str)  # categorical would make groupbys span all 50 lines
    missing = sorted(set(lines) - set(obs.cell_name))
    if missing:
        raise SystemExit(f"cell lines not in obs_metadata: {missing}")
    obs = obs.merge(samples, on="sample", how="left")
    rng = np.random.default_rng(seed)
    obs["_r"] = rng.random(len(obs))
    obs["_rank"] = obs.groupby(["cell_name", "sample"], observed=True)._r.rank(method="first")
    limit = np.where(obs.drug == "DMSO_TF", cap_dmso, cap)
    kept = obs[obs._rank <= limit].drop(columns=["_r", "_rank", "pass_filter"])
    kept.to_parquet(out / "keep.parquet", index=False)
    per = kept[kept.drug != "DMSO_TF"].groupby(["cell_name", "sample"], observed=True).size()
    summary = {"lines": lines, "cap": cap, "cap_dmso": cap_dmso, "seed": seed,
               "cells_available": int(len(obs)), "cells_kept": int(len(kept)),
               "kept_per_line": kept.cell_name.value_counts().to_dict(),
               "drug_wells": int(len(per)), "drug_wells_below_cap": int((per < cap).sum()),
               "drug_wells_below_100": int((per < 100).sum())}
    listing = {k: v for k, v in _listing("data").items() if k.startswith("data/train-")}
    if len(listing) != N_SHARDS:
        raise SystemExit(f"expected {N_SHARDS} shards in the listing, got {len(listing)}")
    (out / "shards.json").write_text(json.dumps(listing, indent=0, sort_keys=True))
    (out / "keep_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def _filter_shard(src: Path, barcodes: pa.Array) -> pa.Table:
    t = pq.read_table(src, columns=["genes", "expressions", "BARCODE_SUB_LIB_ID", "sample", "plate"])
    t = t.filter(pc.is_in(t["BARCODE_SUB_LIB_ID"], value_set=barcodes))
    genes, expr = [], []
    for g, e in zip(t["genes"].to_pylist(), t["expressions"].to_pylist()):
        if e and e[0] < 0:  # CLS / marker token
            g, e = g[1:], e[1:]
        genes.append(np.asarray(g, np.int32))
        expr.append(np.asarray(e, np.float32))
    return pa.table({"barcode": t["BARCODE_SUB_LIB_ID"], "sample": t["sample"], "plate": t["plate"],
                     "genes": pa.array(genes, type=pa.list_(pa.int32())),
                     "counts": pa.array(expr, type=pa.list_(pa.float32()))})


def extract(root: Path, out: Path, task: int, n_tasks: int) -> None:
    listing = json.loads((out / "shards.json").read_text())
    barcodes = pa.array(pd.read_parquet(out / "keep.parquet", columns=["BARCODE_SUB_LIB_ID"])
                        .BARCODE_SUB_LIB_ID.to_numpy())
    cells = out / "cells"
    cells.mkdir(parents=True, exist_ok=True)
    tmp_root = os.environ.get("TMPDIR") or "/tmp"
    for i in range(task, N_SHARDS, n_tasks):
        rel = SHARD.format(i, N_SHARDS)
        dst = cells / f"{i:05d}.parquet"
        if dst.exists():
            continue
        rec = listing[rel]
        with tempfile.TemporaryDirectory(dir=tmp_root) as td:
            src = Path(td) / "shard.parquet"
            for attempt in range(3):
                subprocess.run(["curl", "-sS", "-L", "--fail", "--retry", "5", "-A", UA["User-Agent"],
                                "-o", str(src), f"{RESOLVE}/{rel}"], check=True)
                if _sha256(src) == rec["sha256"]:
                    break
                print(f"{rel}: sha256 mismatch (attempt {attempt + 1})", flush=True)
            else:
                raise SystemExit(f"{rel}: sha256 mismatch after 3 attempts")
            t = _filter_shard(src, barcodes)
        part = dst.with_suffix(".part")
        pq.write_table(t, part)
        part.rename(dst)  # only complete files count as done
        print(f"{rel}: kept {t.num_rows}", flush=True)


def _iter_cells(out: Path, columns=None):
    files = sorted((out / "cells").glob("*.parquet"))
    if len(files) != N_SHARDS:
        raise SystemExit(f"{len(files)} of {N_SHARDS} shards extracted; rerun extract first")
    for f in files:
        yield f, pq.read_table(f, columns=columns)


def _gene_stats(out: Path) -> dict:
    """Per-cell-line sums of log1p(CP10K) and its square, and detection counts; cached in gene_sums.npz."""
    cache = out / "gene_sums.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        return {k: z[k] for k in z.files}
    keep_df = pd.read_parquet(out / "keep.parquet", columns=["BARCODE_SUB_LIB_ID", "cell_name"])
    lines = np.array(sorted(keep_df.cell_name.astype(str).unique()))
    code_of = pd.Series(pd.Categorical(keep_df.cell_name.astype(str), categories=lines).codes,
                        index=keep_df.BARCODE_SUB_LIB_ID.to_numpy())
    k = len(lines)
    s1, s2 = np.zeros((k, N_TOKENS)), np.zeros((k, N_TOKENS))
    nz, n = np.zeros((k, N_TOKENS), np.int64), np.zeros(k, np.int64)
    for _, t in _iter_cells(out, ["barcode", "genes", "counts"]):
        codes = code_of.loc[t["barcode"].to_numpy(zero_copy_only=False)].to_numpy()
        for li, g, c in zip(codes, t["genes"].to_numpy(zero_copy_only=False), t["counts"].to_numpy(zero_copy_only=False)):
            x = np.log1p(c * (1e4 / c.sum()))
            np.add.at(s1[li], g, x)
            np.add.at(s2[li], g, x * x)
            nz[li, g] += 1
            n[li] += 1
    stats = {"lines": lines, "s1": s1, "s2": s2, "nz": nz, "n": n}
    np.savez(cache, **stats)
    return stats


def _dispersion_z(s1, s2, nz, n) -> pd.DataFrame:
    """Seurat-style: log dispersion of log1p(CP10K), z-scored within 20 mean bins; NaN for filtered genes."""
    mean = s1 / n
    var = s2 / n - mean ** 2
    df = pd.DataFrame({"mean": mean, "var": var, "frac_expressed": nz / n}).iloc[3:]
    ok = (df["mean"] > 0.0125) & (df.frac_expressed >= 1e-3)
    disp = np.log(np.maximum(df["var"], 1e-12) / np.maximum(df["mean"], 1e-12))
    bins = pd.cut(df["mean"], 20)
    z = (disp - disp.groupby(bins, observed=False).transform("mean")) / disp.groupby(bins, observed=False).transform("std")
    df["dispersion_z"] = z.where(ok)
    return df


def genes(root: Path, out: Path, n_hvg: int, mode: str) -> None:
    """mode "pooled": top n_hvg by dispersion z over all cells (dominated by genes separating cell lines).
    mode "per_line": z within each line, then genes ranked by the number of lines where they are in the
    line's top n_hvg, ties broken by mean z across lines (scanpy's batch_key rule)."""
    st = _gene_stats(out)
    gm = pd.read_parquet(root / "metadata" / "gene_metadata.parquet").set_index("token_id")
    named = gm.reindex(np.arange(3, N_TOKENS)).gene_symbol.notna().to_numpy()
    pooled = _dispersion_z(st["s1"].sum(0), st["s2"].sum(0), st["nz"].sum(0), st["n"].sum())
    pooled["dispersion_z"] = pooled["dispersion_z"].where(named)
    df = pooled.rename(columns=lambda c: f"pooled_{c}")
    df.index.name = "token_id"
    zs = []
    for i, line in enumerate(st["lines"]):
        d = _dispersion_z(st["s1"][i], st["s2"][i], st["nz"][i], st["n"][i])
        z = d["dispersion_z"].where(named)
        df[f"z_{line}"] = z
        df[f"top_{line}"] = z.rank(ascending=False, method="first") <= n_hvg
        zs.append(z)
    if mode == "pooled":
        hvg = df["pooled_dispersion_z"].nlargest(n_hvg).index
    else:
        df["n_lines_top"] = df[[f"top_{l}" for l in st["lines"]]].sum(1)
        df["mean_z"] = pd.concat(zs, axis=1).mean(1, skipna=True)
        hvg = df[df["mean_z"].notna()].sort_values(["n_lines_top", "mean_z"], ascending=False).index[:n_hvg]
    df["highly_variable"] = df.index.isin(hvg)
    df = df.join(gm, how="left")
    df.to_csv(out / "gene_stats.csv")
    (out / "hvg.json").write_text(json.dumps({"mode": mode, "n_cells": int(st["n"].sum()), "n_hvg": len(hvg),
                                              "lines": st["lines"].tolist(), "token_ids": sorted(int(i) for i in hvg)}))
    pooled_top = set(df["pooled_dispersion_z"].nlargest(n_hvg).index)
    print(f"{int(st['n'].sum())} cells; mode={mode}; {len(hvg)} HVGs; overlap with pooled HVGs: {len(pooled_top & set(hvg))}")
    if mode == "per_line":
        print("lines-in-top distribution of chosen genes:", df.loc[hvg, "n_lines_top"].value_counts().sort_index().to_dict())
    print("top chosen:", df.loc[hvg, "gene_symbol"].head(30).tolist())


def build(root: Path, out: Path, split_file: Path | None = None) -> None:
    import anndata as ad
    import scipy.sparse as sp

    hvg = np.array(json.loads((out / "hvg.json").read_text())["token_ids"])
    col = np.full(N_TOKENS, -1, np.int64)
    col[hvg] = np.arange(len(hvg))
    keep_df = pd.read_parquet(out / "keep.parquet").set_index("BARCODE_SUB_LIB_ID")
    rows, idx, val, indptr, total = [], [], [], [0], []
    for _, t in _iter_cells(out, ["barcode", "genes", "counts"]):
        for b, g, c in zip(t["barcode"].to_pylist(), t["genes"].to_numpy(zero_copy_only=False),
                           t["counts"].to_numpy(zero_copy_only=False)):
            m = col[g] >= 0
            idx.append(col[g][m].astype(np.int32))
            val.append(c[m])
            indptr.append(indptr[-1] + int(m.sum()))
            total.append(float(c.sum()))
            rows.append(b)
    counts = sp.csr_matrix((np.concatenate(val), np.concatenate(idx), np.asarray(indptr, np.int64)),
                           shape=(len(rows), len(hvg)))
    counts.sort_indices()
    total = np.asarray(total)
    x = counts.multiply(1e4 / total[:, None]).tocsr()
    x.data = np.log1p(x.data).astype(np.float32)

    samples = pd.read_parquet(root / "metadata" / "sample_metadata.parquet")
    parsed = samples.drugname_drugconc.map(_parse_conc)
    samples["dose_uM"] = [p[1] for p in parsed]
    drugs = pd.read_parquet(root / "metadata" / "drug_metadata.parquet")
    lines = pd.read_parquet(root / "metadata" / "cell_line_metadata.parquet")
    lines = lines.drop_duplicates("cell_name").set_index("cell_name")[["Cell_ID_Cellosaur", "Organ"]]
    obs = keep_df.loc[rows, ["cell_name", "sample", "plate"]].reset_index(names="barcode")
    obs = obs.merge(samples[["sample", "drug", "dose_uM"]], on="sample", how="left")
    obs = obs.merge(drugs[["drug", "canonical_smiles", "moa-broad", "moa-fine", "targets"]], on="drug", how="left")
    obs = obs.join(lines, on="cell_name")
    obs["control"] = obs.drug == "DMSO_TF"
    obs["total_counts"] = total
    obs["condition"] = np.where(obs.control, obs.cell_name + "_DMSO_" + obs.plate,
                                obs.cell_name + "_" + obs.drug + "_" + obs.dose_uM.astype(str))
    if split_file is not None:
        from .split import condition_key
        conds = json.loads(split_file.read_text())["conditions"]
        keys = [condition_key(l, d, float(x)) for l, d, x in zip(obs.cell_name, obs.drug, obs.dose_uM)]
        obs["split"] = ["control" if ctl else conds[k]["split"] for k, ctl in zip(keys, obs.control)]
    for c in obs.columns:
        if obs[c].dtype == object:
            obs[c] = obs[c].astype(str).astype("category")
    obs.index = pd.Index(obs.barcode.astype(str).to_numpy())
    gm = pd.read_parquet(root / "metadata" / "gene_metadata.parquet").set_index("token_id").loc[hvg]
    var = pd.DataFrame({"gene_symbol": gm.gene_symbol.values, "token_id": hvg}, index=gm.ensembl_id.values)
    adata = ad.AnnData(X=x.astype(np.float32), obs=obs, var=var, layers={"counts": counts.astype(np.float32)})
    adata.uns["source"] = {"dataset": "tahoebio/Tahoe-100M (CC0)", "keep": json.loads((out / "keep_summary.json").read_text()),
                           "X": "log1p(counts * 1e4 / total_counts), total over all genes",
                           "hvg": {k: v for k, v in json.loads((out / "hvg.json").read_text()).items() if k != "token_ids"},
                           "split_file": str(split_file) if split_file else None}
    path = out / "tahoe_subset.h5ad"
    adata.write_h5ad(path.with_suffix(".part.h5ad"), compression="gzip")
    path.with_suffix(".part.h5ad").rename(path)
    print(adata)
    print(obs.groupby(["cell_name", "control"], observed=True).size())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["keep", "extract", "genes", "build"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lines", nargs="*", default=[])
    p.add_argument("--cap", type=int, default=500)
    p.add_argument("--cap-dmso", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    p.add_argument("--n-tasks", type=int, default=1)
    p.add_argument("--n-hvg", type=int, default=2000)
    p.add_argument("--split-file", type=Path)
    p.add_argument("--hvg-mode", choices=["pooled", "per_line"], default="per_line")
    a = p.parse_args()
    if a.stage == "keep":
        keep(a.root, a.out, a.lines, a.cap, a.cap_dmso, a.seed)
    elif a.stage == "extract":
        extract(a.root, a.out, a.task, a.n_tasks)
    elif a.stage == "genes":
        genes(a.root, a.out, a.n_hvg, a.hvg_mode)
    else:
        build(a.root, a.out, a.split_file)


if __name__ == "__main__":
    main()
