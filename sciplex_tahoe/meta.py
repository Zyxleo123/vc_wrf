"""Download Tahoe-100M's metadata (and a few expression shards) and profile the design.

Nothing here needs the 338 GB expression table: the point is to choose a subset before downloading it.

  download   metadata/*.parquet (+ shards named in --shards) from Hugging Face, sha256-verified against
             the repository's LFS records; resumable, skips files already verified.
  profile    doses per drug, cells per (cell line, drug, dose), plate-matched DMSO, drug overlap with
             sci-Plex3, and how plates/cell lines are laid out across the expression shards.

usage: python -m sciplex_tahoe.meta download --root DIR [--shards 0 1694 3387]
       python -m sciplex_tahoe.meta profile --root DIR --out DIR [--sciplex-smiles results/standard/smiles.csv]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO_ID = "tahoebio/Tahoe-100M"
API = f"https://huggingface.co/api/datasets/{REPO_ID}/tree/main"
RESOLVE = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main"
META_FILES = ["sample_metadata.parquet", "drug_metadata.parquet", "cell_line_metadata.parquet",
              "gene_metadata.parquet", "obs_metadata.parquet"]
N_SHARDS = 3388
UA = {"User-Agent": "python-urllib (research download)"}


def _listing(sub: str) -> dict[str, dict]:
    """path -> {size, sha256} for one repository folder (paginated API)."""
    out, url = {}, f"{API}/{sub}"
    while url:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            items = json.load(r)
            link = r.headers.get("Link", "")
        for it in items:
            if it.get("type") == "file":
                out[it["path"]] = {"size": it.get("size"), "sha256": (it.get("lfs") or {}).get("oid")}
        url = None
        for part in link.split(","):
            if 'rel="next"' in part:
                url = part.split(";")[0].strip().strip("<>")
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def download(root: Path, shards: list[int]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    want = {f"metadata/{n}": None for n in META_FILES}
    want |= {f"data/train-{i:05d}-of-{N_SHARDS:05d}.parquet": None for i in shards}
    records = _listing("metadata")
    if shards:
        records |= _listing("data")
    ledger_path = root / "verified.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    for rel in want:
        rec = records.get(rel)
        if rec is None:
            raise SystemExit(f"{rel} is not in {REPO_ID}")
        dst = root / rel
        if ledger.get(rel) == rec["sha256"] and dst.exists() and dst.stat().st_size == rec["size"]:
            print(f"ok (verified before) {rel}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {rel} ({rec['size'] / 1e9:.2f} GB)", flush=True)
        subprocess.run(["curl", "-sS", "-L", "--fail", "--retry", "5", "-C", "-", "-A", UA["User-Agent"],
                        "-o", str(dst), f"{RESOLVE}/{rel}"], check=True)
        got = _sha256(dst)
        if rec["sha256"] and got != rec["sha256"]:
            dst.unlink()
            raise SystemExit(f"{rel}: sha256 {got} != {rec['sha256']} (deleted, rerun to retry)")
        ledger[rel] = rec["sha256"]
        ledger_path.write_text(json.dumps(ledger, indent=1, sort_keys=True))
        print(f"verified {rel}", flush=True)


def _parse_conc(s: str) -> tuple[str, float, str, int]:
    """'[('Drug', 0.05, 'uM')]' -> (drug, conc, unit, n_agents)."""
    items = ast.literal_eval(s)
    drug, conc, unit = items[0]
    return str(drug), float(conc), str(unit), len(items)


def _quantiles(x) -> dict:
    x = np.asarray(x, float)
    if not len(x):
        return {}
    q = np.quantile(x, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])
    return dict(zip(["min", "p10", "p25", "median", "p75", "p90", "max"], np.round(q, 1).tolist()))


def profile(root: Path, out: Path, sciplex_smiles: Path | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    meta = root / "metadata"
    samples = pd.read_parquet(meta / "sample_metadata.parquet")
    drugs = pd.read_parquet(meta / "drug_metadata.parquet")
    lines = pd.read_parquet(meta / "cell_line_metadata.parquet")
    parsed = samples.drugname_drugconc.map(_parse_conc)
    samples["agent"] = [p[0] for p in parsed]
    samples["conc"] = [p[1] for p in parsed]
    samples["unit"] = [p[2] for p in parsed]
    samples["n_agents"] = [p[3] for p in parsed]
    samples.to_csv(out / "samples.csv", index=False)
    report: dict = {"n_samples": len(samples), "n_drug_rows": len(drugs),
                    "sample_columns": list(samples.columns), "drug_columns": list(drugs.columns),
                    "cell_line_columns": list(lines.columns),
                    "units": Counter(samples.unit).most_common(), "n_agents": Counter(samples.n_agents).most_common(),
                    "plates": sorted(samples.plate.unique().tolist())}
    treated = samples[samples.drug != "DMSO_TF"]
    report["concentrations"] = Counter(treated.conc).most_common()
    report["doses_per_drug"] = Counter(treated.groupby("drug").conc.nunique()).most_common()
    report["wells_per_drug_dose"] = Counter(treated.groupby(["drug", "conc"]).size()).most_common()
    report["plates_per_conc"] = {str(c): sorted(g.plate.unique().tolist()) for c, g in treated.groupby("conc")}
    report["dmso_wells_per_plate"] = samples[samples.drug == "DMSO_TF"].groupby("plate").size().to_dict()
    report["moa_broad"] = Counter(drugs["moa-broad"].fillna("NA")).most_common()
    report["moa_fine_top"] = Counter(drugs["moa-fine"].fillna("NA")).most_common(40)

    # Cells: only the columns needed, dictionary-encoded so 100M rows fit comfortably.
    cols = ["plate", "sample", "cell_name", "pass_filter"]
    # Each row group carries its own dictionary; unify them, or group_by and indices disagree across chunks.
    t = pq.read_table(meta / "obs_metadata.parquet", columns=cols, read_dictionary=cols)
    t = t.unify_dictionaries().combine_chunks()
    report["n_cells_obs"] = t.num_rows
    report["pass_filter"] = {str(k): int(v) for k, v in zip(*[a.to_pylist() for a in
                             pc.value_counts(t["pass_filter"]).flatten()])}
    # Row-order layout: how many contiguous runs of plate along obs rows (14 = sorted by plate).
    pidx = t["plate"].combine_chunks().indices.to_numpy(zero_copy_only=False)
    report["obs_plate_runs"] = int(1 + np.count_nonzero(np.diff(pidx)))
    full = t.filter(pc.equal(t["pass_filter"], "full"))
    counts = full.group_by(["sample", "cell_name"]).aggregate([("plate", "count")]).to_pandas()
    counts.columns = ["sample", "cell_name", "n_cells"]
    counts["sample"] = counts["sample"].astype(str)
    counts["cell_name"] = counts["cell_name"].astype(str)
    cells = counts.merge(samples[["sample", "plate", "drug", "conc"]], on="sample", how="left")
    cells.to_csv(out / "cells_per_sample_line.csv", index=False)
    cond = cells[cells.drug != "DMSO_TF"].groupby(["cell_name", "drug", "conc"]).n_cells.sum()
    report["n_cell_lines"] = int(cells.cell_name.nunique())
    report["cells_per_condition"] = _quantiles(cond.values)
    report["conditions"] = int(len(cond))
    report["conditions_ge"] = {n: int((cond >= n).sum()) for n in (50, 100, 200, 500)}
    report["cells_per_line_total"] = _quantiles(cells.groupby("cell_name").n_cells.sum().values)
    dmso = cells[cells.drug == "DMSO_TF"].groupby(["plate", "cell_name"]).n_cells.sum()
    report["dmso_cells_per_plate_line"] = _quantiles(dmso.values)
    by_line = cells.groupby("cell_name").n_cells.sum().sort_values(ascending=False)
    by_line.to_csv(out / "cells_per_line.csv")

    if sciplex_smiles and sciplex_smiles.exists():
        sp = pd.read_csv(sciplex_smiles)
        name_col = next(c for c in sp.columns if "drug" in c.lower() or "name" in c.lower())
        a = {str(n).lower() for n in sp[name_col]}
        b = {str(n).lower() for n in drugs.drug}
        report["sciplex3_name_overlap"] = sorted(a & b)
        report["sciplex3_name_overlap_n"] = len(a & b)

    # Shard layout: which plates / cell lines each downloaded shard holds.
    shard_info = {}
    for f in sorted((root / "data").glob("train-*.parquet")):
        st = pq.read_table(f, columns=["plate", "cell_line_id", "drug"])
        shard_info[f.name] = {"rows": st.num_rows,
                              "plates": Counter(st["plate"].to_pylist()).most_common(),
                              "n_cell_lines": len(set(st["cell_line_id"].to_pylist())),
                              "n_drugs": len(set(st["drug"].to_pylist()))}
    report["shards"] = shard_info
    (out / "profile.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["download", "profile"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--shards", type=int, nargs="*", default=[])
    p.add_argument("--sciplex-smiles", type=Path)
    a = p.parse_args()
    if a.stage == "download":
        download(a.root, a.shards)
    else:
        profile(a.root, a.out, a.sciplex_smiles)


if __name__ == "__main__":
    main()
