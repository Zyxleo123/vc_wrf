# Tahoe-100M subset (second dataset)

Tahoe-100M (Zhang et al. 2025, bioRxiv 10.1101/2025.02.20.639398; CC0, `tahoebio/Tahoe-100M` on Hugging Face):
50 cancer cell lines pooled in every well, 379 drugs, each at exactly three doses (0.05, 0.5, 5 µM), 14 plates,
about 96M cells that pass the release's filter. Code: [`sciplex_tahoe/`](../../sciplex_tahoe/), jobs: [`slurm/tahoe/`](../../slurm/tahoe/).

## Design facts that shape everything downstream

- **Dose is confounded with plate.** Each plate holds essentially one dose, so a drug's three doses sit on three
  plates. Every plate has two DMSO wells, so each condition is compared with the DMSO cells of its *own* plates
  (weighted by how many of its cells each plate holds; 156 drug-dose conditions span two plates).
- Each expression shard is one plate × all 50 lines, so any cell-line subset needs one full pass over the 338 GB
  table. `extract` streams it (24 workers, ~25 min), keeps listed cells and deletes each shard.
- 21 drugs are shared with sci-Plex3 (including Belinostat, TAK-901 and Panobinostat); there are only three real
  HDAC inhibitors.

## Subset v1

| | |
|---|---|
| cell lines | A549 (the sci-Plex3 panel's line), SW480 (colon), PANC-1 (pancreas), A498 (kidney), A-172 (glioblastoma) |
| cells | 3,383,211: at most 500 per (line, drug well) and 1,000 per DMSO well, seeded (~28k DMSO cells per line) |
| genes | 2,000 HVGs chosen **within each line** (scanpy's batch_key rule); top genes are response genes (TOP2A, MKI67, IFIT2, EGR1, CXCL8). Pooled HVGs were dominated by cell-line identity genes and are kept as `tahoe_subset_pooledhvg.h5ad` |
| X | log1p(CP10K), size factor from all genes; `layers["counts"]` raw counts |
| file | `/zfsauton/scratch/yixiz/tahoe100m/subset_v1/tahoe_subset.h5ad` (3.0 GB, not in git) |

## Split v1 ([`configs/tahoe_split_v1.json`](../../configs/tahoe_split_v1.json), seed 0)

| split | drugs | conditions | what is held out |
|---|---|---|---|
| ood | 38 | 570 | every dose of the drug, all lines (unseen drugs) |
| test | 102 | 510 | 0.5 µM only; 0.05 and 5 µM are in training (held-out middle dose) |
| val | 34 | 170 | as test |
| train | 205 | 4,434 | |

Adagrasib and Afatinib (doses spread over more than two plates) are train-only. The random OOD draw contains
compounds that are probably inert (Adenine, Uridine, Folic acid, Aspirin), so unseen-drug results should be read
by response strength. The held-out-dose gaps are 10× each way (0.05 → 0.5 → 5 µM).

## Running

```bash
slurm/tahoe/submit.sh STAGES=meta                       # metadata + design profile -> results/tahoe/profile/
slurm/tahoe/submit.sh                                   # keep, extract, genes, split, build
slurm/tahoe/submit.sh STAGES="genes build" HVG_MODE=pooled   # redraw genes from the cached per-line sums
```

`qos_cpu` allows 10 submitted jobs per user (array tasks count), so `extract` is 2 array tasks × 12 workers.

## Benchmark (the standard pipeline on the subset)

`sciplex_tahoe.prep` writes the subset in chemCPA's file layout, so `sciplex_standard` (teacher2, Ours,
the DOLORIS port, scoring) runs on it unchanged, with every path passed explicitly
(`/zfsauton/scratch/yixiz/tahoe100m/subset_v1/tahoe_bench.h5ad`, split `configs/tahoe_bench_split_v1.json`,
results `results/tahoe/bench/`).

- **Cells:** at most 200 per training condition and 300 per held-out condition (seeded), all DMSO cells
  (1,389,538 in total).
- **Plate-matched controls.** On this subset a plate's DMSO mean sits a median 0.051 (RMS over genes) from
  its line's DMSO mean, ~5× the sampling error of a plate mean, and makes up a median 48% of a condition's
  line-matched shift (`results/tahoe/bench/diagnose/plate_effect.json`). So each condition's control
  population is its cell line on its majority plate, written as `cell_type = "<line>@<plate>"`: everywhere
  the standard code matches controls by `cell_type` (CellFlow pairs, generation sources, the teacher's mean
  shifts, DOLORIS's control inversion, the vehicle reference) it is then plate-matched. Two code changes
  apply only to such labels: teacher2 still groups by (cell line, dose), and Ours encodes the label as line
  one-hot + plate one-hot.
- **DEGs** (DE20/DE40): top 50 by |Welch t| against the plate-matched DMSO cells.
- **Dropped drugs:** Sacubitril/Valsartan and Verteporfin have no structure in the release (both train-only).
  "Erdafitinib " and "Selinexor " carry a trailing space in sample_metadata; prep looks their SMILES up by
  the stripped name.
- **Ours arm:** structure only. With annotations allowed the teacher still chose `structure3` (Uni-Mol + RDKit
  + Morgan; leave-one-drug-out error 0.862 of "no effect", against 0.881 for MOA and 0.896 for target), so an
  annotation arm would be identical. This is the like-for-like comparison with DOLORIS.
- **GPU nodes:** the CellFlow environment runs on RTX 2080 Ti nodes; on a V100 node (gpu21) JAX could not
  load cuSPARSE and fell back to CPU. The DOLORIS port (PyTorch) runs on V100.

```bash
slurm/tahoe/submit.sh STAGES="prep spec embed teacher2 ours"     # then doloris on its own (debug/legacy QoS)
slurm/tahoe/submit.sh STAGES="score report" AFTER=<ours>:<doloris>
slurm/tahoe/submit.sh STAGES=report                              # redraw the tables from saved scores
```
