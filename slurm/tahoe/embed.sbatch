#!/bin/bash
#SBATCH --job-name=tahoe-embed
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# Uni-Mol CLS embeddings of the drugs (own environment, CPU). Skips if the file exists.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/tahoe/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
JOB_VENV_VAR=UNIMOL_VENV
source "$REPO_DIR/slurm/tahoe/preamble.sh" "$@"

python -I sciplex_doloris/unimol_embed.py --smiles-csv "$BENCH_ROOT/smiles.csv" --weights-dir "$UNIMOL_WEIGHTS" \
  --out "$BENCH_ROOT/unimol_embed.npz"
