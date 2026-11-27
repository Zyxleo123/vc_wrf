#!/bin/bash
#SBATCH --job-name=tahoe-build
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=192G
#SBATCH --time=06:00:00
# Assemble TAHOE_OUT/tahoe_subset.h5ad (log1p CP10K on HVGs + raw counts layer).
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/tahoe/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/tahoe/preamble.sh" "$@"

python -m sciplex_tahoe.extract build --root "$TAHOE_DATA" --out "$TAHOE_OUT" --split-file "$SPLIT_FILE"
