#!/bin/bash
#SBATCH --job-name=tahoe-genes
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
# Per-line gene statistics over kept cells (cached) and the highly variable genes (HVG_MODE).
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/tahoe/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/tahoe/preamble.sh" "$@"

python -m sciplex_tahoe.extract genes --root "$TAHOE_DATA" --out "$TAHOE_OUT" --n-hvg "$N_HVG" --hvg-mode "$HVG_MODE"
