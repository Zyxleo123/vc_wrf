#!/bin/bash
#SBATCH --job-name=tahoe-prep
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=04:00:00
# The subset in the chemCPA layout (capped cells, plate-matched DEGs) + standard-format split + plate-effect check.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/tahoe/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/tahoe/preamble.sh" "$@"

python -m sciplex_tahoe.prep --subset "$TAHOE_OUT/tahoe_subset.h5ad" --split "$SPLIT_FILE" --out "$BENCH_FILE" \
  --split-out "$STD_SPLIT_FILE" --report "$BENCH_ROOT/diagnose/plate_effect.json"
