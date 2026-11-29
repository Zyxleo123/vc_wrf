#!/bin/bash
#SBATCH --job-name=tahoe-score
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
# One array task per split of $BENCH_SPLITS: DOLORIS metrics + MMD² for every saved method and the references.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/tahoe/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/tahoe/preamble.sh" "$@"

SPLIT=$(array_item BENCH_SPLITS)
python -m sciplex_standard.evaluate score --split "$SPLIT" --file "$BENCH_FILE" --root "$BENCH_ROOT"
