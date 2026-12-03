#!/bin/bash
#SBATCH --job-name=tahoe-trainmean
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
# trainMean reference (scPerturBench's baseline: cells ~ N(training mean, control SD)) written as a prediction
# set, preds/trainmean/seed_*/{val,test,ood}.h5ad, so score/report treat it like any method. Resumable.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/tahoe/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/tahoe/preamble.sh" "$@"

python -m sciplex_tahoe.scperturbench preds --root "$BENCH_ROOT" --file "$BENCH_FILE" --method trainmean
