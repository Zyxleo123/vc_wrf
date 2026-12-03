#!/bin/bash
#SBATCH --job-name=tahoe-spb-report
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
# Tables from the saved scPerturBench-metric rows -> $BENCH_ROOT/scperturbench.md; run alone to redraw.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/tahoe/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/tahoe/preamble.sh" "$@"

python -m sciplex_tahoe.scperturbench report --root "$BENCH_ROOT"
