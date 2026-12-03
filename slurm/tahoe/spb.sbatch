#!/bin/bash
#SBATCH --job-name=tahoe-spb
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
# Every method of $SPB_METHODS in turn (one job: qos_cpu allows 10 submitted jobs per user): scPerturBench / StateXDiff metrics on its saved test/ood cells
# (sciplex_tahoe.scperturbench score; resumable). CellFlow env for ott (Wasserstein), JAX on CPU.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/tahoe/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
JOB_VENV_VAR=CELLFLOW_VENV
source "$REPO_DIR/slurm/tahoe/preamble.sh" "$@"
export JAX_PLATFORMS=cpu

for METHOD in $SPB_METHODS; do
  echo "== scperturbench metrics for $METHOD"
  python -m sciplex_tahoe.scperturbench score --root "$BENCH_ROOT" --file "$BENCH_FILE" --method "$METHOD"
done
