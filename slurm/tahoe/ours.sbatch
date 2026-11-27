#!/bin/bash
#SBATCH --job-name=tahoe-ours
#SBATCH --partition=legacy
#SBATCH --gres=gpu:rtx_2080_ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
# One array task per arm of $ARMS: for each seed in $SEEDS, train Ours on that arm's condition response
# embedding (CellFlow environment) and generate val/test/ood cells. legacy/rtx_2080_ti: the CellFlow env has only
# worked on 2080 Ti nodes (gpu14-19); on V100 gpu21 (job 128121) JAX could not load cuSPARSE and fell back to CPU.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/tahoe/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
JOB_VENV_VAR=CELLFLOW_VENV
source "$REPO_DIR/slurm/tahoe/preamble.sh" "$@"

ARM=$(array_item ARMS)
TAG="${ARM%%:*}"
for SEED in $SEEDS; do
  echo "== $TAG seed $SEED"
  python -m sciplex_standard.ours train --seed "$SEED" --file "$BENCH_FILE" --root "$BENCH_ROOT" \
    --molecules "$BENCH_ROOT/unimol_embed.npz" --tag "$TAG" --teacher "${TAG}.npz"
  python -m sciplex_standard.ours generate --seed "$SEED" --file "$BENCH_FILE" --root "$BENCH_ROOT" \
    --molecules "$BENCH_ROOT/unimol_embed.npz" --tag "$TAG" --teacher "${TAG}.npz"
done
