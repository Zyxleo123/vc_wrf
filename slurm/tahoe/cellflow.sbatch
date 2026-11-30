#!/bin/bash
#SBATCH --job-name=tahoe-cellflow
#SBATCH --partition=legacy
#SBATCH --gres=gpu:rtx_2080_ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
# One array task per seed of $SEEDS: train plain CellFlow (sciplex_standard.ours with configs/standard_cellflow_v1.json:
# no condition response embedding, no grouped velocity matching) and generate val/test/ood cells -> preds/cellflow.
# legacy/rtx_2080_ti: the CellFlow env only works on 2080 Ti nodes (V100 gpu21: cuSPARSE missing); AVAILABLE 2026-11-28.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/tahoe/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
JOB_VENV_VAR=CELLFLOW_VENV
source "$REPO_DIR/slurm/tahoe/preamble.sh" "$@"

SEED=$(array_item SEEDS)
echo "== cellflow seed $SEED"
python -m sciplex_standard.ours train --seed "$SEED" --file "$BENCH_FILE" --root "$BENCH_ROOT" \
  --molecules "$BENCH_ROOT/unimol_embed.npz" --tag cellflow --config "$REPO/configs/standard_cellflow_v1.json"
python -m sciplex_standard.ours generate --seed "$SEED" --file "$BENCH_FILE" --root "$BENCH_ROOT" \
  --molecules "$BENCH_ROOT/unimol_embed.npz" --tag cellflow
