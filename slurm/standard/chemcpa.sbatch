#!/bin/bash
#SBATCH --job-name=std-chemcpa
#SBATCH --partition=legacy
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
# One array task per seed group of $FIT_GROUPS (as the submitter sets it): train chemCPA (sciplex_standard.chemcpa, Gaussian decoder, Uni-Mol drug input)
# and generate val/test/ood cells -> preds/chemcpa. legacy: rtx_2080_ti and v100 nodes AVAILABLE in myfree
# (2026-11-28); chemCPA is torch, which runs on both (only the JAX CellFlow env needs 2080 Ti).
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/standard/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/standard/preamble.sh" "$@"
GROUP=$(array_item FIT_GROUPS)
IFS=, read -ra group <<<"$GROUP"
for SEED in "${group[@]}"; do
  echo "== chemcpa seed $SEED"
  python -m sciplex_standard.chemcpa train --seed "$SEED" --file "$STD_FILE" --root "$STD_ROOT" --molecules "$STD_ROOT/unimol_embed.npz"
  python -m sciplex_standard.chemcpa generate --seed "$SEED" --file "$STD_FILE" --root "$STD_ROOT" --molecules "$STD_ROOT/unimol_embed.npz"
done
