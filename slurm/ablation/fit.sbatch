#!/bin/bash
#SBATCH --job-name=rep-abl-fit
#SBATCH --partition=legacy
#SBATCH --gres=gpu:rtx_2080_ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=10:00:00
# One array task per arm of $ABL_ARMS: train configs/ablation/std_<arm>.json on the standard sci-Plex 3 benchmark for
# every seed and generate val/test/ood cells -> $ABL_ROOT/preds/abl_<arm>. Same pipeline as Ours
# (sciplex_standard.ours), same condition response embedding file; finished seeds are skipped (resumable).
# legacy/rtx_2080_ti: gpu16-19 AVAILABLE in myfree (2026-12-06); Ours takes ~15 min per seed there.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/ablation/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
JOB_VENV_VAR=CELLFLOW_VENV
source "$REPO_DIR/slurm/ablation/preamble.sh" "$@"
ARM=$(array_item ABL_ARMS)
CONFIG="$REPO/configs/ablation/std_$ARM.json"
[[ -f "$CONFIG" ]] || { echo "missing $CONFIG" >&2; exit 2; }
mkdir -p "$ABL_ROOT/teacher"
ln -sf "$STD_SRC/teacher/$ABL_TEACHER" "$ABL_ROOT/teacher/$ABL_TEACHER"
for SEED in $SEEDS; do
  echo "== abl_$ARM seed $SEED config $CONFIG"
  python -m sciplex_standard.ours train --seed "$SEED" --file "$STD_FILE" --root "$ABL_ROOT" \
    --molecules "$STD_SRC/unimol_embed.npz" --tag "abl_$ARM" --teacher "$ABL_TEACHER" --config "$CONFIG"
  python -m sciplex_standard.ours generate --seed "$SEED" --file "$STD_FILE" --root "$ABL_ROOT" \
    --molecules "$STD_SRC/unimol_embed.npz" --tag "abl_$ARM" --teacher "$ABL_TEACHER"
done
