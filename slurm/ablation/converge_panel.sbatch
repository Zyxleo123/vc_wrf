#!/bin/bash
#SBATCH --job-name=rep-abl-convpanel
#SBATCH --partition=legacy
#SBATCH --gres=gpu:rtx_2080_ti:1
#SBATCH --exclude=gpu15
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
# One array task per arm of $CONVERGE_PANEL_ARMS ("name:variant[:monitor]"): the held-out-dose panel version of
# converge.sbatch (sciplex_ablation.converge_panel) -> $ABL_ROOT/converge_panel/<name>/seed_<s>/. Finished seeds are skipped.
# legacy/rtx_2080_ti per myfree (2026-12-06); gpu15 excluded as in slurm/interp; ~15 min per seed.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/ablation/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
JOB_VENV_VAR=CELLFLOW_VENV
source "$REPO_DIR/slurm/ablation/preamble.sh" "$@"
ITEM=$(array_item CONVERGE_PANEL_ARMS)
IFS=: read -r NAME VARIANT MODE <<<"$ITEM"
extra=()
[[ "${MODE:-}" == monitor ]] && extra=(--monitor-only)
for SEED in $SEEDS; do
  echo "== converge_panel $NAME (configs/interp/cellflow_$VARIANT.json ${MODE:-}) seed $SEED"
  python -m sciplex_ablation.converge_panel --variant "$VARIANT" --name "$NAME" --seed "$SEED" \
    --root "$ABL_ROOT" --src "$INTERP_SRC" --panel "$PANEL" "${extra[@]}"
done
