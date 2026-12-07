#!/bin/bash
#SBATCH --job-name=rep-abl-converge
#SBATCH --partition=legacy
#SBATCH --gres=gpu:rtx_2080_ti:1
#SBATCH --exclude=gpu15
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
# One array task per arm of $CONVERGE_ARMS ("name:config-stem[:monitor]"): retrain the benchmark model for every seed
# while recording the grouped velocity matching loss on training batches and on fixed training / held-out /
# unseen-drug evaluation sets (sciplex_ablation.converge) -> $ABL_ROOT/converge/<name>/seed_<s>/. "monitor" computes
# the term at weight 0. Finished seeds are skipped (resumable). $CONVERGE_STEPS (optional) shortens a smoke run.
# legacy/rtx_2080_ti per myfree (2026-12-06): the CellFlow env fails on V100; ~15-20 min per seed.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/ablation/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
JOB_VENV_VAR=CELLFLOW_VENV
source "$REPO_DIR/slurm/ablation/preamble.sh" "$@"
ITEM=$(array_item CONVERGE_ARMS)
IFS=: read -r NAME STEM MODE <<<"$ITEM"
extra=()
[[ "${MODE:-}" == monitor ]] && extra=(--monitor-only)
for SEED in $SEEDS; do
  echo "== converge $NAME (configs/ablation/std_$STEM.json ${MODE:-}) seed $SEED"
  python -m sciplex_ablation.converge --config "$REPO/configs/ablation/std_$STEM.json" --name "$NAME" --seed "$SEED" \
    --root "$ABL_ROOT" --src "$STD_SRC" --file "$STD_FILE" --teacher "$ABL_TEACHER" "${extra[@]}"
done
