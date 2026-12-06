#!/bin/bash
#SBATCH --job-name=rep-abl-dose
#SBATCH --partition=legacy
#SBATCH --gres=gpu:rtx_2080_ti:1
#SBATCH --exclude=gpu15
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
# Dose sweeps (validation drugs, held-out-dose panel) for the ablation arms of $DOSE_ARMS, so the dose gain of the
# poster can be reported per component. Generation needs the model, hence the GPU. Works in an isolated copy of the
# study root ($ABL_ROOT/interp: runs and embeddings are symlinks, existing sweeps are symlinks, new sweeps and the
# collected curves are written here), so results/interp/figures/dose -- which the poster and report read -- is untouched.
# An arm without a finished run is skipped with a message; finished sweeps are skipped (resumable).
# legacy/rtx_2080_ti per myfree (2026-12-06); gpu15 excluded as in slurm/interp (CUDA start-up hangs).
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/ablation/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
JOB_VENV_VAR=CELLFLOW_VENV
source "$REPO_DIR/slurm/ablation/preamble.sh" "$@"
SRC="$INTERP_SRC" ROOT="$ABL_ROOT/interp"
mkdir -p "$ROOT/figures/dose"
ln -sfn "$SRC/cellflow" "$ROOT/cellflow"
ln -sfn "$SRC/teacher" "$ROOT/teacher"
cp -f "$SRC/figures/axes.json" "$SRC/figures/axes.csv" "$ROOT/figures/"
for m in $DOSE_EXISTING; do
  [[ -d "$SRC/figures/dose/$m" ]] && ln -sfn "$SRC/figures/dose/$m" "$ROOT/figures/dose/$m"
done
for ARM in $DOSE_ARMS; do
  for SEED in $SEEDS; do
    if [[ ! -f "$SRC/cellflow/$ARM/seed_$SEED/training_complete.json" ]]; then
      echo "SKIP $ARM seed $SEED: no finished run under $SRC/cellflow"; continue
    fi
    python -m sciplex_interp.dose_sweep generate --family cellflow --variant "$ARM" --seed "$SEED" --data "$PANEL" --root "$ROOT"
  done
done
ls -l "$ROOT/figures/dose"
