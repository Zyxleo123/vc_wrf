#!/bin/bash
#SBATCH --job-name=rep-abl-oracle
#SBATCH --partition=legacy
#SBATCH --gres=gpu:rtx_2080_ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
# Oracle-embedding reference: the trained full model ($STD_SRC/runs/$ABL_FULL_RUN, not retrained) generates with
# each held-out condition's embedding replaced by the projection of its *measured* mean shift
# (sciplex_ablation.oracle). Not a prediction: it bounds what a perfect embedding would give this flow.
# Generation needs the model, hence the GPU; -> $ABL_ROOT/preds/abl_oracle.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/ablation/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
JOB_VENV_VAR=CELLFLOW_VENV
source "$REPO_DIR/slurm/ablation/preamble.sh" "$@"
mkdir -p "$ABL_ROOT/teacher" "$ABL_ROOT/runs"
python -m sciplex_ablation.oracle --shifts "$STD_SRC/diagnose/shifts.npz" --teacher "$STD_SRC/teacher/$ABL_TEACHER" \
  --out "$ABL_ROOT/teacher/std_autodec_oracle.npz"
ln -sfn "$STD_SRC/runs/$ABL_FULL_RUN" "$ABL_ROOT/runs/abl_oracle"
for SEED in $SEEDS; do
  python -m sciplex_standard.ours generate --seed "$SEED" --file "$STD_FILE" --root "$ABL_ROOT" \
    --molecules "$STD_SRC/unimol_embed.npz" --tag abl_oracle --teacher std_autodec_oracle.npz
done
