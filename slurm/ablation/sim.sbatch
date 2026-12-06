#!/bin/bash
#SBATCH --job-name=rep-abl-sim
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
# Similarity-weight analysis of the condition response embedding (sciplex_ablation.similarity): drug description
# and temperature, scored on the embedding alone from the cached mean shifts. No model, no generated cells.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/ablation/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/ablation/preamble.sh" "$@"
python -m sciplex_ablation.similarity --root "$STD_SRC" --file "$STD_FILE" --out "$ABL_ROOT/tables"
