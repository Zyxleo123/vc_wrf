#!/bin/bash
#SBATCH --job-name=rep-abl-collect
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
# Ablation tables (CSV + docs/ablation/tables.md) and figures from saved score rows and dose sweeps; no model.
# Missing inputs (an arm not scored yet, no dose sweeps) are reported and left out, so this can be rerun as jobs finish.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/ablation/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/ablation/preamble.sh" "$@"
python -m sciplex_ablation.collect --panel "$PANEL"
python -m sciplex_ablation.latex --root "$ABL_ROOT" --out "$REPO/vc_11781/tab"
