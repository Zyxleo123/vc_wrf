#!/bin/bash
#SBATCH --job-name=slides-figs
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
# Slide figures from saved tables only (dose sweep, embedding mean check); no model, no cells.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/slides/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/slides/preamble.sh" "$@"
python -m sciplex_slides.figures --out "$SLIDES_ROOT/fig"
