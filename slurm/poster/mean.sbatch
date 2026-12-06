#!/bin/bash
#SBATCH --job-name=poster-mean
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:30:00
# Held-out mean check for the poster (m2_mean_check): reads the sci-Plex panel and the saved embedding once and
# writes results/poster/data/mean_check.npz; the figs job draws from that file only.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/poster/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/poster/preamble.sh" "$@"
python -m sciplex_poster.method collect_mean --data "$POSTER_ROOT/data/method.npz"
