#!/bin/bash
#SBATCH --job-name=poster-figs
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
# Poster figures from saved tables and profiles only; no model, no cells beyond saved PC1 profiles.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/poster/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/poster/preamble.sh" "$@"
only=()
[[ -n "$POSTER_ONLY" ]] && only=(--only $POSTER_ONLY)
python -m sciplex_poster.collect --out "$POSTER_ROOT/data"
python -m sciplex_poster.figures --data "$POSTER_ROOT/data" --out "$POSTER_ROOT/fig" "${only[@]}"
python -m sciplex_poster.equations --out "$POSTER_ROOT/fig"   # method equations (m3, m4); cheap, always redrawn
python -m sciplex_poster.method draw --data "$POSTER_ROOT/data/method.npz" --out "$POSTER_ROOT/fig"   # m0-m2 from saved npz
python -I "$REPO/sciplex_poster/preview.py" "$POSTER_ROOT/poster_mockup.png"   # PIL mock-up of the poster layout
ls -l "$POSTER_ROOT/fig"
