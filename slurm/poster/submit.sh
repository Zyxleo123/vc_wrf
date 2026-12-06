#!/bin/bash
# Submit the poster figure job; this script only calls sbatch.
#   mean (CPU)   results/poster/data/mean_check.npz (reads the panel; only when POSTER_STAGES has "mean")
#   figs (CPU)   results/poster/fig/*.{pdf,png} and the mock-up from saved tables; after mean if both run
# usage: slurm/poster/submit.sh [VAR=value ...]   e.g. POSTER_ONLY="05_pc1_ridges 08_tahoe_benchmark"
#        POSTER_STAGES="mean figs" slurm/poster/submit.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
for name in $(compgen -v SLURM_); do unset "$name"; done
source slurm/poster/defaults.sh "$@"
logs="$POSTER_ROOT/logs"
mkdir -p "$logs" "$POSTER_ROOT/submissions"
env_file=$(mktemp "$POSTER_ROOT/submissions/$(date +%Y%m%d-%H%M%S)-XXXX.env")
for name in REPO VENV FONT_DIR POSTER_ROOT POSTER_STAGES POSTER_ONLY POSTER_STD_OURS POSTER_TAHOE_OURS POSTER_TAHOE_DOLORIS POSTER_TAHOE_TRAINMEAN POSTER_TAHOE_H_DOSE POSTER_TAHOE_H_DRUG; do
  printf '%s=%q\n' "$name" "${!name}"
done > "$env_file"
deps=()
if [[ " $POSTER_STAGES " == *" mean "* ]]; then
  echo "+ sbatch --parsable --output=$logs/%x-%j.out slurm/poster/mean.sbatch $env_file" >&2
  mid=$(sbatch --parsable --output="$logs/%x-%j.out" slurm/poster/mean.sbatch "$env_file")
  echo "mean=${mid%%;*}"
  deps=(--dependency=afterok:${mid%%;*})
fi
if [[ " $POSTER_STAGES " == *" figs "* ]]; then
  echo "+ sbatch --parsable ${deps[*]} --output=$logs/%x-%j.out slurm/poster/figs.sbatch $env_file" >&2
  id=$(sbatch --parsable "${deps[@]}" --output="$logs/%x-%j.out" slurm/poster/figs.sbatch "$env_file")
  echo "figs=${id%%;*}"
  echo "log: $logs/poster-figs-${id%%;*}.out"
fi
