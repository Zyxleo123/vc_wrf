#!/bin/bash
# Submit the poster figure job; this script only calls sbatch.
#   figs (CPU)   results/poster/fig/*.{pdf,png} from saved tables
# usage: slurm/poster/submit.sh [VAR=value ...]   e.g. POSTER_ONLY="05_pc1_ridges 08_tahoe_benchmark"
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
for name in $(compgen -v SLURM_); do unset "$name"; done
source slurm/poster/defaults.sh "$@"
logs="$POSTER_ROOT/logs"
mkdir -p "$logs" "$POSTER_ROOT/submissions"
env_file=$(mktemp "$POSTER_ROOT/submissions/$(date +%Y%m%d-%H%M%S)-XXXX.env")
for name in REPO VENV FONT_DIR POSTER_ROOT POSTER_ONLY POSTER_STD_OURS POSTER_TAHOE_OURS POSTER_TAHOE_DOLORIS POSTER_TAHOE_TRAINMEAN POSTER_TAHOE_H_DOSE POSTER_TAHOE_H_DRUG; do
  printf '%s=%q\n' "$name" "${!name}"
done > "$env_file"
echo "+ sbatch --parsable --output=$logs/%x-%j.out slurm/poster/figs.sbatch $env_file" >&2
id=$(sbatch --parsable --output="$logs/%x-%j.out" slurm/poster/figs.sbatch "$env_file")
echo "figs=${id%%;*}"
echo "log: $logs/poster-figs-${id%%;*}.out"
