#!/bin/bash
# Submit the report jobs; this script only calls sbatch.
#   figs (CPU)   vc_11781/fig/*.pdf and vc_11781/tab/*.tex from saved score files and arrays
#   pdf  (CPU)   vc_11781/build/main.pdf and page previews (tectonic); after figs if both run
#                then mirrors the report sources and the PDF to report/, which this repository tracks
# usage: slurm/report/submit.sh [VAR=value ...]   e.g. REPORT_STAGES="figs pdf"   REPORT_STAGES=pdf
# NOTE: rebuilt on 2026-12-06 (see defaults.sh): same stages, env-file variables and log paths as the
# submission 20261206-152431-hsMt.env; the original wording was lost.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
for name in $(compgen -v SLURM_); do unset "$name"; done
source slurm/report/defaults.sh "$@"
logs="$REPORT_ROOT/logs"
mkdir -p "$logs" "$REPORT_ROOT/submissions"
env_file=$(mktemp "$REPORT_ROOT/submissions/$(date +%Y%m%d-%H%M%S)-XXXX.env")
for name in REPO VENV FONT_DIR REPORT_DIR REPORT_ROOT REPORT_EXPORT REPORT_DATA REPORT_STAGES REPORT_ONLY REPORT_STD_OURS \
            REPORT_STD_OURS_RAW REPORT_TAHOE_OURS REPORT_TAHOE_OURS_RAW REPORT_TAHOE_DOLORIS TEX_BIN REPORT_PAGE_DPI; do
  printf '%s=%q\n' "$name" "${!name}"
done > "$env_file"
deps=()
if [[ " $REPORT_STAGES " == *" figs "* ]]; then
  echo "+ sbatch --parsable --output=$logs/%x-%j.out slurm/report/figs.sbatch $env_file" >&2
  fid=$(sbatch --parsable --output="$logs/%x-%j.out" slurm/report/figs.sbatch "$env_file")
  echo "figs=${fid%%;*}"
  echo "log: $logs/report-figs-${fid%%;*}.out"
  deps=(--dependency=afterok:${fid%%;*})
fi
if [[ " $REPORT_STAGES " == *" pdf "* ]]; then
  echo "+ sbatch --parsable ${deps[*]} --output=$logs/%x-%j.out slurm/report/pdf.sbatch $env_file" >&2
  pid=$(sbatch --parsable "${deps[@]}" --output="$logs/%x-%j.out" slurm/report/pdf.sbatch "$env_file")
  echo "pdf=${pid%%;*}"
  echo "log: $logs/report-pdf-${pid%%;*}.out"
fi
