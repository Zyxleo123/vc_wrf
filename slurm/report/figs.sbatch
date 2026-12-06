#!/bin/bash
#SBATCH --job-name=report-figs
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
# Report figures and tables from saved score files and arrays only; no model, no cells.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/report/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/report/preamble.sh" "$@"
only=()
[[ -n "$REPORT_ONLY" ]] && only=(--only $REPORT_ONLY)
for f in method.npz mean_check.npz case_dose.npz case_drug.npz; do
  if [[ ! -f "$REPORT_DATA/$f" ]]; then
    echo "gate: $REPORT_DATA/$f is missing (run slurm/poster/submit.sh POSTER_STAGES=\"mean figs\" first); nothing drawn"
    exit 0
  fi
done
python -m sciplex_report.tables --out "$REPORT_DIR/tab" --data "$REPORT_DATA"
python -m sciplex_report.figures --out "$REPORT_DIR/fig" --data "$REPORT_DATA" "${only[@]}"
ls -l "$REPORT_DIR/fig"/fig*.pdf "$REPORT_DIR/tab"
