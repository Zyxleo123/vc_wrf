#!/bin/bash
#SBATCH --job-name=tahoe-report
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
# Tables from the saved scores (held-out dose, unseen drugs, by response strength) -> $BENCH_ROOT/report.md.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/tahoe/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/tahoe/preamble.sh" "$@"

read -ra arms <<<"$ARMS"
python -m sciplex_tahoe.report --root "$BENCH_ROOT" --ref "${REPORT_REF:-${arms[0]%%:*}}"
