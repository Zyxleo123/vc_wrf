#!/bin/bash
#SBATCH --job-name=tahoe-keep
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
# Keep-list of cells for the subset (seeded per-condition cap) and the shard listing.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/tahoe/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/tahoe/preamble.sh" "$@"

read -ra lines <<<"$LINES"
python -m sciplex_tahoe.extract keep --root "$TAHOE_DATA" --out "$TAHOE_OUT" --lines "${lines[@]}" --cap "$CAP" --cap-dmso "$CAP_DMSO"
