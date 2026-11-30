#!/bin/bash
#SBATCH --job-name=std-slices
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
# Mean-level metrics (R², Pearson of the change from control) and the held-out-dose grouping of Table 1,
# from the saved predictions; per-prediction means are cached, so a rerun only reads new files.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/standard/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/standard/preamble.sh" "$@"
read -ra splits <<<"$SLICE_SPLITS"
python -m sciplex_standard.slices extract --splits "${splits[@]}" --file "$STD_FILE" --root "$STD_ROOT"
