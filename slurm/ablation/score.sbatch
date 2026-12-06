#!/bin/bash
#SBATCH --job-name=rep-abl-score
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
# One array task per split of $SPLITS: the benchmark's metrics + MMD² for every ablation arm's saved cells
# (same scorer and same vehicle/replicate references as the main runs) -> $ABL_ROOT/scores/<split>.jsonl.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/ablation/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/ablation/preamble.sh" "$@"
SPLIT=$(array_item SPLITS)
n=$(ls "$ABL_ROOT"/preds/*/seed_*/"$SPLIT".h5ad 2>/dev/null | wc -l)
if (( n == 0 )); then echo "SKIP: no generated cells under $ABL_ROOT/preds for $SPLIT (upstream never ran)"; exit 0; fi
python -m sciplex_standard.evaluate score --split "$SPLIT" --file "$STD_FILE" --root "$ABL_ROOT"
