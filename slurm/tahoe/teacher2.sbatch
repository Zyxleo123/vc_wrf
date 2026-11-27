#!/bin/bash
#SBATCH --job-name=tahoe-teacher2
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
# Condition response embedding v2 for every arm in $ARMS (tag:representation), training conditions only.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/tahoe/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/tahoe/preamble.sh" "$@"

for arm in $ARMS; do
  tag="${arm%%:*}" rep="${arm#*:}"
  echo "== teacher2 $tag rep=$rep"
  python -m sciplex_standard.teacher2 --file "$BENCH_FILE" --root "$BENCH_ROOT" \
    --molecules "$BENCH_ROOT/unimol_embed.npz" --smiles "$BENCH_ROOT/smiles.csv" \
    --rep "$rep" --out "$BENCH_ROOT/teacher/${tag}.npz"
done
