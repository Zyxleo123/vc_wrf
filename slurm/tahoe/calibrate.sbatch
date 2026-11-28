#!/bin/bash
#SBATCH --job-name=tahoe-calibrate
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
# Marginal transport + control-variate centring for Ours (sciplex_standard.calibrate --centre): sweep gamma
# on val, choose it with sciplex_tahoe.pick_gamma (rule fixed in advance), then write val/test/ood cells at
# that gamma -> preds/<arm>_cal_cv. The centring's source-draw check is printed first.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/tahoe/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/tahoe/preamble.sh" "$@"

read -ra arms <<<"$ARMS"
METHOD="${arms[0]%%:*}"
python -c "from sciplex_standard.centre import check; from sciplex_standard.data import StdData; from pathlib import Path
d = StdData('$BENCH_FILE')
for s in [int(x) for x in '$SEEDS'.split()]: check(d, Path('$BENCH_ROOT'), '$METHOD', s)"
python -m sciplex_standard.calibrate --file "$BENCH_FILE" --root "$BENCH_ROOT" --method "$METHOD" \
  --splits val --seeds $SEEDS --gammas 0.0 0.25 0.5 0.75 0.9 1.0 --zero-rate vehicle --centre
GAMMA=$(python -m sciplex_tahoe.pick_gamma --root "$BENCH_ROOT" --method "$METHOD" | tail -n 1)
echo "== chosen gamma on val: $GAMMA"
cp "$BENCH_ROOT/diagnose/calibrate_${METHOD}_cv.jsonl" "$BENCH_ROOT/diagnose/calibrate_${METHOD}_cv_sweep.jsonl"   # the write below overwrites it
python -m sciplex_standard.calibrate --file "$BENCH_FILE" --root "$BENCH_ROOT" --method "$METHOD" \
  --splits val test ood --seeds $SEEDS --gammas "$GAMMA" --zero-rate vehicle --centre --write-gamma "$GAMMA"
