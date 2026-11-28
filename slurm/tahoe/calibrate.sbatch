#!/bin/bash
#SBATCH --job-name=tahoe-calibrate
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
# Marginal transport + control-variate centring for $CAL_METHOD (default: the first arm, i.e. Ours; also
# doloris_bestval, centred on its own sampler draw) via sciplex_standard.calibrate --centre: sweep gamma
# on val, choose it with sciplex_tahoe.pick_gamma (rule fixed in advance), then write val/test/ood cells at
# that gamma -> preds/<arm>_cal_cv. The centring's source-draw check is printed first.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/tahoe/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/tahoe/preamble.sh" "$@"

read -ra arms <<<"$ARMS"
METHOD="${CAL_METHOD:-${arms[0]%%:*}}"
python -c "from sciplex_standard.centre import check; from sciplex_standard.data import StdData; from pathlib import Path
d = StdData('$BENCH_FILE')
for s in [int(x) for x in '$SEEDS'.split()]: check(d, Path('$BENCH_ROOT'), '$METHOD', s)"
# how much of each method's source-draw deviation reaches its cells (1 = all), fitted on val; printed for
# the first arm as well so the two methods' corrections can be compared
python -c "from sciplex_standard.centre import fit_beta; from sciplex_standard.data import StdData; from pathlib import Path
d = StdData('$BENCH_FILE')
for m in dict.fromkeys(['${arms[0]%%:*}', '$METHOD']): fit_beta(d, Path('$BENCH_ROOT'), m, [int(x) for x in '$SEEDS'.split()])"
python -m sciplex_standard.calibrate --file "$BENCH_FILE" --root "$BENCH_ROOT" --method "$METHOD" \
  --splits val --seeds $SEEDS --gammas 0.0 0.25 0.5 0.75 0.9 1.0 --zero-rate vehicle --centre --centre-beta "$CENTRE_BETA"
BETA="$CENTRE_BETA"
[[ "$BETA" == fit ]] && BETA=$(python -c "import json; print(json.load(open('$BENCH_ROOT/diagnose/centre_beta_$METHOD.json'))['beta'])")
echo "== centring beta: $BETA"
GAMMA=$(python -m sciplex_tahoe.pick_gamma --root "$BENCH_ROOT" --method "$METHOD" | tail -n 1)
echo "== chosen gamma on val: $GAMMA"
cp "$BENCH_ROOT/diagnose/calibrate_${METHOD}_cv.jsonl" "$BENCH_ROOT/diagnose/calibrate_${METHOD}_cv_sweep.jsonl"   # the write below overwrites it
python -m sciplex_standard.calibrate --file "$BENCH_FILE" --root "$BENCH_ROOT" --method "$METHOD" \
  --splits val test ood --seeds $SEEDS --gammas "$GAMMA" --zero-rate vehicle --centre --centre-beta "$BETA" --write-gamma "$GAMMA"
