#!/bin/bash
#SBATCH --job-name=rep-abl-cal
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=08:00:00
# The generation protocol of the main runs (source-sample centring + zero-rate transport at gamma $CAL_GAMMA),
# applied unchanged to every ablation arm: $ABL_ROOT/preds/abl_<arm> -> abl_<arm>_cal_cv. One CPU job for all arms
# ($CAL_PARALLEL at a time; qos_cpu caps submitted jobs). An arm whose cells are incomplete is skipped with a
# message and the job still exits 0, so the scoring job behind it runs on what exists.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/ablation/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/ablation/preamble.sh" "$@"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
todo=()
for ARM in $ABL_ARMS oracle; do
  ok=1
  for SEED in $SEEDS; do for S in $SPLITS; do
    [[ -f "$ABL_ROOT/preds/abl_$ARM/seed_$SEED/$S.h5ad" ]] || ok=0
  done; done
  done_all=1
  for SEED in $SEEDS; do for S in $SPLITS; do
    [[ -f "$ABL_ROOT/preds/abl_${ARM}_cal_cv/seed_$SEED/$S.h5ad" ]] || done_all=0
  done; done
  if (( ! ok )); then echo "SKIP abl_$ARM: generated cells incomplete (upstream fit did not finish)"
  elif (( done_all )); then echo "abl_$ARM: already calibrated"
  else todo+=("abl_$ARM"); fi
done
echo "calibrating: ${todo[*]:-nothing}"
(( ${#todo[@]} )) || exit 0
status=0
printf '%s\n' "${todo[@]}" | xargs -P "$CAL_PARALLEL" -I{} bash -c \
  'python -m sciplex_standard.calibrate --file "$STD_FILE" --root "$ABL_ROOT" --method {} --splits $SPLITS --seeds $SEEDS \
     --gammas "$CAL_GAMMA" --zero-rate vehicle --centre --write-gamma "$CAL_GAMMA" > "$ABL_ROOT/logs/cal-{}.log" 2>&1 \
     && echo "calibrated {}" || { echo "FAILED {} (see $ABL_ROOT/logs/cal-{}.log)"; exit 1; }' || status=$?
echo "calibration exit status: $status"
exit $status
