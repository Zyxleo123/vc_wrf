#!/bin/bash
# Submit the ablation and analysis jobs behind the report's analysis section; this script only calls sbatch.
#
#   fit    (GPU array: arm)   train + generate each ablation arm of $ABL_ARMS, 3 seeds per task
#   oracle (GPU)              the trained full model generating from the measured (oracle) embedding
#   cal    (CPU)   after fit, oracle (afterany)  main-run generation protocol applied to every arm
#   score  (CPU array: split) after cal          benchmark metrics for every arm
#   dose   (GPU)              dose sweeps of the held-out-dose panel's ablation arms (isolated copy of the study root)
#   sim    (CPU)              similarity-weight analysis of the condition response embedding (no model)
#   collect (CPU)  after score, sim (afterany)   raw-number tables (CSV + docs/ablation/README.md) and figures from saved scores
#
# usage: slurm/ablation/submit.sh [VAR=value ...]   e.g. STAGES=collect   STAGES="cal score" AFTER=<jobid>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
for name in $(compgen -v SLURM_); do unset "$name"; done
source slurm/ablation/defaults.sh "$@"
logs="$ABL_ROOT/logs"
mkdir -p "$logs" "$ABL_ROOT/submissions"
env_file=$(mktemp "$ABL_ROOT/submissions/$(date +%Y%m%d-%H%M%S)-XXXX.env")
for name in REPO VENV CELLFLOW_VENV FONT_DIR STD_FILE STD_SRC ABL_ROOT ABL_ARMS ABL_TEACHER ABL_FULL_RUN \
            INTERP_SRC PANEL DOSE_ARMS DOSE_EXISTING SEEDS SPLITS CAL_GAMMA CAL_PARALLEL STAGES AFTER; do
  printf '%s=%q\n' "$name" "${!name}"
done > "$env_file"
submit() {
  echo "+ sbatch --parsable $*" >&2
  local id
  id=$(sbatch --parsable "$@") || { echo "sbatch failed: $*" >&2; return 1; }
  echo "${id%%;*}"
}
read -ra arms <<<"$ABL_ARMS"
read -ra splits <<<"$SPLITS"
read -ra gpu <<<"$GPU_FLAGS"
declare -A id
for stage in $STAGES; do
  deps=(); kind=afterok
  extra=(--output="$logs/%x-%j.out")
  case "$stage" in
    fit) extra=("${gpu[@]}" --array="0-$(( ${#arms[@]} - 1 ))" --output="$logs/%x-%A_%a.out") ;;
    oracle) extra=("${gpu[@]}" --output="$logs/%x-%j.out") ;;
    dose) kind=afterany ;;
    cal) kind=afterany; for s in fit oracle; do [[ -n "${id[$s]:-}" ]] && deps+=("${id[$s]}"); done ;;
    score) [[ -n "${id[cal]:-}" ]] && deps=("${id[cal]}")
           extra=(--array="0-$(( ${#splits[@]} - 1 ))" --output="$logs/%x-%A_%a.out") ;;
    sim) ;;
    collect) kind=afterany; for s in score sim dose; do [[ -n "${id[$s]:-}" ]] && deps+=("${id[$s]}"); done ;;
    *) echo "unknown stage: $stage" >&2; exit 2 ;;
  esac
  [[ -n "$AFTER" ]] && deps+=("$AFTER")
  dep=()
  (( ${#deps[@]} )) && dep=(--dependency="$kind:$(IFS=:; echo "${deps[*]}")")
  id[$stage]=$(submit "${dep[@]}" "${extra[@]}" "slurm/ablation/$stage.sbatch" "$env_file")
  echo "$stage=${id[$stage]}"
done
echo "env file: $env_file"
echo "logs: $logs"
