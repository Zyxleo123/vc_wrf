#!/bin/bash
# Submit the slide jobs; this script only calls sbatch.
#
#   figs (CPU)                 slide figures from saved tables
#   deck (CPU)  after figs     .pptx, package check, layout preview (+ afterany:$AFTER_ANY, e.g. the
#                              standard benchmark's report job; the deck gates on those scores itself)
#
# usage: slurm/slides/submit.sh [VAR=value ...]   e.g. STAGES=deck   AFTER_ANY=106183
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
for name in $(compgen -v SLURM_); do
  unset "$name"
done
source slurm/slides/defaults.sh "$@"
logs="$SLIDES_ROOT/logs"
mkdir -p "$logs" "$SLIDES_ROOT/submissions"
env_file=$(mktemp "$SLIDES_ROOT/submissions/$(date +%Y%m%d-%H%M%S)-XXXX.env")
for name in REPO VENV PPTX_SITE FONT_DIR PPTX_VALIDATE SLIDES_ROOT DECK_NAME STD_ROOT STAGES AFTER_ANY; do
  printf '%s=%q\n' "$name" "${!name}"
done > "$env_file"
submit() {
  echo "+ sbatch --parsable $*" >&2
  local id
  id=$(sbatch --parsable "$@") || { echo "sbatch failed: $*" >&2; return 1; }
  echo "${id%%;*}"
}
declare -A id
for stage in $STAGES; do
  deps=()
  case "$stage" in
    figs) ;;
    deck)
      [[ -n "${id[figs]:-}" ]] && deps+=("afterok:${id[figs]}")
      [[ -n "$AFTER_ANY" ]] && deps+=("afterany:$AFTER_ANY")
      ;;
    *) echo "unknown stage: $stage" >&2; exit 2 ;;
  esac
  dep=()
  (( ${#deps[@]} )) && dep=(--dependency="$(IFS=,; echo "${deps[*]}")")
  id[$stage]=$(submit "${dep[@]}" --output="$logs/%x-%j.out" "slurm/slides/$stage.sbatch" "$env_file")
  echo "$stage=${id[$stage]}"
done
echo "env file: $env_file"
