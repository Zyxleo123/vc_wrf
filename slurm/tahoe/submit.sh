#!/bin/bash
# Submit the Tahoe-100M jobs; this script only calls sbatch.
#
#   meta (CPU)                       download metadata + probe shards, profile the design -> results/tahoe/profile/
#   keep (CPU)                       keep-list of cells (per-condition cap) + shard listing
#   extract (CPU array)  after keep  stream all 3,388 shards, keep listed cells, delete each shard
#   genes (CPU)      after extract   highly variable genes over kept cells
#   split (CPU)      after keep      frozen split (unseen drugs + held-out 0.5 uM) -> $SPLIT_FILE
#   build (CPU)      after genes, split   $TAHOE_OUT/tahoe_subset.h5ad (with obs["split"])
#
# usage: slurm/tahoe/submit.sh [VAR=value ...]   e.g. PROBE_SHARDS="0 100"
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
for name in $(compgen -v SLURM_); do
  unset "$name"
done
source slurm/tahoe/defaults.sh "$@"
logs="$TAHOE_ROOT/logs"
mkdir -p "$logs" "$TAHOE_ROOT/submissions"
env_file=$(mktemp "$TAHOE_ROOT/submissions/$(date +%Y%m%d-%H%M%S)-XXXX.env")
for name in REPO VENV TAHOE_DATA TAHOE_ROOT PROBE_SHARDS LINES CAP CAP_DMSO N_TASKS WORKERS MAX_PARALLEL N_HVG HVG_MODE SPLIT_FILE TAHOE_OUT STAGES AFTER; do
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
    meta|keep) ;;
    extract) [[ -n "${id[keep]:-}" ]] && deps=("${id[keep]}") ;;
    genes) [[ -n "${id[extract]:-}" ]] && deps=("${id[extract]}") ;;
    split) [[ -n "${id[keep]:-}" ]] && deps=("${id[keep]}") ;;
    build) for s in genes split; do [[ -n "${id[$s]:-}" ]] && deps+=("${id[$s]}"); done ;;
    *) echo "unknown stage: $stage" >&2; exit 2 ;;
  esac
  [[ -n "$AFTER" ]] && deps+=("$AFTER")
  dep=()
  (( ${#deps[@]} )) && dep=(--dependency="afterok:$(IFS=:; echo "${deps[*]}")")
  extra=(--output="$logs/%x-%j.out")
  [[ "$stage" == extract ]] && extra=(--array="0-$(( N_TASKS - 1 ))%$MAX_PARALLEL" --output="$logs/%x-%A_%a.out")
  id[$stage]=$(submit "${dep[@]}" "${extra[@]}" "slurm/tahoe/$stage.sbatch" "$env_file")
  echo "$stage=${id[$stage]}"
done
echo "env file: $env_file"
