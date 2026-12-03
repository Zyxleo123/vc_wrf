#!/bin/bash
# Submit the Tahoe-100M jobs; this script only calls sbatch.
#
#   meta (CPU)                       download metadata + probe shards, profile the design -> results/tahoe/profile/
#   keep (CPU)                       keep-list of cells (per-condition cap) + shard listing
#   extract (CPU array)  after keep  stream all 3,388 shards, keep listed cells, delete each shard
#   genes (CPU)      after extract   highly variable genes over kept cells
#   split (CPU)      after keep      frozen split (unseen drugs + held-out 0.5 uM) -> $SPLIT_FILE
#   build (CPU)      after genes, split   $TAHOE_OUT/tahoe_subset.h5ad (with obs["split"])
# benchmark (the standard pipeline on the subset in chemCPA layout):
#   prep (CPU)                         capped chemCPA-layout file, standard split, plate-effect check
#   spec (CPU)       after prep        PCA + MMD bandwidths, drug SMILES
#   embed (CPU)      after spec        Uni-Mol embeddings
#   teacher2 (CPU)   after embed       condition response embedding v2 per arm in $ARMS
#   ours (GPU array: arm)    after teacher2   train + generate, all $SEEDS per arm
#   doloris (GPU array: seed group) after embed   train + generate
#   chemcpa (GPU array: seed)  after spec, embed   chemCPA baseline (Gaussian decoder, Uni-Mol drugs) -> preds/chemcpa
#   cellflow (GPU array: seed) after spec, embed   plain CellFlow (no response embedding / velocity matching) -> preds/cellflow
#   trainmean (CPU)                  trainMean reference cells -> preds/trainmean (scPerturBench baseline)
#   score (CPU array: split) after ours, doloris, chemcpa, cellflow, calibrate, trainmean
#   calibrate (CPU)  after ours        gamma swept and chosen on val, then <$CAL_METHOD>_cal_cv cells for every split
#   spb (CPU)       after score     scPerturBench / StateXDiff metrics per method in $SPB_METHODS
#   spb_report (CPU) after spb         $BENCH_ROOT/scperturbench.md (with StateXDiff's Table 1 normalised to baseControl)
#   report (CPU)     after score       $BENCH_ROOT/report.md from the saved scores; run alone to redraw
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
for name in REPO VENV TAHOE_DATA TAHOE_ROOT PROBE_SHARDS LINES CAP CAP_DMSO N_TASKS WORKERS MAX_PARALLEL N_HVG HVG_MODE SPLIT_FILE TAHOE_OUT STAGES AFTER \
            CELLFLOW_VENV UNIMOL_VENV UNIMOL_WEIGHTS BENCH_FILE BENCH_ROOT STD_SPLIT_FILE STD_SPEC_DIR SEEDS FIT_GROUPS ARMS BENCH_SPLITS SPB_METHODS REPORT_REF CAL_METHOD CENTRE_BETA; do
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
    meta|keep|trainmean) ;;
    extract) [[ -n "${id[keep]:-}" ]] && deps=("${id[keep]}") ;;
    genes) [[ -n "${id[extract]:-}" ]] && deps=("${id[extract]}") ;;
    split) [[ -n "${id[keep]:-}" ]] && deps=("${id[keep]}") ;;
    build) for s in genes split; do [[ -n "${id[$s]:-}" ]] && deps+=("${id[$s]}"); done ;;
    prep) [[ -n "${id[build]:-}" ]] && deps=("${id[build]}") ;;
    spec) [[ -n "${id[prep]:-}" ]] && deps=("${id[prep]}") ;;
    embed) [[ -n "${id[spec]:-}" ]] && deps=("${id[spec]}") ;;
    teacher2) [[ -n "${id[embed]:-}" ]] && deps=("${id[embed]}") ;;
    ours) for s in teacher2 spec; do [[ -n "${id[$s]:-}" ]] && deps+=("${id[$s]}"); done ;;
    doloris) [[ -n "${id[embed]:-}" ]] && deps=("${id[embed]}") ;;
    chemcpa|cellflow) for s in spec embed; do [[ -n "${id[$s]:-}" ]] && deps+=("${id[$s]}"); done ;;
    calibrate) [[ -n "${id[ours]:-}" ]] && deps=("${id[ours]}") ;;
    score) for s in ours doloris chemcpa cellflow calibrate trainmean; do [[ -n "${id[$s]:-}" ]] && deps+=("${id[$s]}"); done ;;
    report) [[ -n "${id[score]:-}" ]] && deps=("${id[score]}") ;;
    spb) [[ -n "${id[score]:-}" ]] && deps=("${id[score]}") ;;
    spb_report) [[ -n "${id[spb]:-}" ]] && deps=("${id[spb]}") ;;
    *) echo "unknown stage: $stage" >&2; exit 2 ;;
  esac
  [[ -n "$AFTER" ]] && deps+=("$AFTER")
  dep=()
  (( ${#deps[@]} )) && dep=(--dependency="afterok:$(IFS=:; echo "${deps[*]}")")
  extra=(--output="$logs/%x-%j.out")
  read -ra arms <<<"$ARMS"; read -ra groups <<<"$FIT_GROUPS"; read -ra bsplits <<<"$BENCH_SPLITS"
  case "$stage" in
    extract) extra=(--array="0-$(( N_TASKS - 1 ))%$MAX_PARALLEL" --output="$logs/%x-%A_%a.out") ;;
    ours) extra=(--array="0-$(( ${#arms[@]} - 1 ))" --output="$logs/%x-%A_%a.out") ;;
    doloris) extra=(--array="0-$(( ${#groups[@]} - 1 ))" --output="$logs/%x-%A_%a.out") ;;
    chemcpa|cellflow) read -ra seeds <<<"$SEEDS"; extra=(--array="0-$(( ${#seeds[@]} - 1 ))" --output="$logs/%x-%A_%a.out") ;;
    score) extra=(--array="0-$(( ${#bsplits[@]} - 1 ))" --output="$logs/%x-%A_%a.out") ;;
  esac
  [[ -n "$GPU_FLAGS" && ( "$stage" == ours || "$stage" == doloris ) ]] && extra+=($GPU_FLAGS)
  id[$stage]=$(submit "${dep[@]}" "${extra[@]}" "slurm/tahoe/$stage.sbatch" "$env_file")
  echo "$stage=${id[$stage]}"
done
echo "env file: $env_file"
