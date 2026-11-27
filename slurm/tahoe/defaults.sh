# Configuration for the Tahoe-100M jobs; sourced by submit.sh and preamble.sh.
# Arguments: an env-file path is sourced, VAR=value is exported.

for arg in "$@"; do
  if [[ "$arg" == *=* ]]; then
    export "$arg"
  elif [[ -f "$arg" ]]; then
    set -a
    source "$arg"
    set +a
  else
    echo "defaults.sh: argument is neither VAR=value nor a file: $arg" >&2
    return 2
  fi
done

export REPO="${REPO:-/zfsauton2/home/yixiz/vc_wrf}"
export VENV="${VENV:-$REPO/.venv}"
# Raw Hugging Face download (tahoebio/Tahoe-100M, CC0), sha256-verified per file.
export TAHOE_DATA="${TAHOE_DATA:-/zfsauton/scratch/yixiz/tahoe100m}"
export TAHOE_ROOT="${TAHOE_ROOT:-$REPO/results/tahoe}"
# Expression shards fetched with the metadata, to see how plates / cell lines are laid out across shards.
export PROBE_SHARDS="${PROBE_SHARDS:-0 1694 3387}"
# Subset v1: A549 (the sci-Plex3 panel's line) + four large lines from other tissues
# (colon, pancreas, kidney, glioblastoma). Space-separated cell_name values from cell_line_metadata.
export LINES="${LINES:-A549 SW480 PANC-1 A498 A-172}"
export CAP="${CAP:-500}"            # cells kept per (cell line, drug well)
export CAP_DMSO="${CAP_DMSO:-1000}" # cells kept per (cell line, DMSO well); 2 DMSO wells per plate
# qos_cpu allows 10 submitted jobs per user (array tasks count), so extract is a small array whose
# tasks each run WORKERS shard workers: N_TASKS * WORKERS concurrent downloads.
export N_TASKS="${N_TASKS:-2}"
export WORKERS="${WORKERS:-12}"
export MAX_PARALLEL="${MAX_PARALLEL:-$N_TASKS}"
export N_HVG="${N_HVG:-2000}"
# per_line: HVGs chosen within each cell line (pooled HVGs were dominated by cell-line identity genes).
export HVG_MODE="${HVG_MODE:-per_line}"
export SPLIT_FILE="${SPLIT_FILE:-$REPO/configs/tahoe_split_v1.json}"
export TAHOE_OUT="${TAHOE_OUT:-$TAHOE_DATA/subset_v1}"
export STAGES="${STAGES:-keep extract genes split build}"
export AFTER="${AFTER:-}"
