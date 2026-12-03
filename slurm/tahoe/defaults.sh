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

# --- benchmark on the subset (the standard pipeline, sciplex_standard, run on a chemCPA-layout file) ---
export CELLFLOW_VENV="${CELLFLOW_VENV:-/zfsauton/scratch/yixiz/envs/cellflow}"
export UNIMOL_VENV="${UNIMOL_VENV:-/zfsauton/scratch/yixiz/envs/unimol}"
export UNIMOL_WEIGHTS="${UNIMOL_WEIGHTS:-/zfsauton/scratch/yixiz/envs/unimol_weights}"
export BENCH_FILE="${BENCH_FILE:-$TAHOE_OUT/tahoe_bench.h5ad}"
export BENCH_ROOT="${BENCH_ROOT:-$TAHOE_ROOT/bench}"
export STD_SPLIT_FILE="${STD_SPLIT_FILE:-$REPO/configs/tahoe_bench_split_v1.json}"
export STD_SPEC_DIR="${STD_SPEC_DIR:-$BENCH_ROOT/spec}"
export SEEDS="${SEEDS:-0 1 2}"
export FIT_GROUPS="${FIT_GROUPS:-0,1,2}"   # DOLORIS seeds per GPU job (debug QoS: 2 submitted jobs per user)
# Ours arms: tag:teacher-representation. Structure only: with annotations allowed ("all") the teacher still
# chose a structure view (structure3; target / MOA scored worse), so an annotation arm would be identical.
export ARMS="${ARMS:-ours_v2s:structure}"
export BENCH_SPLITS="${BENCH_SPLITS:-val test ood}"
export REPORT_REF="${REPORT_REF:-ours_v2s_cal_cv}"   # paired-table reference in report.md; empty = first arm in $ARMS
export CAL_METHOD="${CAL_METHOD:-}"   # method the calibrate stage corrects; empty = first arm in $ARMS
export CENTRE_BETA="${CENTRE_BETA:-1}"   # centring scale in calibrate: 1 = full source-draw deviation, or "fit" (on val)
export SPB_METHODS="${SPB_METHODS:-ours_v2s ours_v2s_cal_cv doloris_bestval doloris_bestval_cal_cv chemcpa cellflow vehicle trainmean}"   # scored in scPerturBench metrics
export GPU_FLAGS="${GPU_FLAGS:-}"
export AFTER="${AFTER:-}"
