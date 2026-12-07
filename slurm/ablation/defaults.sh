# Configuration for the ablation and analysis jobs (standard sci-Plex 3 benchmark; tables and figures for the
# report's analysis section); sourced by submit.sh and preamble.sh. Arguments: an env-file path is sourced, VAR=value is exported.
for arg in "$@"; do
  if [[ "$arg" == *=* ]]; then
    export "$arg"
  elif [[ -f "$arg" ]]; then
    set -a; source "$arg"; set +a
  else
    echo "defaults.sh: argument is neither VAR=value nor a file: $arg" >&2
    return 2
  fi
done
export REPO="${REPO:-/zfsauton2/home/yixiz/vc_wrf}"
export VENV="${VENV:-$REPO/.venv}"
export CELLFLOW_VENV="${CELLFLOW_VENV:-/zfsauton/scratch/yixiz/envs/cellflow}"
export FONT_DIR="${FONT_DIR:-/zfsauton/scratch/yixiz/envs/fonts/liberation}"
export STD_FILE="${STD_FILE:-/zfsauton/scratch/yixiz/sciplex3/chemcpa/sciplex_complete_middle_subset.h5ad}"
export STD_SRC="${STD_SRC:-$REPO/results/standard}"          # the main benchmark runs (read only here)
export ABL_ROOT="${ABL_ROOT:-$REPO/results/report/ablation}"  # runs/, preds/, scores/, logs/, tables of the ablation arms
export STD_ROOT="$ABL_ROOT"                                   # what slurm/standard/preamble.sh and the modules call the root
# Ablation arms: configs/ablation/std_<arm>.json, trained as method abl_<arm> with the embedding of Ours.
#   full  Ours, retrained here   base  neither component      emb  embedding only      gvm  grouped velocity matching only
#   l1, l100  loss weight 1 / 100 (Ours 10)               n32, n512  cells per condition group (Ours 128)
export ABL_ARMS="${ABL_ARMS:-full base emb gvm l1 l100 n32 n512}"
export ABL_TEACHER="${ABL_TEACHER:-std_autodec_v2.npz}"       # condition response embedding of Ours (ours_v2)
export ABL_FULL_RUN="${ABL_FULL_RUN:-ours_v2}"                # trained full model reused for the oracle-embedding arm
# Held-out-dose panel (A549, 26 HDAC inhibitors): the study root that holds the arms, and the dose-gain sweeps.
export INTERP_SRC="${INTERP_SRC:-$REPO/results/interp}"
export PANEL="${PANEL:-/zfsauton/scratch/yixiz/sciplex3/processed/a549_hdaci_v1.h5ad}"
export DOSE_ARMS="${DOSE_ARMS:-z70_lr3e4_t z70_lr3e4_mv10 z70_lr3e4_mv1_t z70_lr3e4_mv100_t z70_lr3e4_mv10_t10 z70_lr3e4_mv10_t40 z70_lr3e4_mv10_t78}"
export DOSE_EXISTING="${DOSE_EXISTING:-z70_lr3e4_mv10_t z70_k8_res_lr3e4 base gauss_v1}"   # sweeps already made by slurm/interp
# Convergence of the grouped velocity matching loss: "name:config-stem[:monitor]" (monitor = term recorded at weight 0).
export CONVERGE_ARMS="${CONVERGE_ARMS:-emb_gvm:full noemb_gvm:gvm emb_monitor:emb:monitor noemb_monitor:base:monitor}"
# The same on the held-out-dose panel: "name:variant[:monitor]" (configs/interp/cellflow_<variant>.json).
export CONVERGE_PANEL_ARMS="${CONVERGE_PANEL_ARMS:-emb_gvm:z70_lr3e4_mv10_t noemb_gvm:z70_lr3e4_mv10 emb_monitor:z70_lr3e4_t:monitor noemb_monitor:z70_k8_res_lr3e4:monitor}"
export SEEDS="${SEEDS:-0 1 2}"
export SPLITS="${SPLITS:-test ood val}"
export CAL_GAMMA="${CAL_GAMMA:-0.75}"                         # zero-rate blend of the main runs (chosen there on val)
export CAL_PARALLEL="${CAL_PARALLEL:-3}"                      # arms calibrated at once inside the one CPU job
export STAGES="${STAGES:-fit oracle cal score sim collect}"
export AFTER="${AFTER:-}"
export GPU_FLAGS="${GPU_FLAGS:---partition=legacy --gres=gpu:rtx_2080_ti:1}"   # the CellFlow env fails on V100
