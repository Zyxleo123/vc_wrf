# Configuration for the poster jobs; sourced by submit.sh and preamble.sh.
# Arguments: an env-file path is sourced, VAR=value is exported.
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
export FONT_DIR="${FONT_DIR:-/zfsauton/scratch/yixiz/envs/fonts/liberation}"   # Liberation Sans (Arial metrics)
export POSTER_ROOT="${POSTER_ROOT:-$REPO/results/poster}"
export POSTER_STAGES="${POSTER_STAGES:-figs}"                 # "mean figs" also rebuilds mean_check.npz
export POSTER_ONLY="${POSTER_ONLY:-}"                      # space-separated figure names; empty = all
export POSTER_STD_OURS="${POSTER_STD_OURS:-ours_v2_cal_cv}" # sci-Plex 3 benchmark arm (ours_v2s_cal_cv = structure only)
export POSTER_TAHOE_OURS="${POSTER_TAHOE_OURS:-ours_v2s_cal_cv}"
export POSTER_TAHOE_DOLORIS="${POSTER_TAHOE_DOLORIS:-doloris_bestval_cal_cv}"
export POSTER_TAHOE_TRAINMEAN="${POSTER_TAHOE_TRAINMEAN:-trainmean}"   # grey reference on 08/09 (drawn if scored)
export POSTER_TAHOE_H_DOSE="${POSTER_TAHOE_H_DOSE:-4.2}"   # figure height (in) of 08 Tahoe held-out dose
export POSTER_TAHOE_H_DRUG="${POSTER_TAHOE_H_DRUG:-5.3}"   # figure height (in) of 09 Tahoe unseen drugs
