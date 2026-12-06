# Configuration for the report jobs; sourced by submit.sh and preamble.sh.
# Arguments: an env-file path is sourced, VAR=value is exported.
# NOTE: rebuilt on 2026-12-06 from the submission env file 20261206-152431-hsMt.env after the ablation session
# overwrote the original by mistake; values match that env file, comments and the REPORT_STAGES default may not.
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
export REPORT_DIR="${REPORT_DIR:-$REPO/vc_11781}"            # the LaTeX report (main.tex, sec/, fig/, tab/, build/)
export REPORT_ROOT="${REPORT_ROOT:-$REPO/results/report}"    # logs/ and submissions/
export REPORT_EXPORT="${REPORT_EXPORT-$REPO/report}"          # tracked mirror of the report sources and PDF; "" skips it
export REPORT_DATA="${REPORT_DATA:-$REPO/results/poster/data}"   # saved arrays shared with the poster
export REPORT_STAGES="${REPORT_STAGES:-figs}"                # "figs pdf" also compiles the report
export REPORT_ONLY="${REPORT_ONLY:-}"                        # space-separated figure names; empty = all
export REPORT_STD_OURS="${REPORT_STD_OURS:-ours_v2_cal_cv}"
export REPORT_STD_OURS_RAW="${REPORT_STD_OURS_RAW:-ours_v2}"
export REPORT_TAHOE_OURS="${REPORT_TAHOE_OURS:-ours_v2s_cal_cv}"
export REPORT_TAHOE_OURS_RAW="${REPORT_TAHOE_OURS_RAW:-ours_v2s}"
export REPORT_TAHOE_DOLORIS="${REPORT_TAHOE_DOLORIS:-doloris_bestval_cal_cv}"
export TEX_BIN="${TEX_BIN:-/zfsauton/scratch/yixiz/envs/tex/bin}"   # tectonic, pdftoppm, pdfinfo
export REPORT_PAGE_DPI="${REPORT_PAGE_DPI:-80}"
