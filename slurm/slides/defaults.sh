# Configuration for the slide jobs; sourced by submit.sh and preamble.sh.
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
# python-pptx, lxml, defusedxml, PyMuPDF (installed with --no-deps; the venv has none of them).
export PPTX_SITE="${PPTX_SITE:-/zfsauton/scratch/yixiz/envs/pptx_site}"
# Liberation Sans: Arial's metrics, for figures and the layout preview.
export FONT_DIR="${FONT_DIR:-/zfsauton/scratch/yixiz/envs/fonts/liberation}"
# The pptx skill's package checker (schema, relationships, content types, charts).
export PPTX_VALIDATE="${PPTX_VALIDATE:-/zfsauton2/home/yixiz/.claude/skills/synced/24a757a1-bd17-4bd7-9e24-d976ab3b3936_c1de6952-5e58-4e2e-916b-6aea0de9e97a/pptx/scripts/office/validate.py}"
export SLIDES_ROOT="${SLIDES_ROOT:-$REPO/results/slides}"
export DECK_NAME="${DECK_NAME:-hdac_dose_slides.pptx}"
export STD_ROOT="${STD_ROOT:-$REPO/results/standard}"
export STAGES="${STAGES:-figs deck}"
# Job ids the deck waits for with afterany (e.g. the standard benchmark's report job); the deck gates on
# the scores itself, so a failed upstream job leaves a "pending" slide instead of a stranded deck job.
export AFTER_ANY="${AFTER_ANY:-}"
