#!/bin/bash
#SBATCH --job-name=slides-deck
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
# Build the .pptx from saved tables and the slide figures, check the package, and draw the layout preview.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/slides/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/slides/preamble.sh" "$@"

# Gate: the figures stage must have written every figure (a missing one means it never ran).
for f in dose_gain_baselines dose_case_baselines dose_gain_ours dose_case_ours embedding_heldout gvm_schematic; do
  if [[ ! -f "$SLIDES_ROOT/fig/$f.png" ]]; then
    echo "gate: $SLIDES_ROOT/fig/$f.png is missing (figs stage not run?); deck not built"
    exit 0
  fi
done
if [[ ! -f "$STD_ROOT/scores/test.jsonl" ]]; then
  echo "note: $STD_ROOT/scores/test.jsonl missing; the standard-benchmark slide will say 'pending'"
fi

deck="$SLIDES_ROOT/$DECK_NAME"
python -m sciplex_slides.deck --out "$deck" --fig "$SLIDES_ROOT/fig" --std-root "$STD_ROOT"
python -m sciplex_slides.preview "$deck" --out "$SLIDES_ROOT/preview"
if [[ -f "$PPTX_VALIDATE" ]]; then
  python "$PPTX_VALIDATE" "$deck" || echo "validate: FAILED (see above)"
else
  echo "validate: $PPTX_VALIDATE not found; package check skipped"
fi
