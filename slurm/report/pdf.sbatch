#!/bin/bash
#SBATCH --job-name=report-pdf
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
# Compile the report with tectonic and write page previews (PNG) beside the PDF, under vc_11781/build/.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/report/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/report/preamble.sh" "$@"
missing=$(cd "$REPORT_DIR" && grep -ohE '\\(includegraphics(\[[^]]*\])?|input)\{(fig|tab)/[^}]+\}' main.tex sec/*.tex \
          | sed -E 's/.*\{([^}]+)\}/\1/' | sort -u | while read -r f; do [[ -f "$f" || -f "$f.tex" ]] || echo "$f"; done)
if [[ -n "$missing" ]]; then
  echo "gate: the report refers to files the figs stage has not written; PDF not built:"
  echo "$missing"
  exit 0
fi
cd "$REPORT_DIR"
mkdir -p build/pages
# preprint.cls asks microtype for tracking, which tectonic's XeTeX engine lacks: that error is recoverable
# (microtype switches the feature off), so errors do not halt the run; real errors are listed below.
"$TEX_BIN/tectonic" -Z continue-on-errors --keep-logs --outdir build main.tex
grep -nE '^!' build/main.log | grep -v 'Package microtype Error' | head -20 || true
rm -f build/pages/*.png
"$TEX_BIN/pdftoppm" -r "$REPORT_PAGE_DPI" -png build/main.pdf build/pages/p
"$TEX_BIN/pdfinfo" build/main.pdf | grep -E 'Pages|Page size'
grep -cE 'Overfull|undefined' build/main.log | sed 's/^/log lines with Overfull or undefined: /' || true
grep -E 'LaTeX Warning: (Reference|Citation)|Overfull \\hbox' build/main.log | sort | uniq -c | sort -rn | head -40 || true
ls -l build/main.pdf build/pages
# vc_11781 is a repository of its own, and git does not track files inside a nested repository, so the
# sources that were just compiled and the PDF are mirrored to a directory the main repository tracks.
# Files that the report's .gitignore names (LaTeX by-products, build/) are left out; REPORT_EXPORT="" skips this.
if [[ -n "$REPORT_EXPORT" ]]; then
  mkdir -p "$REPORT_EXPORT"
  tar -C "$REPORT_DIR" --exclude=./.git --exclude=./build -X "$REPORT_DIR/.gitignore" -cf - . | tar -C "$REPORT_EXPORT" -xf -
  cp build/main.pdf "$REPORT_EXPORT/main.pdf"
  echo "mirrored to $REPORT_EXPORT: $(find "$REPORT_EXPORT" -type f | wc -l) files"
fi
