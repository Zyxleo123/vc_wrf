#!/bin/bash
#SBATCH --job-name=tahoe-meta
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
# Download Tahoe-100M's metadata (~2.4 GB) and a few expression shards, then profile the design.
# Resumable: verified files are skipped on resubmission.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/tahoe/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/tahoe/preamble.sh" "$@"

read -ra shards <<<"$PROBE_SHARDS"
python -m sciplex_tahoe.meta download --root "$TAHOE_DATA" --shards "${shards[@]}"
python -m sciplex_tahoe.meta profile --root "$TAHOE_DATA" --out "$TAHOE_ROOT/profile" \
  --sciplex-smiles "$REPO/results/standard/smiles.csv"
