# Shared preamble for the report jobs: configuration, venv, import path, and where the job ran.
# Sourced with the job's arguments; the job body sets -euo pipefail.
# NOTE: rebuilt on 2026-12-06 (see defaults.sh); the echoed lines match the log of job 144666.
source "$(dirname "${BASH_SOURCE[0]}")/defaults.sh" "$@"
export THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-2}}"
export OMP_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
cd "$REPO"
source "$VENV/bin/activate"
if [[ "$(command -v python)" != "$VENV/bin/python" ]]; then
  echo "preamble: $VENV/bin/python is not the active python" >&2
  return 1
fi
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
echo "== $(date -Is) host=$(hostname) job=${SLURM_JOB_ID:-none} name=${SLURM_JOB_NAME:-}"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  echo "== request: $(scontrol show job -o "$SLURM_JOB_ID" | tr ' ' '\n' | grep -E '^(Partition|NodeList|NumCPUs|MinMemoryNode|TimeLimit|ReqTRES)=' | tr '\n' ' ')"
fi
nvidia-smi -L 2>/dev/null || echo "== no GPU visible (CPU job)"
echo "== config: REPORT_DIR=$REPORT_DIR REPORT_DATA=$REPORT_DATA REPORT_ONLY='$REPORT_ONLY' STD=$REPORT_STD_OURS TAHOE=$REPORT_TAHOE_OURS vs $REPORT_TAHOE_DOLORIS"
echo "== code: $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD) + $(git status --porcelain | wc -l) uncommitted paths; python $(python -c 'import sys; print(sys.version.split()[0])')"
