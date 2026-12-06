# Shared preamble for the ablation jobs: ablation defaults, then the standard-benchmark preamble (venv, host,
# request, GPU, array_item). Sourced with the job's arguments; the job body sets -euo pipefail.
source "$(dirname "${BASH_SOURCE[0]}")/defaults.sh" "$@"
source "$REPO/slurm/standard/preamble.sh" "$@"
export STD_ROOT="$ABL_ROOT"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
echo "== ablation config: ABL_ROOT=$ABL_ROOT ABL_ARMS='$ABL_ARMS' ABL_TEACHER=$ABL_TEACHER SEEDS='$SEEDS' CAL_GAMMA=$CAL_GAMMA STAGES='$STAGES'"
