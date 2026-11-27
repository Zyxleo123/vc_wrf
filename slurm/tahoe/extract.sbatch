#!/bin/bash
#SBATCH --job-name=tahoe-extract
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=12:00:00
# One array task runs WORKERS shard workers; worker w of task t takes shards (t*WORKERS + w) + k*N_TASKS*WORKERS
# -> TAHOE_OUT/cells/. Resumable: shards already written are skipped, so resubmitting finishes the rest.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/vc_wrf}"
[[ -f "$REPO_DIR/slurm/tahoe/preamble.sh" ]] || REPO_DIR=/zfsauton2/home/yixiz/vc_wrf
source "$REPO_DIR/slurm/tahoe/preamble.sh" "$@"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

t="${SLURM_ARRAY_TASK_ID:?array job}"
pids=()
for (( w = 0; w < WORKERS; w++ )); do
  python -m sciplex_tahoe.extract extract --root "$TAHOE_DATA" --out "$TAHOE_OUT" \
    --task $(( t * WORKERS + w )) --n-tasks $(( N_TASKS * WORKERS )) > >(sed -u "s/^/[w$w] /") 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "== extracted shards so far: $(ls "$TAHOE_OUT/cells" | grep -c '\.parquet$') / 3388"
exit "$fail"
