#!/bin/bash
# Stage 3 launcher (docs/08 section 8.8). Run from the local box.
#
# Splits the eight cluster GPUs by what the measurement says each engine gains
# from a fast GPU (see the header of src/stage3_worker.sbatch):
#   5 AF3-preferring workers on fast partitions only  (AF3 is 2.9x faster there)
#   3 PT2-preferring workers on every partition       (PT2 gains only 1.09x)
# Both pools share one queue, so when one engine's queue empties its workers
# switch to the other engine instead of idling.
#
# Usage: bash src/launch_stage3.sh [--dry-run]
set -euo pipefail
DRY=${1:-}
S=/gpfs/jaeohshin/work/dream/immrep25_full10k/stage3
R=syntax-jaeohshin

run() { if [ "$DRY" = "--dry-run" ]; then echo "DRY: $*"; else ssh -o BatchMode=yes "$R" "$*"; fi; }

echo "=== 1. check the queues exist on syntax ==="
run "for e in af3 pt2; do printf '%s: ' \$e; ls $S/queue/\$e | grep -c '^chunk_' ; done"

echo "=== 2. AF3 pool: 5 workers, fast partitions only ==="
run "cd $S && sbatch --partition=h100,h200,a100,a100_pcie --array=0-4%5 \
     --export=ALL,PREFER=af3 --job-name=s3_af3 $S/stage3_worker.sbatch"

echo "=== 3. PT2 pool: 3 workers, every partition ==="
run "cd $S && sbatch --partition=h100,h200,a100,a100_pcie,a40,a10 --array=5-7%3 \
     --export=ALL,PREFER=pt2 --job-name=s3_pt2 $S/stage3_worker.sbatch"

echo "=== 4. local Boltz-2 worker (1 RTX 4090, the critical path) ==="
if [ "$DRY" = "--dry-run" ]; then
  echo "DRY: nohup bash src/run_local_boltz_stage3.sh > runs/boltz_stage3.log 2>&1 &"
else
  mkdir -p /data/work/dream/runs
  cd /data/work/dream
  nohup bash src/run_local_boltz_stage3.sh > runs/boltz_stage3.log 2>&1 &
  echo "boltz pid $!"
fi

echo
echo "watch with: python3 -I src/m44_stage3_status.py --all"
