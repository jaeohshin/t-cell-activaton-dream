#!/bin/bash
# Stage 3 launcher (docs/08 section 8.8). Run from the local box.
#
# All three engines run on syntax, sharing one queue on GPFS, because an
# atomic-mkdir queue cannot span two filesystems: a local worker cannot claim a
# chunk on GPFS. Boltz-2 is no longer the critical path now that it has cluster
# GPUs (byte-identical 2.2.1 package at /gpfs/jaeohshin/work/dream/boltz_wheel,
# cross-checked against the local 4090 in job 497762). The local 4090 is held as
# the spare for reruns and for anything the cluster refuses.
#
# Eight workers, split by what each engine gains from a fast GPU:
#   3 AF3-preferring   on fast partitions only  (AF3 is 2.9x faster on H100)
#   3 PT2-preferring   on every partition       (PT2 gains only 1.09x)
#   2 Boltz-preferring on fast partitions only
# The split is a starting bias, not a partition of the work: when one engine's
# queue empties its workers fall back to the next engine in their ENGINES order,
# which is set so a worker on a slow GPU reaches AF3 last.
#
# Usage: bash src/launch_stage3.sh [--dry-run]
set -euo pipefail
DRY=${1:-}
L=/data/work/dream/data/immrep25/stage3
S=/gpfs/jaeohshin/work/dream/immrep25_full10k/stage3
R=syntax-jaeohshin
FAST=h100,h200,a100,a100_pcie
ALL=h100,h200,a100,a100_pcie,a40,a10

run() { if [ "$DRY" = "--dry-run" ]; then echo "DRY: $*"; else ssh -o BatchMode=yes "$R" "$*"; fi; }
local_run() { if [ "$DRY" = "--dry-run" ]; then echo "DRY: $*"; else eval "$@"; fi; }

echo "=== 1. push the Boltz queue, MSAs and the row table to GPFS ==="
local_run "rsync -a --info=stats1 '$L/' '$R:$S/'"
local_run "rsync -a /data/work/dream/src/stage3_worker.sbatch /data/work/dream/src/m43_stitch_stage3.py '$R:$S/'"

echo "=== 2. build the AF3 and Protenix queues on syntax ==="
run "~/miniforge3/envs/boltz/bin/python $S/m43_stitch_stage3.py"

echo "=== 3. queue sizes ==="
run "for e in af3 pt2 boltz; do printf '%s: ' \$e; ls $S/queue/\$e 2>/dev/null | grep -c '^chunk_'; done"

echo "=== 4. AF3 pool: 3 workers, fast partitions ==="
run "cd $S && sbatch --partition=$FAST --array=0-2%3 --job-name=s3_af3 \
     --export=ALL,PREFER=af3,ENGINES='af3 boltz pt2' $S/stage3_worker.sbatch"

echo "=== 5. Protenix pool: 3 workers, every partition ==="
run "cd $S && sbatch --partition=$ALL --array=3-5%3 --job-name=s3_pt2 \
     --export=ALL,PREFER=pt2,ENGINES='pt2 boltz af3' $S/stage3_worker.sbatch"

echo "=== 6. Boltz-2 pool: 2 workers, fast partitions ==="
run "cd $S && sbatch --partition=$FAST --array=6-7%2 --job-name=s3_boltz \
     --export=ALL,PREFER=boltz,ENGINES='boltz af3 pt2' $S/stage3_worker.sbatch"

echo
echo "watch with: python3 -I src/m44_stage3_status.py --root $S --remote"
echo "the local 4090 is NOT launched; it is the spare."
