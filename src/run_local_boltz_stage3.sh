#!/bin/bash
# Stage 3 Boltz-2 worker, same queue protocol as the cluster workers.
#
# Written as a queue worker and not a single `boltz predict` over all 7,900 so
# that (a) a crash loses one 100-row chunk and not the run, (b) progress is
# readable per chunk, and (c) if Boltz is ever installed on syntax, more workers
# can be pointed at the same queue with no change here. The local box has ONE
# RTX 4090, so a single worker is all it can host: 7,900 x 19.5 s = 43 h, which
# is the critical path of stage 3.
#
# Usage: nohup bash src/run_local_boltz_stage3.sh > runs/boltz_stage3.log 2>&1 &
set -uo pipefail

S=/data/work/dream/data/immrep25/stage3
NODE=$(hostname -s)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)

mkdir -p /tmp/triton_cache /tmp/torch_cache /tmp/xdg_cache /tmp/boltz_home
export HOME=/tmp/boltz_home
export BOLTZ_CACHE=/tmp/boltz_cache
export TRITON_CACHE_DIR=/tmp/triton_cache
export TORCH_HOME=/tmp/torch_cache
export XDG_CACHE_HOME=/tmp/xdg_cache

echo "BOLTZ_WORKER NODE=$NODE GPU=$GPU START=$(date -Is)"
cd "$S"

claim() {
  local c n
  for c in "$S/queue/boltz"/chunk_*; do
    [ -d "$c" ] || continue
    n=$(basename "$c")
    if mkdir "$S/claims/boltz/$n" 2>/dev/null; then
      printf '%s %s %s\n' "$NODE" "$GPU" "$(date -Is)" > "$S/claims/boltz/$n/start"
      echo "$n"; return 0
    fi
  done
  return 1
}

NDONE=0; NFAIL=0
while true; do
  CH=$(claim) || break
  [ -z "${CH:-}" ] && break
  T0=$(date +%s)
  echo "CLAIM engine=boltz chunk=$CH at=$(date -Is)"
  /data/work/dream/env/boltz/bin/boltz predict "queue/boltz/$CH" \
    --out_dir out \
    --cache /tmp/boltz_cache \
    --model boltz2 \
    --recycling_steps 3 \
    --sampling_steps 200 \
    --diffusion_samples 5 \
    --output_format pdb \
    --write_full_pae \
    --num_workers 2
  RC=$?
  EL=$(( $(date +%s) - T0 ))
  if [ "$RC" -eq 0 ]; then
    printf '%s %s %s %s\n' "$NODE" "$GPU" "$EL" "$(date -Is)" > "$S/claims/boltz/$CH/done"
    NDONE=$((NDONE+1)); echo "DONE engine=boltz chunk=$CH elapsed=${EL}s"
  else
    printf '%s %s rc=%s %s\n' "$NODE" "$GPU" "$RC" "$(date -Is)" > "$S/claims/boltz/$CH/failed"
    NFAIL=$((NFAIL+1)); echo "FAIL engine=boltz chunk=$CH rc=$RC elapsed=${EL}s"
  fi
done
echo "BOLTZ_WORKER EXIT chunks_done=$NDONE chunks_failed=$NFAIL at=$(date -Is)"
