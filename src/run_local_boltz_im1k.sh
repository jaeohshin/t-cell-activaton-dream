#!/bin/bash
set -euo pipefail
mkdir -p /tmp/triton_cache /tmp/torch_cache /tmp/xdg_cache /tmp/boltz_home
export HOME=/tmp/boltz_home
export BOLTZ_CACHE=/tmp/boltz_cache
export TRITON_CACHE_DIR=/tmp/triton_cache
export TORCH_HOME=/tmp/torch_cache
export XDG_CACHE_HOME=/tmp/xdg_cache
cd /data/work/dream/data/immrep25/boltz_pilot1k
exec /data/work/dream/env/boltz/bin/boltz predict yaml \
  --out_dir out \
  --cache /tmp/boltz_cache \
  --model boltz2 \
  --recycling_steps 3 \
  --sampling_steps 200 \
  --diffusion_samples 5 \
  --output_format pdb \
  --write_full_pae \
  --num_workers 2
