#!/bin/bash
scontrol update JobId=496026 ArrayTaskThrottle=7
sleep 2
squeue -u jaeohshin -o "%.12i %.10j %.4t %.8M %.10R %.20E"
echo "=== CHECK IMMREP25 PILOT1K ON SYNTAX ==="
ls -la /gpfs/jaeohshin/work/dream/immrep25_af3/pilot1k/ 2>/dev/null | head -n 30 || true

