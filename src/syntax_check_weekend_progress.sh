#!/bin/bash
squeue -u jaeohshin -o "%.12i %.10j %.4t %.8M %.10R %.20E"
echo "=== AF3 test1758 completed ==="
ls /gpfs/jaeohshin/work/dream/vdjdb_test1858/out/ 2>/dev/null | wc -l
echo "=== PT2 test1758 completed ==="
ls /gpfs/jaeohshin/work/dream/vdjdb_test1858/pt2/out/ 2>/dev/null | wc -l
tail -n 6 /gpfs/jaeohshin/work/dream/vdjdb_test1858/pt2/logs/pt2_*.err 2>/dev/null | tail -n 20 || true
tail -n 6 /gpfs/jaeohshin/work/dream/vdjdb_test1858/logs/af3_*.err 2>/dev/null | tail -n 15 || true
