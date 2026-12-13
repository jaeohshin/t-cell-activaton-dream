#!/bin/bash
squeue -u jaeohshin -o "%.12i %.11j %.4t %.8M %.10R %.40E"
echo "=== AF3 IM1K count ==="
ls /gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/af3_out/ 2>/dev/null | wc -l
echo "=== PT2 TR3139 count ==="
ls /gpfs/jaeohshin/work/dream/vdjdb_train3139/pt2_out/ 2>/dev/null | wc -l
echo "=== AF3 TR3139 count ==="
ls /gpfs/jaeohshin/work/dream/vdjdb_train3139/af3_out/ 2>/dev/null | wc -l
echo "=== Tail active jobs ==="
tail -n 3 /gpfs/jaeohshin/work/dream/vdjdb_train3139/logs/pt2_*.err 2>/dev/null | tail -n 12 || true
tail -n 3 /gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/logs/af3_*.err 2>/dev/null | tail -n 10 || true
tail -n 3 /gpfs/jaeohshin/work/dream/vdjdb_train3139/logs/af3_*.err 2>/dev/null | tail -n 10 || true
