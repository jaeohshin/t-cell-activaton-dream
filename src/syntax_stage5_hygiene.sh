#!/bin/bash
echo "=== Active Slurm Queue ==="
squeue -u jaeohshin
echo "=== Remaining heavy AF3 confidences.json check ==="
find /gpfs/jaeohshin/work/dream/vdjdb_test1858/out /gpfs/jaeohshin/work/dream/vdjdb_train3139/af3_out /gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/af3_out -name "confidences.json" 2>/dev/null | wc -l
echo "=== Disk usage summary on syntax ==="
du -sh /gpfs/jaeohshin/work/dream/* 2>/dev/null || true

