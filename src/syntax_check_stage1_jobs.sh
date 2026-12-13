#!/bin/bash
squeue -u jaeohshin -o "%.12i %.10j %.4t %.8M %.10R %.20E"
echo "=== AF3 count ==="
ls /gpfs/jaeohshin/work/dream/vdjdb_test1858/out/ | wc -l
echo "=== PT2 count ==="
ls /gpfs/jaeohshin/work/dream/vdjdb_test1858/pt2/out/ | wc -l
echo "=== sacct 496026 failed/non-completed ==="
sacct -j 496026 --format=JobID,JobName%12,State%12,ExitCode,Elapsed -n | grep -v "COMPLETED" || true
echo "=== Tail af3_mopup ==="
tail -n 6 /gpfs/jaeohshin/work/dream/vdjdb_test1858/logs/af3_mopup_496075.err 2>/dev/null || true
echo "=== Tail pt2 16 & 17 ==="
tail -n 4 /gpfs/jaeohshin/work/dream/vdjdb_test1858/pt2/logs/pt2_496026_16.err 2>/dev/null || true
tail -n 4 /gpfs/jaeohshin/work/dream/vdjdb_test1858/pt2/logs/pt2_496026_17.err 2>/dev/null || true

