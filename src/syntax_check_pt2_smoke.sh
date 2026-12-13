#!/bin/bash
squeue -u jaeohshin -o "%.10i %.12j %.6t %.8M %.10R %.20E"
ls -la /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/logs/
tail -n 30 /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/logs/smoke.*.out /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/logs/smoke.*.err 2>/dev/null || true
find /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/smoke_out -maxdepth 4 2>/dev/null | head -n 40

