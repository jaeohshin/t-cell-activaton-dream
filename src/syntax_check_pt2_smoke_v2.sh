#!/bin/bash
squeue -u jaeohshin -o "%.10i %.12j %.6t %.8M %.10R %.20E"
tail -n 25 /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/logs/smoke_v2.*.out /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/logs/smoke_v2.*.err 2>/dev/null || true
find /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/smoke_out_v2 -maxdepth 5 2>/dev/null | head -n 40

