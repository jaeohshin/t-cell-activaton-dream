#!/bin/bash
squeue -u jaeohshin -o "%.10i %.12j %.6t %.8M %.10R %.20E"
cat /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/logs/pycheck.*.out 2>/dev/null || true
ls -la /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/logs/

