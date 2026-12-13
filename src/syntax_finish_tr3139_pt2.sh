#!/bin/bash
set -euo pipefail
PYTHON=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin/python
echo "=== PT2 TR3139 OUT COUNT ==="
ls /gpfs/jaeohshin/work/dream/vdjdb_train3139/pt2_out/ | wc -l

# Bump af3_tr3139 up to 8 GPUs now that PT2 Train 3K is done
scontrol update JobId=496096 ArrayTaskThrottle=8 2>/dev/null || true

"$PYTHON" /gpfs/jaeohshin/work/dream/scripts/extract_pt2_100_features.py \
    --meta-csv /gpfs/jaeohshin/work/dream/vdjdb_train3139/vdjdb_train_3139.csv \
    --out-root /gpfs/jaeohshin/work/dream/vdjdb_train3139/pt2_out \
    --out-csv /gpfs/jaeohshin/work/dream/vdjdb_train3139/vdjdb_pt2_train3139_features.csv \
    --workers 48

ls -lh /gpfs/jaeohshin/work/dream/vdjdb_train3139/vdjdb_pt2_train3139_features.csv
wc -l /gpfs/jaeohshin/work/dream/vdjdb_train3139/vdjdb_pt2_train3139_features.csv

