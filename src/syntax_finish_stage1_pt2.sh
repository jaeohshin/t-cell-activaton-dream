#!/bin/bash
set -euo pipefail
PYTHON=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin/python
echo "=== PT2 OUT COUNT ==="
ls /gpfs/jaeohshin/work/dream/vdjdb_test1858/pt2/out/ | wc -l

"$PYTHON" /gpfs/jaeohshin/work/dream/scripts/extract_pt2_100_features.py \
    --meta-csv /gpfs/jaeohshin/work/dream/vdjdb_test1858/vdjdb_test_1758.csv \
    --out-root /gpfs/jaeohshin/work/dream/vdjdb_test1858/pt2/out \
    --out-csv /gpfs/jaeohshin/work/dream/vdjdb_test1858/pt2/vdjdb_pt2_test1758_features.csv \
    --merge-csv /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/vdjdb_pt2_100_features.csv \
    --merged-out-csv /gpfs/jaeohshin/work/dream/vdjdb_test1858/pt2/vdjdb_pt2_test1858_features.csv \
    --workers 48

ls -lh /gpfs/jaeohshin/work/dream/vdjdb_test1858/pt2/vdjdb_pt2_test1858_features.csv
wc -l /gpfs/jaeohshin/work/dream/vdjdb_test1858/pt2/vdjdb_pt2_test1858_features.csv

