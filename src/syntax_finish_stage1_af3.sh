#!/bin/bash
set -euo pipefail
PYTHON=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin/python
echo "=== AF3 OUT COUNT ==="
ls /gpfs/jaeohshin/work/dream/vdjdb_test1858/out/ | wc -l

# Bump pt2_1758 to 8 GPUs if still pending/running
scontrol update JobId=496026 ArrayTaskThrottle=8 2>/dev/null || true

# Extract AF3 1758 + merge with 100 -> 1858
"$PYTHON" /gpfs/jaeohshin/work/dream/scripts/extract_vdjdb_test1758_af3.py
ls -lh /gpfs/jaeohshin/work/dream/vdjdb_test1858/vdjdb_af3_test1858_mmseqs_features.csv
wc -l /gpfs/jaeohshin/work/dream/vdjdb_test1858/vdjdb_af3_test1858_mmseqs_features.csv

# Clean heavy per-atom confidences.json ONLY if extraction succeeded (>=1850 rows)
ROWS=$(wc -l < /gpfs/jaeohshin/work/dream/vdjdb_test1858/vdjdb_af3_test1858_mmseqs_features.csv)
if [ "$ROWS" -ge 1850 ]; then
    echo "Extraction verified ($ROWS lines); removing heavy per-sample confidences.json (not summary_confidences.json)..."
    find /gpfs/jaeohshin/work/dream/vdjdb_test1858/out/ -name "confidences.json" -delete 2>/dev/null || true
fi

