#!/bin/bash
set -euo pipefail
PYTHON=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin/python
echo "=== AF3 TR3139 OUT COUNT ==="
ls /gpfs/jaeohshin/work/dream/vdjdb_train3139/af3_out/ | wc -l

"$PYTHON" /gpfs/jaeohshin/work/dream/scripts/extract_af3_cohort_features.py \
    --meta-csv /gpfs/jaeohshin/work/dream/vdjdb_train3139/vdjdb_train_3139.csv \
    --out-dir /gpfs/jaeohshin/work/dream/vdjdb_train3139/af3_out \
    --out-csv /gpfs/jaeohshin/work/dream/vdjdb_train3139/vdjdb_af3_mmseqs_train3139_features.csv \
    --id-col complex_id \
    --workers 48

# Raw confidence JSON files are retained for validation and reproducibility.
