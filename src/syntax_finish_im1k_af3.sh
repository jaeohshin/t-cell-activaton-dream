#!/bin/bash
set -euo pipefail
PYTHON=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin/python
echo "=== AF3 IM1K OUT COUNT ==="
ls /gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/af3_out/ | wc -l

"$PYTHON" /gpfs/jaeohshin/work/dream/scripts/extract_af3_cohort_features.py \
    --meta-csv /gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/immrep25_pilot1k.csv \
    --out-dir /gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/af3_out \
    --out-csv /gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/immrep25_af3_mmseqs_pilot1k_features.csv \
    --id-col pair_id \
    --workers 48

ROWS=$(wc -l < /gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/immrep25_af3_mmseqs_pilot1k_features.csv)
if [ "$ROWS" -ge 1000 ]; then
    echo "Verified $ROWS lines; removing heavy per-sample confidences.json in im1k af3_out..."
    find /gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/af3_out/ -name "confidences.json" -delete 2>/dev/null || true
fi

