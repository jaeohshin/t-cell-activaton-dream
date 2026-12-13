#!/bin/bash
set -euo pipefail
PYTHON=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin/python
echo "=== PT2 IM1K OUT COUNT ==="
ls /gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/pt2_out/ | wc -l

"$PYTHON" /gpfs/jaeohshin/work/dream/scripts/extract_pt2_100_features.py \
    --meta-csv /gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/immrep25_pilot1k.csv \
    --out-root /gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/pt2_out \
    --out-csv /gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/immrep25_pt2_pilot1k_features.csv \
    --workers 48

ls -lh /gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/immrep25_pt2_pilot1k_features.csv
wc -l /gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/immrep25_pt2_pilot1k_features.csv

