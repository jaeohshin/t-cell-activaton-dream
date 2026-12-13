#!/bin/bash
set -euo pipefail
PYTHON=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin/python
"$PYTHON" /gpfs/jaeohshin/work/dream/scripts/extract_pt2_100_features.py
ls -lh /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/vdjdb_pt2_100_features.csv

