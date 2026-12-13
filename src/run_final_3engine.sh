#!/usr/bin/env bash
set -euo pipefail
cd /data/work/dream
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p runs/final_3engine
env/tabpfn/bin/python src/audit_final_3engine.py > runs/final_3engine/data_audit.log
env/tabpfn/bin/python -u src/m33_multiengine_joint.py --out-csv results/M33_final_3engine_summary.csv
