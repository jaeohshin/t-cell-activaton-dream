#!/bin/bash
squeue -u jaeohshin -o "%.10i %.12j %.6t %.8M %.10R %.20E"
echo "=== CHECK ONE STITCHED_100 JSON KEYS ==="
FIRST_JSON=$(find /gpfs/jaeohshin/work/dream/vdjdb_af3_100/mmseqs_bench/stitched_100_notmpl/ -name "*.json" | head -n 1)
echo "Sample: $FIRST_JSON"
python3 -c "import json; d=json.load(open('$FIRST_JSON')); print('keys:', list(d.keys())); print('seeds:', d.get('modelSeeds')); print('prot0 keys:', list(d['sequences'][0]['protein'].keys()))"

echo "=== CHECK AF3_INPUT_ADAPTER.PY ==="
head -n 80 /gpfs/deepfold/casp/casp17/Bio-TRT/scripts/af3_input_adapter.py
echo "=== CHECK INFERENCE_JAX UNIFIED OUTPUT ==="
grep -n -C 5 "unify\|unified\|DataDumper\|sample_diffusion\|N_sample\|use_template" /gpfs/deepfold/casp/casp17/Bio-TRT/protenix/inference_jax.py | head -n 70

