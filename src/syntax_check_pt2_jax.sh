#!/bin/bash
squeue -u jaeohshin -o "%.10i %.12j %.6t %.8M %.10R %.20E"
tail -n 10 /gpfs/jaeohshin/work/dream/vdjdb_test1858/logs/mm_496003.out 2>/dev/null || true

echo "=== CHECK STITCHED_100_NOTMPL ==="
find /gpfs/jaeohshin/work/dream/vdjdb_af3_100/mmseqs_bench/stitched_100_notmpl/ -maxdepth 2 | head -n 20
find /gpfs/jaeohshin/work/dream/vdjdb_af3_100/mmseqs_bench/stitched_100_notmpl/ -name "*.json" | wc -l
head -n 30 /gpfs/jaeohshin/work/dream/vdjdb_af3_100/mmseqs_bench/sc_notmpl_in/C5_00263_mm_notmpl.json | cut -c 1-140

echo "=== CHECK BIO-TRT PROTENIX ==="
ls -la /gpfs/deepfold/casp/casp17/Bio-TRT/.venv-jax/bin/python /gpfs/deepfold/casp/casp17/Bio-TRT/protenix/
head -n 100 /gpfs/deepfold/casp/casp17/Bio-TRT/protenix/inference_jax.py
echo "=== CHECK BIO-TRT INFERENCE.PY ARGS ==="
grep -n -C 5 "input_json_path\|use_template\|cycle\|sample_diffusion\|seeds" /gpfs/deepfold/casp/casp17/Bio-TRT/protenix/inference_jax.py | head -n 60

