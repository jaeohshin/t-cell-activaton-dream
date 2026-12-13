#!/bin/bash
squeue -u jaeohshin -o "%.10i %.12j %.6t %.8M %.10R %.20E"
tail -n 10 /gpfs/jaeohshin/work/dream/vdjdb_test1858/logs/mm_496003.out 2>/dev/null || true

echo "=== PROTENIX_V2 README ==="
cat /gpfs/deepfold/casp/casp17/inferences/protenix_v2/README.md 2>/dev/null || true

echo "=== RUN_PT2.SBATCH ==="
cat /gpfs/deepfold/casp/casp17/inferences/protenix_v2/run_pt2.sbatch 2>/dev/null || true

echo "=== RUN_PT2_JAX.SBATCH ==="
cat /gpfs/deepfold/casp/casp17/inferences/protenix_v2/run_pt2_jax.sbatch 2>/dev/null || true

echo "=== SUBMIT_INFERENCE.SH ==="
cat /gpfs/deepfold/casp/casp17/inferences/protenix_v2/submit_inference.sh 2>/dev/null || true

echo "=== INFERENCES OUTPUT.MD HEAD ==="
head -n 80 /gpfs/deepfold/casp/casp17/inferences/output.md 2>/dev/null || true

