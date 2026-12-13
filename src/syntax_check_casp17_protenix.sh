#!/bin/bash
echo "=== SLURM QUEUE ==="
squeue -u jaeohshin -o "%.10i %.12j %.6t %.8M %.10R %.20E"
tail -n 10 /gpfs/jaeohshin/work/dream/vdjdb_test1858/logs/mm_496003.out 2>/dev/null || true

echo "=== CASP17 NOTES & ENGINES ==="
cat /gpfs/deepfold/casp/casp17/01_note.txt 2>/dev/null || true
cat /gpfs/deepfold/casp/casp17/cmds 2>/dev/null || true
ls -la /gpfs/deepfold/casp/casp17/engines/
grep -rn "protenix" /gpfs/deepfold/casp/casp17/engines/ /gpfs/deepfold/casp/casp17/scripts/ 2>/dev/null | head -n 60

echo "=== PROTENIX MODEL CONFIGS ==="
apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif cat /opt/protenix/configs/configs_model_type.py 2>/dev/null || true
apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif grep -n -A 25 "def load_checkpoint" /opt/protenix/runner/inference.py 2>/dev/null || true

