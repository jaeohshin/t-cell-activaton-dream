#!/bin/bash
squeue -u jaeohshin -o "%.10i %.12j %.6t %.8M %.10R %.20E"
echo "=== CASP17 CLAUDE.md & CMDS ==="
cat /gpfs/deepfold/casp/casp17/CLAUDE.md 2>/dev/null || true
echo "---"
cat /gpfs/deepfold/casp/casp17/cmds 2>/dev/null || true
echo "=== INFERENCES & PLAYGROUND ==="
ls -la /gpfs/deepfold/casp/casp17/inferences/ /gpfs/deepfold/casp/casp17/playground/ /gpfs/deepfold/casp/casp17/patches/ 2>/dev/null || true
echo "=== FIND PT2 SLURM / SH ==="
find /gpfs/deepfold/casp/casp17/inferences/ /gpfs/deepfold/casp/casp17/playground/ /gpfs/deepfold/casp/casp17/Bio-TRT/ -maxdepth 2 2>/dev/null | head -n 40
echo "=== TOP OF CONFIGS_MODEL_TYPE ==="
apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif head -n 90 /opt/protenix/configs/configs_model_type.py
echo "=== INFER_DATA_PIPELINE MSA LOADING ==="
apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif grep -n -C 15 "precomputed_msa_dir" /opt/protenix/protenix/data/*.py 2>/dev/null | head -n 60

