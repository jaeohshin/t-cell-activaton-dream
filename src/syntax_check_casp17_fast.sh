#!/bin/bash
squeue -u jaeohshin -o "%.10i %.12j %.6t %.8M %.10R %.20E"
echo "=== ENGINES DIRS ==="
ls -la /gpfs/deepfold/casp/casp17/engines/rtx6000ada/ /gpfs/deepfold/casp/casp17/engines/rtx4090/ /gpfs/deepfold/casp/casp17/bin/ /gpfs/deepfold/casp/casp17/casp17-utils/ 2>/dev/null || true

echo "=== PROTENIX PT2 SCRIPT ==="
find /gpfs/deepfold/casp/casp17/engines/ -maxdepth 3 -iname "*protenix*" -o -iname "*pt2*" 2>/dev/null
cat /gpfs/deepfold/casp/casp17/cmds 2>/dev/null || true

echo "=== CONTAINER CONFIGS ==="
apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif cat /opt/protenix/configs/configs_model_type.py 2>/dev/null || true
apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif grep -n -A 30 "def load_checkpoint" /opt/protenix/runner/inference.py 2>/dev/null || true

