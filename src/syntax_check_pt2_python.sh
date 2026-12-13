#!/bin/bash
echo "=== PYTHON SYMLINKS & ENVIRONMENTS ==="
ls -la /gpfs/deepfold/casp/casp17/Bio-TRT/.venv/bin/python* /gpfs/deepfold/casp/casp17/Bio-TRT/.venv-jax/bin/python*
ls -la /gpfs/deepfold/anaconda3/envs/ 2>/dev/null || true
ls -la /gpfs/jaeohshin/casp17_mosaic/ 2>/dev/null || true
echo "=== CHECK PROTENIX.SIF + BIO-TRT MODELS/PROTENIX COMPAT ==="
apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif python3 --version
head -n 45 /gpfs/deepfold/casp/casp17/Bio-TRT/models/protenix/configs/configs_model_type.py
echo "=== CHECK PT2 V2 IN BIO-TRT ==="
grep -rn "protenix-v2" /gpfs/deepfold/casp/casp17/Bio-TRT/protenix/ /gpfs/deepfold/casp/casp17/Bio-TRT/models/protenix/configs/ 2>/dev/null | head -n 30

