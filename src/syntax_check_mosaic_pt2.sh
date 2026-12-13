#!/bin/bash
echo "=== JAEHOSHIN PROTENIX VENV ==="
ls -la /gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin/
/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin/python -c "import torch, protenix; print('torch', torch.__version__, 'protenix', protenix.__file__)" 2>&1 || true

echo "=== CHECK BIO-TRT VENV ==="
ls -la /gpfs/deepfold/casp/casp17/Bio-TRT/.venv/bin/python* /gpfs/deepfold/casp/casp17/Bio-TRT/models/protenix/release_data/checkpoint/ 2>/dev/null || true

echo "=== CHECK PROTENIX-V2 IN PROTENIX.SIF + BIO-TRT MODELS/PROTENIX ==="
apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif ls -la /opt/protenix/release_data/ 2>/dev/null || true
ls -la /gpfs/jaeohshin/casp17_mosaic/mosaic-pl/ 2>/dev/null || true
grep -rn "protenix-v2\|protenix_v2" /gpfs/jaeohshin/casp17_mosaic/mosaic-pl/ 2>/dev/null | head -n 30 || true

