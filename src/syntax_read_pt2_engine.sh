#!/bin/bash
squeue -u jaeohshin -o "%.10i %.12j %.6t %.8M %.10R %.20E"
echo "=== PT2 ENGINE FILES ==="
ls -la /gpfs/deepfold/casp/casp17/engines/rtx4090/protenix_v2_vanilla/ /gpfs/deepfold/casp/casp17/engines/rtx6000ada/protenix_v2_cuequiv_4096/
cat /gpfs/deepfold/casp/casp17/engines/rtx4090/protenix_v2_vanilla/* 2>/dev/null | head -n 120
echo "=== PT2_OUT SAMPLE ==="
find /gpfs/deepfold/casp/casp17/pt2_T2430_A9_af3_msa_s33to96_out/ -maxdepth 4 | head -n 30
echo "=== PROTENIX-V2 CHECKPOINT CHECK ==="
ls -la /gpfs/deepfold/casp/casp17/checkpoints/
echo "=== CASP17 UTILS PROTENIX ==="
find /gpfs/deepfold/casp/casp17/casp17-utils/src/ -type f

