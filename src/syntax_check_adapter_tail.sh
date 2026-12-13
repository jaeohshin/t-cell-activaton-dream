#!/bin/bash
echo "=== AF3_INPUT_ADAPTER TAIL ==="
sed -n '180,320p' /gpfs/deepfold/casp/casp17/Bio-TRT/scripts/af3_input_adapter.py
echo "=== CHECK N_SAMPLE IN BIO-TRT/MODELS/PROTENIX ==="
grep -rn "N_sample\|step_scale_eta" /gpfs/deepfold/casp/casp17/Bio-TRT/models/protenix/configs/ 2>/dev/null | head -n 30
echo "=== CHECK PT2 OUTPUT TREE ==="
ls -la /gpfs/deepfold/casp/casp17/pt2_T2430_A9_af3_msa_s33to96_out/ 2>/dev/null || true
find /gpfs/deepfold/casp/casp17/targets/ -maxdepth 4 -path "*pt2*" 2>/dev/null | head -n 10

