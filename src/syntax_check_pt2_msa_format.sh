#!/bin/bash
squeue -u jaeohshin -o "%.10i %.12j %.6t %.8M %.10R %.20E"
echo "=== AF3_INPUT_ADAPTER LINES 320-420 ==="
sed -n '320,420p' /gpfs/deepfold/casp/casp17/Bio-TRT/scripts/af3_input_adapter.py
echo "=== CHECK PROTENIX UNPAIREDMSAPATH ==="
grep -rn -C 5 "unpairedMsaPath" /gpfs/deepfold/casp/casp17/Bio-TRT/models/protenix/ 2>/dev/null | head -n 40

