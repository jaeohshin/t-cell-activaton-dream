#!/bin/bash
grep -rn "components" /gpfs/jaeohshin/casp17_mosaic/mosaic-pl/external/Protenix/configs/ /gpfs/jaeohshin/casp17_mosaic/mosaic-pl/external/Protenix/protenix/data/ 2>/dev/null | head -n 25
echo "---"
sed -n '50,95p' /gpfs/jaeohshin/casp17_mosaic/mosaic-pl/external/Protenix/configs/configs_model_type.py

