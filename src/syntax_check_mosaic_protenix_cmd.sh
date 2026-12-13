#!/bin/bash
ls -la /gpfs/jaeohshin/casp17_mosaic/mosaic-pl/external/Protenix/release_data/ /gpfs/jaeohshin/casp17_mosaic/mosaic-pl/external/Protenix/release_data/checkpoint/ 2>/dev/null || true
sed -n '120,175p' /gpfs/jaeohshin/casp17_mosaic/mosaic-pl/external/Protenix/inference_demo.sh
head -n 60 /gpfs/jaeohshin/casp17_mosaic/mosaic-pl/external/Protenix/configs/configs_inference.py
/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin/protenix predict --help

