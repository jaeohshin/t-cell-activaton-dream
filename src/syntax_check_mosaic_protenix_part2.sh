#!/bin/bash
ls -la ~/checkpoint ~/.protenix ~/release_data /gpfs/jaeohshin/casp17_mosaic/mosaic-pl/data/ 2>/dev/null || true
sed -n '175,240p' /gpfs/jaeohshin/casp17_mosaic/mosaic-pl/external/Protenix/inference_demo.sh
/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin/protenix pred --help

