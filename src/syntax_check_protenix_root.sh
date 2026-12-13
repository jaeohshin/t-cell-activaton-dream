#!/bin/bash
grep -rn "PROTENIX_ROOT_DIR\|components\.v" /gpfs/jaeohshin/casp17_mosaic/mosaic-pl/external/Protenix/protenix/ /gpfs/jaeohshin/casp17_mosaic/mosaic-pl/external/Protenix/runner/ 2>/dev/null | head -n 30
ls -la ~/.protenix ~/release_data /gpfs/jaeohshin/.protenix* /gpfs/jaeohshin/casp17_mosaic/mosaic-pl/external/Protenix/release_data/ 2>/dev/null || true

