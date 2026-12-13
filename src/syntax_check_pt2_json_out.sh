#!/bin/bash
cat /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/smoke_out_v2/C5_00263/seed_1/predictions/C5_00263_summary_confidence_sample_0.json
echo ""
echo "=== CHECK ATOM CONFIDENCE KEYS ==="
grep -n -C 5 "pae\|token_pair_pae\|summary_confidence\|full_data" /gpfs/jaeohshin/casp17_mosaic/mosaic-pl/external/Protenix/runner/dumper.py | head -n 45

