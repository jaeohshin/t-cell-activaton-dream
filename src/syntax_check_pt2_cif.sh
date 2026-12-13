#!/bin/bash
ls /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/out/ | wc -l
grep -n -A 25 "^loop_" /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/out/C5_00263/seed_1/predictions/C5_00263_sample_0.cif | tail -n 35
echo "--- LAST ATOMS ---"
grep "^ATOM " /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/out/C5_00263/seed_1/predictions/C5_00263_sample_0.cif | awk '{print $6, $7, $8, $9, $15, $17}' | uniq | head -n 15
echo "--- TAIL ATOMS ---"
grep "^ATOM " /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/out/C5_00263/seed_1/predictions/C5_00263_sample_0.cif | awk '{print $6, $7, $8, $9, $15, $17}' | uniq | tail -n 15

