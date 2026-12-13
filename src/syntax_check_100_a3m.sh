#!/bin/bash
ls -la /gpfs/jaeohshin/work/dream/vdjdb_af3_100/
head -n 10 /gpfs/jaeohshin/work/dream/vdjdb_af3_100/unique_chains.fasta
head -n 10 /gpfs/jaeohshin/work/dream/vdjdb_af3_100/mmseqs_bench/qdb.lookup
ls -la /gpfs/jaeohshin/work/dream/vdjdb_af3_100/mmseqs_bench/a3m_out/ | head -n 10
echo "=== CHECK A3M FILE CONTENT ==="
head -n 8 /gpfs/jaeohshin/work/dream/vdjdb_af3_100/mmseqs_bench/a3m_out/0.a3m
echo "=== CHECK INFERENCE_JAX ARGS ==="
grep -n "use_template\|N_sample\|use_msa" /gpfs/deepfold/casp/casp17/Bio-TRT/models/protenix/configs/*.py | head -n 30

