#!/bin/bash
echo "=== RUN_PT2.SBATCH ==="
cat /gpfs/deepfold/casp/casp17/inferences/protenix_v2/run_pt2.sbatch
echo "=== RUN_PT2_JAX.SBATCH ==="
cat /gpfs/deepfold/casp/casp17/inferences/protenix_v2/run_pt2_jax.sbatch
echo "=== INFERENCES README ==="
head -n 80 /gpfs/deepfold/casp/casp17/inferences/README.md
echo "=== SLURM PARTITIONS & IDLE GPUS ==="
sinfo -o "%14P %6a %10l %8D %6t %18G %N"
squeue -u jaeohshin -o "%.10i %.12j %.6t %.8M %.10R %.20E"
echo "=== CHECK 100-PAIR AF3 JSON DIR ==="
ls /gpfs/jaeohshin/work/dream/vdjdb_af3_100/mmseqs_bench/sc_notmpl_in/ | head -n 10
ls /gpfs/jaeohshin/work/dream/vdjdb_af3_100/mmseqs_bench/sc_notmpl_in/ | wc -l

