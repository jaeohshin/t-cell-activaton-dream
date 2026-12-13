#!/bin/bash
echo "=== SLURM QUEUE & LOG ==="
squeue -u jaeohshin -o "%.10i %.12j %.6t %.8M %.10R %.20E"
tail -n 15 /gpfs/jaeohshin/work/dream/vdjdb_test1858/logs/mm_496003.out 2>/dev/null || true

echo "=== CONTAINERS & CASP17 ==="
ls -lh /gpfs/deepfold/containers/
ls -lh /gpfs/deepfold/casp/casp17/ 2>/dev/null || true

echo "=== PROTENIX MSA DIR EXAMPLE ==="
apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif ls -la /opt/protenix/examples/7r6r/msa/1
apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif head -n 10 /opt/protenix/examples/7r6r/msa/1/non_pairing.a3m /opt/protenix/examples/7r6r/msa/1/pairing.a3m 2>/dev/null || true

echo "=== PROTENIX PREDICT & RUNNER & RELEASE_DATA ==="
apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif ls -la /opt/protenix/release_data/checkpoint/ /opt/protenix/protenix/config/ /opt/protenix/runner/ 2>/dev/null || true
apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif head -n 120 /opt/protenix/runner/inference.py
apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif protenix predict --help

