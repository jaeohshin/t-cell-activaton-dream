#!/bin/bash
echo "=== SLURM QUEUE ==="
squeue -u jaeohshin -o "%.10i %.12j %.6t %.8M %.10R %.20E"

echo "=== CHECKPOINTS ==="
ls -lh /gpfs/deepfold/casp/casp17/checkpoints/

echo "=== PROTENIX DATASETS ==="
ls -lh /gpfs/database/protenix_datasets/

echo "=== VDJDB_TEST1858 LOGS ==="
ls -lht /gpfs/jaeohshin/work/dream/vdjdb_test1858/logs/ | head -n 15
tail -n 20 /gpfs/jaeohshin/work/dream/vdjdb_test1858/logs/mmseqs_*.out 2>/dev/null | head -n 40 || true

echo "=== MMSEQS_BENCH SAMPLE ==="
ls -la /gpfs/jaeohshin/work/dream/vdjdb_af3_100/mmseqs_bench/
head -n 5 /gpfs/jaeohshin/work/dream/vdjdb_af3_100/mmseqs_bench/qdb.lookup

echo "=== PROTENIX CONTAINER LAYOUT ==="
apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif ls -la /opt/protenix/ /opt/protenix/examples/
apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif which protenix || true

echo "=== PROTENIX INFERENCE_DEMO.SH ==="
apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif cat /opt/protenix/inference_demo.sh || true

echo "=== PROTENIX EXAMPLE.JSON ==="
apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif head -n 80 /opt/protenix/examples/example.json || true

echo "=== PROTENIX CONFIGS_INFERENCE.PY ==="
apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif head -n 120 /opt/protenix/configs/configs_inference.py || true

echo "=== PROTENIX CLI HELP ==="
apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif protenix pred --help || apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif protenix --help || true

