#!/bin/bash
#SBATCH -J s4_feat
#SBATCH -p h100,h200,a100,a100_pcie,a40,a10
#SBATCH --gres=gpu:1
#SBATCH -c 32
#SBATCH --mem=128G
#SBATCH -t 1-00:00:00
#SBATCH -o /gpfs/jaeohshin/work/dream/immrep25_full10k/stage3/logs/stage4_%j.out
#SBATCH -e /gpfs/jaeohshin/work/dream/immrep25_full10k/stage3/logs/stage4_%j.err
# Stage 4 -- feature extraction over the 7,900 sealed complexes.
# One GPU is for m28 (steered-pulling simulator); everything else is CPU-bound.
set -uo pipefail
S=/gpfs/jaeohshin/work/dream/immrep25_full10k/stage3
PY=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/boltz/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$S"
echo "node=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-none} cpus=${SLURM_CPUS_PER_TASK:-?} start=$(date -Is)"
"$PY" src/m46_stage4_extract.py --engine "${ENGINE:-all}" --workers "${SLURM_CPUS_PER_TASK:-16}"
RC=$?
echo "rc=$RC end=$(date -Is)"
exit $RC
