#!/bin/bash
#SBATCH --job-name=im25_af3
#SBATCH --partition=a10
#SBATCH --gres=gpu:A10:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --array=0-7%8
#SBATCH --output=/gpfs/jaeohshin/work/dream/immrep25_af3/pilot1k/logs/af3_%A_%a.out
#SBATCH --error=/gpfs/jaeohshin/work/dream/immrep25_af3/pilot1k/logs/af3_%A_%a.err

set -euo pipefail

SIF=/gpfs/deepfold/containers/alphafold3.sif
DB=/gpfs/database/af3
WDIR=/gpfs/jaeohshin/work/dream/immrep25_af3/pilot1k
SHARD="${SLURM_ARRAY_TASK_ID}"

mkdir -p "$WDIR/out" "$WDIR/logs"
if [ ! -d "$WDIR/jax_cache_${SHARD}" ]; then
  if [ -d /gpfs/jaeohshin/work/dream/immrep25_af3/fast_bench/jax_cache ]; then
    cp -a /gpfs/jaeohshin/work/dream/immrep25_af3/fast_bench/jax_cache "$WDIR/jax_cache_${SHARD}"
  else
    mkdir -p "$WDIR/jax_cache_${SHARD}"
  fi
fi

echo "[$(date)] Host=$(hostname) Shard=${SHARD} GPU=${CUDA_VISIBLE_DEVICES:-unset}"
T0=$(date +%s)

apptainer exec --nv -B /gpfs:/gpfs "$SIF" python /app/alphafold/run_alphafold.py \
  --input_dir="$WDIR/shards/shard_${SHARD}" \
  --output_dir="$WDIR/out" \
  --db_dir="$DB" \
  --model_dir="$DB" \
  --jax_compilation_cache_dir="$WDIR/jax_cache_${SHARD}" \
  --buckets=512 \
  --num_diffusion_samples=5 \
  --jackhmmer_n_cpu=4 \
  --force_output_dir

T1=$(date +%s)
echo "[$(date)] Shard=${SHARD} finished in $((T1-T0))s"

