#!/bin/bash
# Orchestrate unique-chain AF3 data pipeline (CPU) + stitched GPU inference (100 VDJdb test pairs) on syntax.
set -euo pipefail

WDIR=/gpfs/jaeohshin/work/dream/vdjdb_af3_100
SIF=/gpfs/deepfold/containers/alphafold3.sif
DB=/gpfs/database/af3

mkdir -p "$WDIR/monomer_shards" "$WDIR/monomer_out" "$WDIR/logs" "$WDIR/out"

# Split unique_chains.fasta into 20 monomer shards of JSONs (~10 chains each)
~/miniforge3/envs/boltz/bin/python - << 'PY'
import json, os
WDIR = "/gpfs/jaeohshin/work/dream/vdjdb_af3_100"
N_SHARDS = 20
for s in range(N_SHARDS):
    os.makedirs(f"{WDIR}/monomer_shards/shard_{s}", exist_ok=True)
items = []
uid, seq = None, []
with open(f"{WDIR}/unique_chains.fasta") as fh:
    for ln in fh:
        ln = ln.strip()
        if not ln: continue
        if ln.startswith(">"):
            if uid: items.append((uid, "".join(seq)))
            uid = ln[1:]
            seq = []
        else:
            seq.append(ln)
    if uid: items.append((uid, "".join(seq)))

for i, (uid, s_str) in enumerate(items):
    sh = i % N_SHARDS
    payload = {
        "dialect": "alphafold3",
        "version": 2,
        "name": uid,
        "modelSeeds": [1],
        "sequences": [{"protein": {"id": "A", "sequence": s_str}}],
    }
    with open(f"{WDIR}/monomer_shards/shard_{sh}/{uid}.json", "w") as out:
        json.dump(payload, out)
print(f"Prepared {len(items)} monomer JSONs across {N_SHARDS} shards")
PY

cat << 'EOF' > "$WDIR/run_msa_monomers.sbatch"
#!/bin/bash
#SBATCH --job-name=vdj_msa
#SBATCH --partition=a40,a10
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-19%16
#SBATCH --output=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/logs/msa_%A_%a.out
#SBATCH --error=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/logs/msa_%A_%a.err
set -euo pipefail
SIF=/gpfs/deepfold/containers/alphafold3.sif
DB=/gpfs/database/af3
WDIR=/gpfs/jaeohshin/work/dream/vdjdb_af3_100
SHARD="${SLURM_ARRAY_TASK_ID}"
apptainer exec -B /gpfs:/gpfs "$SIF" python /app/alphafold/run_alphafold.py \
  --input_dir="$WDIR/monomer_shards/shard_${SHARD}" \
  --output_dir="$WDIR/monomer_out" \
  --db_dir="$DB" \
  --model_dir="$DB" \
  --jackhmmer_n_cpu=8 \
  --run_data_pipeline=true \
  --norun_inference \
  --force_output_dir
EOF

cat << 'EOF' > "$WDIR/run_gpu_infer.sbatch"
#!/bin/bash
#SBATCH --job-name=vdj_af3
#SBATCH --partition=a10
#SBATCH --gres=gpu:A10:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-9%8
#SBATCH --output=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/logs/gpu_%A_%a.out
#SBATCH --error=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/logs/gpu_%A_%a.err
set -euo pipefail
SIF=/gpfs/deepfold/containers/alphafold3.sif
DB=/gpfs/database/af3
WDIR=/gpfs/jaeohshin/work/dream/vdjdb_af3_100
SHARD="${SLURM_ARRAY_TASK_ID}"

if [ ! -f "$WDIR/stitched_shards/.done" ]; then
  flock "$WDIR/.stitch.lock" bash -c "if [ ! -f $WDIR/stitched_shards/.done ]; then ~/miniforge3/envs/boltz/bin/python $WDIR/stitch_vdjdb_af3_100.py && touch $WDIR/stitched_shards/.done; fi"
fi

if [ ! -d "$WDIR/jax_cache_${SHARD}" ]; then
  if [ -d /gpfs/jaeohshin/work/dream/immrep25_af3/fast_bench/jax_cache ]; then
    cp -a /gpfs/jaeohshin/work/dream/immrep25_af3/fast_bench/jax_cache "$WDIR/jax_cache_${SHARD}"
  else
    mkdir -p "$WDIR/jax_cache_${SHARD}"
  fi
fi

apptainer exec --nv -B /gpfs:/gpfs "$SIF" python /app/alphafold/run_alphafold.py \
  --input_dir="$WDIR/stitched_shards/shard_${SHARD}" \
  --output_dir="$WDIR/out" \
  --db_dir="$DB" \
  --model_dir="$DB" \
  --jax_compilation_cache_dir="$WDIR/jax_cache_${SHARD}" \
  --buckets=512 \
  --num_diffusion_samples=5 \
  --norun_data_pipeline \
  --run_inference \
  --force_output_dir
EOF

MSA_JID=$(sbatch --parsable "$WDIR/run_msa_monomers.sbatch")
GPU_JID=$(sbatch --parsable --dependency=afterok:${MSA_JID} "$WDIR/run_gpu_infer.sbatch")
echo "Submitted MSA job=${MSA_JID} -> chained GPU job=${GPU_JID}"
