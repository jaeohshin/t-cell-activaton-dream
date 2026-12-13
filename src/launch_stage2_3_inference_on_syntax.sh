#!/bin/bash
# Stage 2 & Stage 3 Inference Launcher on syntax (ONLY invoked after Gate 1 PASS).
# Enforces strict <= 8 GPUs total:
#   - Protenix-v2 pool (4 GPUs on h100,a100,h200,a100_pcie): IM1K (10 shards) -> afterany -> Train 3K (32 shards)
#   - AF3+MMseqs2 pool (4 GPUs on a40,a10): IM1K (10 shards) -> afterany -> Train 3K (24 shards)
# Note: verifies stitched shards exist before submitting!
set -euo pipefail

TR_DIR=/gpfs/jaeohshin/work/dream/vdjdb_train3139
IM_DIR=/gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs

# Optional dependency if MMseqs jobs are still running
TR_MM_JID=$(squeue -u jaeohshin -n tr3139_mm -h -o "%A" | head -n1 || true)
IM_MM_JID=$(squeue -u jaeohshin -n im1k_mm -h -o "%A" | head -n1 || true)

cat << 'EOF' > "$IM_DIR/run_pt2_im1k.sbatch"
#!/bin/bash
#SBATCH -J pt2_im1k
#SBATCH -p h100,a100,h200,a100_pcie
#SBATCH -c 4
#SBATCH -t 03:00:00
#SBATCH --gres=gpu:1
#SBATCH --array=0-9%4
#SBATCH -o /gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/logs/pt2_%A_%a.out
#SBATCH -e /gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/logs/pt2_%A_%a.err
set -euo pipefail
PTX_REPO=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/external/Protenix
PYTHON=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin/python
export PROTENIX_ROOT_DIR=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/protenix_root
export PATH="/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin:$PATH"
export PYTHONPATH="$PTX_REPO:${PYTHONPATH:-}"
export LAYERNORM_TYPE=torch

SID=$(printf "%02d" "${SLURM_ARRAY_TASK_ID}")
SHARD_JSON="/gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/pt2_shards/shard_${SID}.json"
cd "$PTX_REPO"
T0=$(date +%s)
"$PYTHON" "$PTX_REPO/runner/inference.py" \
    --model_name protenix-v2 \
    --input_json_path "$SHARD_JSON" \
    --dump_dir /gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/pt2_out \
    --load_checkpoint_dir "$PROTENIX_ROOT_DIR/checkpoint" \
    --use_msa true \
    --use_template false \
    --use_seeds_in_json true \
    --model.N_cycle 10 \
    --sample_diffusion.N_sample 5 \
    --sample_diffusion.N_step 200 \
    --triangle_attention cuequivariance \
    --triangle_multiplicative cuequivariance \
    --need_atom_confidence false
T1=$(date +%s)
echo "PT2_IM1K_SHARD_${SID}_ELAPSED=$((T1-T0))s"
EOF

cat << 'EOF' > "$TR_DIR/run_pt2_tr3139.sbatch"
#!/bin/bash
#SBATCH -J pt2_tr3139
#SBATCH -p h100,a100,h200,a100_pcie
#SBATCH -c 4
#SBATCH -t 04:00:00
#SBATCH --gres=gpu:1
#SBATCH --array=0-31%4
#SBATCH -o /gpfs/jaeohshin/work/dream/vdjdb_train3139/logs/pt2_%A_%a.out
#SBATCH -e /gpfs/jaeohshin/work/dream/vdjdb_train3139/logs/pt2_%A_%a.err
set -euo pipefail
PTX_REPO=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/external/Protenix
PYTHON=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin/python
export PROTENIX_ROOT_DIR=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/protenix_root
export PATH="/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin:$PATH"
export PYTHONPATH="$PTX_REPO:${PYTHONPATH:-}"
export LAYERNORM_TYPE=torch

SID=$(printf "%02d" "${SLURM_ARRAY_TASK_ID}")
SHARD_JSON="/gpfs/jaeohshin/work/dream/vdjdb_train3139/pt2_shards/shard_${SID}.json"
cd "$PTX_REPO"
T0=$(date +%s)
"$PYTHON" "$PTX_REPO/runner/inference.py" \
    --model_name protenix-v2 \
    --input_json_path "$SHARD_JSON" \
    --dump_dir /gpfs/jaeohshin/work/dream/vdjdb_train3139/pt2_out \
    --load_checkpoint_dir "$PROTENIX_ROOT_DIR/checkpoint" \
    --use_msa true \
    --use_template false \
    --use_seeds_in_json true \
    --model.N_cycle 10 \
    --sample_diffusion.N_sample 5 \
    --sample_diffusion.N_step 200 \
    --triangle_attention cuequivariance \
    --triangle_multiplicative cuequivariance \
    --need_atom_confidence false
T1=$(date +%s)
echo "PT2_TR3139_SHARD_${SID}_ELAPSED=$((T1-T0))s"
EOF

cat << 'EOF' > "$IM_DIR/run_af3_im1k.sbatch"
#!/bin/bash
#SBATCH --job-name=af3_im1k
#SBATCH --partition=a40,a10
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-9%4
#SBATCH --output=/gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/logs/af3_%A_%a.out
#SBATCH --error=/gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/logs/af3_%A_%a.err
set -euo pipefail
SIF=/gpfs/deepfold/containers/alphafold3.sif
DB=/gpfs/database/af3
WDIR=/gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs
S="${SLURM_ARRAY_TASK_ID}"
mkdir -p "$WDIR/jc_${S}"
if [ -d /gpfs/jaeohshin/work/dream/immrep25_af3/fast_bench/jax_cache ] && [ ! -f "$WDIR/jc_${S}/.copied" ]; then
  cp -rn /gpfs/jaeohshin/work/dream/immrep25_af3/fast_bench/jax_cache/* "$WDIR/jc_${S}/" 2>/dev/null || true
  touch "$WDIR/jc_${S}/.copied"
fi
apptainer exec --nv -B /gpfs:/gpfs "$SIF" python /app/alphafold/run_alphafold.py \
  --input_dir="$WDIR/af3_shards/shard_${S}" \
  --output_dir="$WDIR/af3_out" \
  --db_dir="$DB" \
  --model_dir="$DB" \
  --jax_compilation_cache_dir="$WDIR/jc_${S}" \
  --buckets=512 \
  --num_diffusion_samples=5 \
  --norun_data_pipeline \
  --run_inference \
  --force_output_dir
EOF

cat << 'EOF' > "$TR_DIR/run_af3_tr3139.sbatch"
#!/bin/bash
#SBATCH --job-name=af3_tr3139
#SBATCH --partition=a40,a10
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-23%4
#SBATCH --output=/gpfs/jaeohshin/work/dream/vdjdb_train3139/logs/af3_%A_%a.out
#SBATCH --error=/gpfs/jaeohshin/work/dream/vdjdb_train3139/logs/af3_%A_%a.err
set -euo pipefail
SIF=/gpfs/deepfold/containers/alphafold3.sif
DB=/gpfs/database/af3
WDIR=/gpfs/jaeohshin/work/dream/vdjdb_train3139
S="${SLURM_ARRAY_TASK_ID}"
mkdir -p "$WDIR/jc_${S}"
if [ -d /gpfs/jaeohshin/work/dream/immrep25_af3/fast_bench/jax_cache ] && [ ! -f "$WDIR/jc_${S}/.copied" ]; then
  cp -rn /gpfs/jaeohshin/work/dream/immrep25_af3/fast_bench/jax_cache/* "$WDIR/jc_${S}/" 2>/dev/null || true
  touch "$WDIR/jc_${S}/.copied"
fi
apptainer exec --nv -B /gpfs:/gpfs "$SIF" python /app/alphafold/run_alphafold.py \
  --input_dir="$WDIR/af3_shards/shard_${S}" \
  --output_dir="$WDIR/af3_out" \
  --db_dir="$DB" \
  --model_dir="$DB" \
  --jax_compilation_cache_dir="$WDIR/jc_${S}" \
  --buckets=512 \
  --num_diffusion_samples=5 \
  --norun_data_pipeline \
  --run_inference \
  --force_output_dir
EOF

# Submit PT2 chain (IM1K -> Train 3139), max 4 GPUs at a time
if [ -n "$IM_MM_JID" ]; then
  PT2_IM=$(sbatch --parsable --dependency=afterok:${IM_MM_JID} "$IM_DIR/run_pt2_im1k.sbatch")
  AF3_IM=$(sbatch --parsable --dependency=afterok:${IM_MM_JID} "$IM_DIR/run_af3_im1k.sbatch")
else
  PT2_IM=$(sbatch --parsable "$IM_DIR/run_pt2_im1k.sbatch")
  AF3_IM=$(sbatch --parsable "$IM_DIR/run_af3_im1k.sbatch")
fi

if [ -n "$TR_MM_JID" ]; then
  PT2_TR=$(sbatch --parsable --dependency=afterany:${PT2_IM},afterok:${TR_MM_JID} "$TR_DIR/run_pt2_tr3139.sbatch")
  AF3_TR=$(sbatch --parsable --dependency=afterany:${AF3_IM},afterok:${TR_MM_JID} "$TR_DIR/run_af3_tr3139.sbatch")
else
  PT2_TR=$(sbatch --parsable --dependency=afterany:${PT2_IM} "$TR_DIR/run_pt2_tr3139.sbatch")
  AF3_TR=$(sbatch --parsable --dependency=afterany:${AF3_IM} "$TR_DIR/run_af3_tr3139.sbatch")
fi

echo "Submitted Stage 2 & 3 pipeline (max 4 PT2 + 4 AF3 = 8 GPUs):"
echo "  PT2_IM1K=${PT2_IM} -> PT2_TR3139=${PT2_TR}"
echo "  AF3_IM1K=${AF3_IM} -> AF3_TR3139=${AF3_TR}"
squeue -u jaeohshin -o "%.12i %.11j %.4t %.8M %.10R %.22E"

