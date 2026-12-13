#!/bin/bash
set -euo pipefail

BASE=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100
mkdir -p "$BASE/out" "$BASE/logs"

cat > "$BASE/run_pt2_100_array.sbatch" <<'SB'
#!/bin/bash
#SBATCH -J pt2_100
#SBATCH -p h100,a100,h200,a100_pcie
#SBATCH -c 4
#SBATCH -t 03:00:00
#SBATCH --gres=gpu:1
#SBATCH --array=0-1%2
#SBATCH -o /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/logs/pt2_%A_%a.out
#SBATCH -e /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/logs/pt2_%A_%a.err

set -euo pipefail
PTX_REPO=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/external/Protenix
PYTHON=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin/python
export PROTENIX_ROOT_DIR=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/protenix_root
export PATH="/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin:$PATH"
export PYTHONPATH="$PTX_REPO:${PYTHONPATH:-}"
export LAYERNORM_TYPE=torch

SHARD_JSON="/gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/shard_${SLURM_ARRAY_TASK_ID}.json"
cd "$PTX_REPO"
T0=$(date +%s)
"$PYTHON" "$PTX_REPO/runner/inference.py" \
    --model_name protenix-v2 \
    --input_json_path "$SHARD_JSON" \
    --dump_dir /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/out \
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
echo "PT2_SHARD_${SLURM_ARRAY_TASK_ID}_ELAPSED=$((T1-T0))s"
SB

sbatch "$BASE/run_pt2_100_array.sbatch"
squeue -u jaeohshin -o "%.10i %.12j %.6t %.8M %.10R %.20E"

