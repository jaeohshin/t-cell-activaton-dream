#!/bin/bash
set -euo pipefail

BASE=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100
mkdir -p "$BASE/protenix_root/common" "$BASE/protenix_root/checkpoint" "$BASE/smoke_out_v2" "$BASE/logs"

ln -sf /gpfs/database/protenix_datasets/components.v20240608.cif "$BASE/protenix_root/common/components.cif"
ln -sf /gpfs/database/protenix_datasets/components.v20240608.cif.rdkit_mol.pkl "$BASE/protenix_root/common/components.cif.rdkit_mol.pkl"
ln -sf /gpfs/deepfold/casp/casp17/checkpoints/protenix-v2.pt "$BASE/protenix_root/checkpoint/protenix-v2.pt"

cat > "$BASE/run_pt2_smoke_v2.sbatch" <<'SB'
#!/bin/bash
#SBATCH -J pt2_smoke
#SBATCH -p h100,a100,h200,a100_pcie
#SBATCH -c 4
#SBATCH -t 00:25:00
#SBATCH --gres=gpu:1
#SBATCH -o /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/logs/smoke_v2.%j.out
#SBATCH -e /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/logs/smoke_v2.%j.err

set -euo pipefail
PTX_REPO=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/external/Protenix
PYTHON=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin/python
export PROTENIX_ROOT_DIR=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/protenix_root
export PATH="/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin:$PATH"
export PYTHONPATH="$PTX_REPO:${PYTHONPATH:-}"
export LAYERNORM_TYPE=torch

cd "$PTX_REPO"
T0=$(date +%s)
"$PYTHON" "$PTX_REPO/runner/inference.py" \
    --model_name protenix-v2 \
    --input_json_path /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/inputs/C5_00263.json \
    --dump_dir /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/smoke_out_v2 \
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
echo "PT2_SMOKE_ELAPSED=$((T1-T0))s"
find /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/smoke_out_v2 -maxdepth 5 | head -n 50
SB

sbatch "$BASE/run_pt2_smoke_v2.sbatch"
squeue -u jaeohshin -o "%.10i %.12j %.6t %.8M %.10R %.20E"
