#!/bin/bash
# Launch fast 2-complex (+1 backup neg) showcase on syntax:
#   POS: C5_00263 (GILGFVFTL, has_a & has_b MSAs already done!)
#   NEG1: C5_00380 (GILGFVFTL, has_a done, Boltz pDockQ2=0.952 forced dock)
#   NEG2: C5_00356 (GILGFVFTL, has_a done, Boltz pDockQ2=0.240)
# Runs 3 parallel monomer MSAs (~8 min) -> 1 GPU job running AF3+MSA and AF3-MSA (~4 min).
set -euo pipefail

VDJ=/gpfs/jaeohshin/work/dream/vdjdb_af3_100
SDIR="$VDJ/showcase6"
SIF=/gpfs/deepfold/containers/alphafold3.sif
DB=/gpfs/database/af3
mkdir -p "$SDIR/msa_in_0" "$SDIR/msa_in_1" "$SDIR/msa_in_2" "$SDIR/msa_out" "$SDIR/msa_off_in" "$SDIR/out" "$SDIR/logs"

~/miniforge3/envs/boltz/bin/python - << 'PY'
import json, os, pandas as pd

vdj = "/gpfs/jaeohshin/work/dream/vdjdb_af3_100"
sdir = f"{vdj}/showcase6"
df = pd.read_csv(f"{vdj}/vdjdb_af3_100.csv")
sub = {r.complex_id: r for r in df[df.complex_id.isin(["C5_00263", "C5_00380", "C5_00356"])].itertuples(index=False)}

# 3 missing monomers: [0]=mhc_a0201, [1]=c5_00380_b, [2]=c5_00356_b
monomers = [
    ("sc_mhc_a0201", sub["C5_00263"].mhc_seq),
    ("sc_c5_00380_b", sub["C5_00380"].b_seq),
    ("sc_c5_00356_b", sub["C5_00356"].b_seq),
]
for idx, (name, seq) in enumerate(monomers):
    payload = {
        "dialect": "alphafold3",
        "version": 2,
        "name": name,
        "modelSeeds": [1],
        "sequences": [{"protein": {"id": "A", "sequence": seq}}],
    }
    with open(f"{sdir}/msa_in_{idx}/{name}.json", "w") as fh:
        json.dump(payload, fh)

# Prepare MSA-OFF inputs matching exact pilot1k setup (unpairedMsa="", pairedMsa="", peptide templates=[])
for cid, r in sub.items():
    payload = {
        "dialect": "alphafold3",
        "version": 2,
        "name": f"{cid}_msa_off",
        "modelSeeds": [1],
        "sequences": [
            {"protein": {"id": "A", "sequence": r.a_seq, "unpairedMsa": "", "pairedMsa": ""}},
            {"protein": {"id": "B", "sequence": r.b_seq, "unpairedMsa": "", "pairedMsa": ""}},
            {"protein": {"id": "M", "sequence": r.mhc_seq, "unpairedMsa": "", "pairedMsa": ""}},
            {"protein": {"id": "P", "sequence": r.peptide, "unpairedMsa": "", "pairedMsa": "", "templates": []}},
        ],
    }
    with open(f"{sdir}/msa_off_in/{cid}_msa_off.json", "w") as fh:
        json.dump(payload, fh)
print("Prepared 3 showcase monomer MSA JSONs and 3 MSA-OFF complex JSONs")
PY

cat << 'EOF' > "$SDIR/run_msa3.sbatch"
#!/bin/bash
#SBATCH --job-name=sc6_msa
#SBATCH --partition=a40,a100,h100
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-2
#SBATCH --output=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/showcase6/logs/msa_%A_%a.out
#SBATCH --error=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/showcase6/logs/msa_%A_%a.err
set -euo pipefail
SIF=/gpfs/deepfold/containers/alphafold3.sif
DB=/gpfs/database/af3
SDIR=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/showcase6
IDX="${SLURM_ARRAY_TASK_ID}"
apptainer exec -B /gpfs:/gpfs "$SIF" python /app/alphafold/run_alphafold.py \
  --input_dir="$SDIR/msa_in_${IDX}" \
  --output_dir="$SDIR/msa_out" \
  --db_dir="$DB" \
  --model_dir="$DB" \
  --jackhmmer_n_cpu=8 \
  --run_data_pipeline=true \
  --norun_inference \
  --force_output_dir
EOF

cat << 'EOF' > "$SDIR/run_gpu6.sbatch"
#!/bin/bash
#SBATCH --job-name=sc6_gpu
#SBATCH --partition=a10,a40,a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/showcase6/logs/gpu_%j.out
#SBATCH --error=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/showcase6/logs/gpu_%j.err
set -euo pipefail
SIF=/gpfs/deepfold/containers/alphafold3.sif
DB=/gpfs/database/af3
VDJ=/gpfs/jaeohshin/work/dream/vdjdb_af3_100
SDIR="$VDJ/showcase6"
mkdir -p "$SDIR/msa_on_in" "$SDIR/jax_cache"

~/miniforge3/envs/boltz/bin/python - << 'PY'
import json, os, pandas as pd
vdj = "/gpfs/jaeohshin/work/dream/vdjdb_af3_100"
sdir = f"{vdj}/showcase6"
df = pd.read_csv(f"{vdj}/vdjdb_af3_100.csv")
sub = df[df.complex_id.isin(["C5_00263", "C5_00380", "C5_00356"])]

seq_cache = {}
for root_dir in [f"{vdj}/monomer_out", f"{sdir}/msa_out"]:
    for name in os.listdir(root_dir):
        dj = f"{root_dir}/{name}/{name}_data.json"
        if os.path.exists(dj):
            d = json.load(open(dj))
            p = d["sequences"][0]["protein"]
            seq_cache[p["sequence"]] = {
                "unpairedMsa": p.get("unpairedMsa", ""),
                "pairedMsa": p.get("pairedMsa", ""),
                "templates": p.get("templates", []),
            }

for r in sub.itertuples(index=False):
    seqs = []
    for cid, s_str in [("A", r.a_seq), ("B", r.b_seq), ("M", r.mhc_seq)]:
        rec = seq_cache[s_str]
        seqs.append({"protein": {"id": cid, "sequence": s_str, "modifications": [], **rec}})
    seqs.append({"protein": {"id": "P", "sequence": r.peptide, "modifications": [], "unpairedMsa": "", "pairedMsa": "", "templates": []}})
    payload = {"dialect": "alphafold3", "version": 4, "name": f"{r.complex_id}_msa_on", "modelSeeds": [1], "sequences": seqs, "bondedAtomPairs": None, "userCCD": None}
    with open(f"{sdir}/msa_on_in/{r.complex_id}_msa_on.json", "w") as fh:
        json.dump(payload, fh)
print("Stitched 3 MSA-ON showcase inputs successfully")
PY

# 1. Run MSA-ON GPU inference (precomputed MSAs)
apptainer exec --nv -B /gpfs:/gpfs "$SIF" python /app/alphafold/run_alphafold.py \
  --input_dir="$SDIR/msa_on_in" \
  --output_dir="$SDIR/out" \
  --db_dir="$DB" \
  --model_dir="$DB" \
  --jax_compilation_cache_dir="$SDIR/jax_cache" \
  --buckets=512 \
  --num_diffusion_samples=5 \
  --norun_data_pipeline \
  --run_inference \
  --force_output_dir

# 2. Run MSA-OFF data pipeline (~20s single-chain templates) + GPU inference
apptainer exec --nv -B /gpfs:/gpfs "$SIF" python /app/alphafold/run_alphafold.py \
  --input_dir="$SDIR/msa_off_in" \
  --output_dir="$SDIR/out" \
  --db_dir="$DB" \
  --model_dir="$DB" \
  --jax_compilation_cache_dir="$SDIR/jax_cache" \
  --buckets=512 \
  --num_diffusion_samples=5 \
  --run_data_pipeline \
  --run_inference \
  --force_output_dir
EOF

MSA_JID=$(sbatch --parsable "$SDIR/run_msa3.sbatch")
GPU_JID=$(sbatch --parsable --dependency=afterok:${MSA_JID} "$SDIR/run_gpu6.sbatch")
echo "Submitted showcase6: MSA=${MSA_JID}, GPU=${GPU_JID}"

