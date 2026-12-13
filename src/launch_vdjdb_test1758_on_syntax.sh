#!/bin/bash
# Stage 1: AF3 + MMseqs2 (uniref50_gpu, no templates) on remaining 1,758 VDJdb unseen test pairs.
# Runs:
#   Job 1 (1 GPU, h100/a100): MMseqs2 GPU search across unique chains -> unpack A3Ms -> stitch 18 shards (~6 min)
#   Job 2 (array=0-17%6, a40/a10): AF3 GPU inference (--norun_data_pipeline --num_diffusion_samples=5) (~2.5-3h)
set -euo pipefail

WDIR=/gpfs/jaeohshin/work/dream/vdjdb_test1858
mkdir -p "$WDIR/a3m_out" "$WDIR/stitched_shards" "$WDIR/out" "$WDIR/logs"

cat << 'EOF' > "$WDIR/run_mmseqs_and_stitch.sbatch"
#!/bin/bash
#SBATCH --job-name=t1758_mm
#SBATCH --partition=h100,a100,a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/jaeohshin/work/dream/vdjdb_test1858/logs/mm_%j.out
#SBATCH --error=/gpfs/jaeohshin/work/dream/vdjdb_test1858/logs/mm_%j.err
set -euo pipefail

WDIR=/gpfs/jaeohshin/work/dream/vdjdb_test1858
CF_SIF=/gpfs/deepfold/containers/colabfold.sif
UNI50_GPU=/gpfs/database/mmseqs_uniref50/uniref50_gpu

rm -rf "$WDIR/qdb"* "$WDIR/res"* "$WDIR/msa_db"* "$WDIR/tmp_mm" "$WDIR/a3m_out/"*
mkdir -p "$WDIR/tmp_mm" "$WDIR/a3m_out"

T0=$(date +%s)
echo "=== [1] MMseqs2 createdb for 3,064 unique test chains ==="
apptainer exec -B /gpfs:/gpfs "$CF_SIF" mmseqs createdb "$WDIR/vdjdb_test1858_unique_chains.fasta" "$WDIR/qdb" --shuffle 0

echo "=== [2] GPU MMseqs2 search (uniref50_gpu) ==="
if ! apptainer exec --nv -B /gpfs:/gpfs "$CF_SIF" mmseqs search \
  "$WDIR/qdb" "$UNI50_GPU" "$WDIR/res" "$WDIR/tmp_mm" \
  --gpu 1 --prefilter-mode 1 -e 0.1 --max-seqs 10000 --threads 16; then
  echo "GPU fallback -> CPU mmap on uniref50"
  rm -rf "$WDIR/res"* "$WDIR/tmp_mm"/*
  apptainer exec -B /gpfs:/gpfs "$CF_SIF" mmseqs search \
    "$WDIR/qdb" /gpfs/database/mmseqs_uniref50/uniref50 "$WDIR/res" "$WDIR/tmp_mm" \
    --db-load-mode 2 -s 5.7 -e 0.1 --max-seqs 10000 --threads 16
fi

echo "=== [3] Convert hits -> filtered A3M ==="
apptainer exec -B /gpfs:/gpfs "$CF_SIF" mmseqs result2msa \
  "$WDIR/qdb" "$UNI50_GPU" "$WDIR/res" "$WDIR/msa_db" \
  --msa-format-mode 5 --filter-msa 1 --max-seq-id 0.9 --diff 1000 --threads 16
apptainer exec -B /gpfs:/gpfs "$CF_SIF" mmseqs unpackdb \
  "$WDIR/msa_db" "$WDIR/a3m_out" --unpack-name-mode 1 --unpack-suffix .a3m

# Clean temporary MMseqs binary DBs immediately to avoid large files
rm -rf "$WDIR/tmp_mm" "$WDIR/res"* "$WDIR/msa_db"*

T1=$(date +%s)
echo "=== MMseqs2 3,064-chain search finished in $((T1 - T0))s ==="

echo "=== [4] Stitching 1,758 AF3 JSONs across 18 shards ==="
~/miniforge3/envs/boltz/bin/python - << 'PY'
import json, os, pandas as pd

wdir = "/gpfs/jaeohshin/work/dream/vdjdb_test1858"
uid_to_seq = {}
cur, buf = None, []
for ln in open(f"{wdir}/vdjdb_test1858_unique_chains.fasta"):
    ln = ln.strip()
    if not ln: continue
    if ln.startswith(">"):
        if cur: uid_to_seq[cur] = "".join(buf)
        cur = ln[1:]; buf = []
    else:
        buf.append(ln)
if cur: uid_to_seq[cur] = "".join(buf)

key_to_uid = {}
for ln in open(f"{wdir}/qdb.lookup"):
    parts = ln.strip().split()
    if len(parts) >= 2:
        key_to_uid[parts[0]] = parts[1]

seq_to_a3m = {}
for key, uid in key_to_uid.items():
    p = f"{wdir}/a3m_out/{key}.a3m"
    if not os.path.exists(p): continue
    seq = uid_to_seq[uid]
    raw = open(p, "rb").read().replace(b"\x00", b"").decode("utf-8", errors="ignore")
    lines = [l for l in raw.splitlines() if l.strip() and not l.startswith("#")]
    if lines and lines[0].startswith(">"):
        lines[0] = ">query"
    else:
        lines = [">query", seq] + lines
    if len(lines) >= 2:
        lines[1] = seq
    seq_to_a3m[seq] = "\n".join(lines) + "\n"

df = pd.read_csv(f"{wdir}/vdjdb_test_1758.csv")
n_shards = 18
for s in range(n_shards):
    os.makedirs(f"{wdir}/stitched_shards/shard_{s}", exist_ok=True)

for i, r in enumerate(df.itertuples(index=False)):
    seqs = []
    for cid, s_str in [("A", r.a_seq), ("B", r.b_seq), ("M", r.mhc_seq)]:
        seqs.append({
            "protein": {
                "id": cid,
                "sequence": s_str,
                "modifications": [],
                "unpairedMsa": seq_to_a3m[s_str],
                "pairedMsa": "",
                "templates": [],
            }
        })
    seqs.append({
        "protein": {
            "id": "P",
            "sequence": r.peptide,
            "modifications": [],
            "unpairedMsa": "",
            "pairedMsa": "",
            "templates": [],
        }
    })
    payload = {
        "dialect": "alphafold3",
        "version": 4,
        "name": r.complex_id,
        "modelSeeds": [1],
        "sequences": seqs,
        "bondedAtomPairs": None,
        "userCCD": None,
    }
    with open(f"{wdir}/stitched_shards/shard_{i % n_shards}/{r.complex_id}.json", "w") as fh:
        json.dump(payload, fh)
print(f"Loaded {len(seq_to_a3m)}/{len(uid_to_seq)} A3Ms; stitched {len(df)} JSONs across {n_shards} shards")
PY
EOF

cat << 'EOF' > "$WDIR/run_af3_1758.sbatch"
#!/bin/bash
#SBATCH --job-name=t1758_af3
#SBATCH --partition=a40,a10
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-17%6
#SBATCH --output=/gpfs/jaeohshin/work/dream/vdjdb_test1858/logs/af3_%A_%a.out
#SBATCH --error=/gpfs/jaeohshin/work/dream/vdjdb_test1858/logs/af3_%A_%a.err
set -euo pipefail

SIF=/gpfs/deepfold/containers/alphafold3.sif
DB=/gpfs/database/af3
WDIR=/gpfs/jaeohshin/work/dream/vdjdb_test1858
S="${SLURM_ARRAY_TASK_ID}"

mkdir -p "$WDIR/jc_${S}"
if [ -d /gpfs/jaeohshin/work/dream/immrep25_af3/fast_bench/jax_cache ] && [ ! -f "$WDIR/jc_${S}/.copied" ]; then
  cp -rn /gpfs/jaeohshin/work/dream/immrep25_af3/fast_bench/jax_cache/* "$WDIR/jc_${S}/" 2>/dev/null || true
  touch "$WDIR/jc_${S}/.copied"
fi

apptainer exec --nv -B /gpfs:/gpfs "$SIF" python /app/alphafold/run_alphafold.py \
  --input_dir="$WDIR/stitched_shards/shard_${S}" \
  --output_dir="$WDIR/out" \
  --db_dir="$DB" \
  --model_dir="$DB" \
  --jax_compilation_cache_dir="$WDIR/jc_${S}" \
  --buckets=512 \
  --num_diffusion_samples=5 \
  --norun_data_pipeline \
  --run_inference \
  --force_output_dir
EOF

MM_JID=$(sbatch --parsable "$WDIR/run_mmseqs_and_stitch.sbatch")
AF_JID=$(sbatch --parsable --dependency=afterok:${MM_JID} "$WDIR/run_af3_1758.sbatch")
echo "Submitted Stage 1 (1,758 test pairs): MMseqs=${MM_JID} -> AF3=${AF_JID}"

