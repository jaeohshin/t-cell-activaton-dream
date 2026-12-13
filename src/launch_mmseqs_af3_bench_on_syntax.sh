#!/bin/bash
# Fast benchmark on syntax:
#   1. GPU MMseqs2 (uniref50_gpu) across ALL 196 unique chains (~1-3 min)
#   2. Build AF3 JSONs for showcase3 (C5_00263 POS, C5_00356 NEG, C5_00380 NEG)
#      testing both mmseqs+templates (6s hmmsearch, zero jackhmmer) and mmseqs+no_templates
#   3. Run AF3 inference on those 6 inputs right away & stitch 100-pair mmseqs inputs.
set -euo pipefail

VDJ=/gpfs/jaeohshin/work/dream/vdjdb_af3_100
MDIR="$VDJ/mmseqs_bench"
mkdir -p "$MDIR/a3m_out" "$MDIR/logs" "$MDIR/sc_tmpl_in" "$MDIR/sc_notmpl_in" "$MDIR/out" "$MDIR/jax_cache" "$MDIR/stitched_100"

cat << 'EOF' > "$MDIR/run_mmseqs_af3.sbatch"
#!/bin/bash
#SBATCH --job-name=mm_af3_test
#SBATCH --partition=h100,a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/mmseqs_bench/logs/mm_%j.out
#SBATCH --error=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/mmseqs_bench/logs/mm_%j.err
set -euo pipefail

VDJ=/gpfs/jaeohshin/work/dream/vdjdb_af3_100
MDIR="$VDJ/mmseqs_bench"
CF_SIF=/gpfs/deepfold/containers/colabfold.sif
AF3_SIF=/gpfs/deepfold/containers/alphafold3.sif
AF3_DB=/gpfs/database/af3
UNI50_GPU=/gpfs/database/mmseqs_uniref50/uniref50_gpu

rm -rf "$MDIR/qdb"* "$MDIR/res"* "$MDIR/msa_db"* "$MDIR/tmp_mm" "$MDIR/a3m_out/"*
mkdir -p "$MDIR/tmp_mm" "$MDIR/a3m_out"

T0=$(date +%s)
echo "=== [1] Creating MMseqs query DB for 196 unique chains ==="
apptainer exec -B /gpfs:/gpfs "$CF_SIF" mmseqs createdb "$VDJ/unique_chains.fasta" "$MDIR/qdb" --shuffle 0

echo "=== [2] Running GPU MMseqs2 search against uniref50_gpu ==="
if ! apptainer exec --nv -B /gpfs:/gpfs "$CF_SIF" mmseqs search \
  "$MDIR/qdb" "$UNI50_GPU" "$MDIR/res" "$MDIR/tmp_mm" \
  --gpu 1 --prefilter-mode 1 -e 0.1 --max-seqs 10000 --threads 16; then
  echo "GPU search fallback -> CPU mmap on uniref50"
  rm -rf "$MDIR/res"* "$MDIR/tmp_mm"/*
  apptainer exec -B /gpfs:/gpfs "$CF_SIF" mmseqs search \
    "$MDIR/qdb" /gpfs/database/mmseqs_uniref50/uniref50 "$MDIR/res" "$MDIR/tmp_mm" \
    --db-load-mode 2 -s 5.7 -e 0.1 --max-seqs 10000 --threads 16
fi

echo "=== [3] Converting results -> filtered A3M ==="
apptainer exec -B /gpfs:/gpfs "$CF_SIF" mmseqs result2msa \
  "$MDIR/qdb" "$UNI50_GPU" "$MDIR/res" "$MDIR/msa_db" \
  --msa-format-mode 5 --filter-msa 1 --max-seq-id 0.9 --diff 1000 --threads 16
apptainer exec -B /gpfs:/gpfs "$CF_SIF" mmseqs unpackdb \
  "$MDIR/msa_db" "$MDIR/a3m_out" --unpack-name-mode 1 --unpack-suffix .a3m

T1=$(date +%s)
echo "=== MMseqs2 196-chain search + A3M conversion took $((T1 - T0))s ==="
ls "$MDIR/a3m_out" | wc -l

echo "=== [4] Building showcase3 & 100-pair MMseqs2 AF3 JSONs ==="
~/miniforge3/envs/boltz/bin/python - << 'PY'
import json, os, pandas as pd

vdj = "/gpfs/jaeohshin/work/dream/vdjdb_af3_100"
mdir = f"{vdj}/mmseqs_bench"

# Load fasta mapping uid -> seq
uid_to_seq = {}
cur, buf = None, []
for ln in open(f"{vdj}/unique_chains.fasta"):
    ln = ln.strip()
    if not ln: continue
    if ln.startswith(">"):
        if cur: uid_to_seq[cur] = "".join(buf)
        cur = ln[1:]; buf = []
    else:
        buf.append(ln)
if cur: uid_to_seq[cur] = "".join(buf)

seq_to_a3m = {}
depths = []
for uid, seq in uid_to_seq.items():
    p = f"{mdir}/a3m_out/{uid}.a3m"
    if not os.path.exists(p):
        continue
    raw = open(p, "rb").read().replace(b"\x00", b"").decode("utf-8", errors="ignore")
    lines = [l for l in raw.splitlines() if l.strip() and not l.startswith("#")]
    # Ensure exact AF3-clean A3M starting with >query
    if lines and lines[0].startswith(">"):
        lines[0] = ">query"
    else:
        lines = [">query", seq] + lines
    # Verify query sequence matches
    if len(lines) >= 2 and lines[1].strip() != seq:
        lines[1] = seq
    a3m_str = "\n".join(lines) + "\n"
    seq_to_a3m[seq] = a3m_str
    depths.append(sum(1 for l in lines if l.startswith(">")))

print(f"Loaded {len(seq_to_a3m)}/{len(uid_to_seq)} MMseqs2 A3Ms | median_depth={sorted(depths)[len(depths)//2] if depths else 0}")

df = pd.read_csv(f"{vdj}/vdjdb_af3_100.csv")

# Build showcase3 inputs in two modes: templates=None (data pipeline runs 6s hmmsearch only) vs templates=[]
for r in df[df.complex_id.isin(["C5_00263", "C5_00356", "C5_00380"])].itertuples(index=False):
    seqs_tmpl = []
    seqs_notmpl = []
    for cid, s_str in [("A", r.a_seq), ("B", r.b_seq), ("M", r.mhc_seq)]:
        a3m = seq_to_a3m[s_str]
        seqs_tmpl.append({"protein": {"id": cid, "sequence": s_str, "unpairedMsa": a3m, "pairedMsa": ""}})
        seqs_notmpl.append({"protein": {"id": cid, "sequence": s_str, "modifications": [], "unpairedMsa": a3m, "pairedMsa": "", "templates": []}})
    seqs_tmpl.append({"protein": {"id": "P", "sequence": r.peptide, "unpairedMsa": "", "pairedMsa": "", "templates": []}})
    seqs_notmpl.append({"protein": {"id": "P", "sequence": r.peptide, "modifications": [], "unpairedMsa": "", "pairedMsa": "", "templates": []}})

    with open(f"{mdir}/sc_tmpl_in/{r.complex_id}_mm_tmpl.json", "w") as fh:
        json.dump({"dialect": "alphafold3", "version": 2, "name": f"{r.complex_id}_mm_tmpl", "modelSeeds": [1], "sequences": seqs_tmpl}, fh)
    with open(f"{mdir}/sc_notmpl_in/{r.complex_id}_mm_notmpl.json", "w") as fh:
        json.dump({"dialect": "alphafold3", "version": 4, "name": f"{r.complex_id}_mm_notmpl", "modelSeeds": [1], "sequences": seqs_notmpl, "bondedAtomPairs": None, "userCCD": None}, fh)

# Build 100-pair sharded inputs (templates=None so hmmsearch runs cleanly if launched)
n_shards = 10
for s in range(n_shards):
    os.makedirs(f"{mdir}/stitched_100/shard_{s}", exist_ok=True)
for i, r in enumerate(df.itertuples(index=False)):
    seqs = []
    for cid, s_str in [("A", r.a_seq), ("B", r.b_seq), ("M", r.mhc_seq)]:
        seqs.append({"protein": {"id": cid, "sequence": s_str, "unpairedMsa": seq_to_a3m[s_str], "pairedMsa": ""}})
    seqs.append({"protein": {"id": "P", "sequence": r.peptide, "unpairedMsa": "", "pairedMsa": "", "templates": []}})
    with open(f"{mdir}/stitched_100/shard_{i % n_shards}/{r.complex_id}.json", "w") as fh:
        json.dump({"dialect": "alphafold3", "version": 2, "name": r.complex_id, "modelSeeds": [1], "sequences": seqs}, fh)
print("Prepared showcase3 + 100-pair MMseqs2 AF3 JSONs")
PY

echo "=== [5] Running AF3 inference: MMseqs2 + 6s PDB templates (zero jackhmmer) ==="
T2=$(date +%s)
apptainer exec --nv -B /gpfs:/gpfs "$AF3_SIF" python /app/alphafold/run_alphafold.py \
  --input_dir="$MDIR/sc_tmpl_in" \
  --output_dir="$MDIR/out" \
  --db_dir="$AF3_DB" \
  --model_dir="$AF3_DB" \
  --jax_compilation_cache_dir="$MDIR/jax_cache" \
  --buckets=512 \
  --num_diffusion_samples=5 \
  --run_data_pipeline \
  --run_inference \
  --force_output_dir
T3=$(date +%s)
echo "=== AF3 MMseqs2+templates 3 complexes took $((T3 - T2))s ==="

echo "=== [6] Running AF3 inference: MMseqs2 + NO templates ==="
T4=$(date +%s)
apptainer exec --nv -B /gpfs:/gpfs "$AF3_SIF" python /app/alphafold/run_alphafold.py \
  --input_dir="$MDIR/sc_notmpl_in" \
  --output_dir="$MDIR/out" \
  --db_dir="$AF3_DB" \
  --model_dir="$AF3_DB" \
  --jax_compilation_cache_dir="$MDIR/jax_cache" \
  --buckets=512 \
  --num_diffusion_samples=5 \
  --norun_data_pipeline \
  --run_inference \
  --force_output_dir
T5=$(date +%s)
echo "=== AF3 MMseqs2+no_templates 3 complexes took $((T5 - T4))s ==="
EOF

JID=$(sbatch --parsable "$MDIR/run_mmseqs_af3.sbatch")
echo "Submitted MMseqs2+AF3 fast benchmark job: $JID"

