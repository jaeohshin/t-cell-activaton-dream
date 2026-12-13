#!/bin/bash
# Reuse/run GPU MMseqs2 (uniref50_gpu) A3Ms -> test showcase3 (templates vs no_templates) + stitch 100-pair inputs on syntax.
set -euo pipefail

VDJ=/gpfs/jaeohshin/work/dream/vdjdb_af3_100
MDIR="$VDJ/mmseqs_bench"
mkdir -p "$MDIR/a3m_out" "$MDIR/logs" "$MDIR/sc_tmpl_in" "$MDIR/sc_notmpl_in" "$MDIR/out" "$MDIR/jax_cache" "$MDIR/stitched_100_notmpl" "$MDIR/stitched_100_tmpl"

cat << 'EOF' > "$MDIR/run_mmseqs_af3_step4.sbatch"
#!/bin/bash
#SBATCH --job-name=mm_af3_sc
#SBATCH --partition=h100,a100,a40,a10
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/mmseqs_bench/logs/sc_%j.out
#SBATCH --error=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/mmseqs_bench/logs/sc_%j.err
set -euo pipefail

VDJ=/gpfs/jaeohshin/work/dream/vdjdb_af3_100
MDIR="$VDJ/mmseqs_bench"
AF3_SIF=/gpfs/deepfold/containers/alphafold3.sif
AF3_DB=/gpfs/database/af3

echo "=== [4] Building showcase3 & 100-pair MMseqs2 AF3 JSONs via qdb.lookup ==="
~/miniforge3/envs/boltz/bin/python - << 'PY'
import json, os, pandas as pd

vdj = "/gpfs/jaeohshin/work/dream/vdjdb_af3_100"
mdir = f"{vdj}/mmseqs_bench"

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

key_to_uid = {}
for ln in open(f"{mdir}/qdb.lookup"):
    parts = ln.strip().split()
    if len(parts) >= 2:
        key_to_uid[parts[0]] = parts[1]

seq_to_a3m = {}
depths = []
for key, uid in key_to_uid.items():
    p = f"{mdir}/a3m_out/{key}.a3m"
    if not os.path.exists(p):
        continue
    seq = uid_to_seq[uid]
    raw = open(p, "rb").read().replace(b"\x00", b"").decode("utf-8", errors="ignore")
    lines = [l for l in raw.splitlines() if l.strip() and not l.startswith("#")]
    if lines and lines[0].startswith(">"):
        lines[0] = ">query"
    else:
        lines = [">query", seq] + lines
    if len(lines) >= 2:
        lines[1] = seq
    a3m_str = "\n".join(lines) + "\n"
    seq_to_a3m[seq] = a3m_str
    depths.append(sum(1 for l in lines if l.startswith(">")))

depths_s = sorted(depths)
print(f"Loaded {len(seq_to_a3m)}/{len(uid_to_seq)} MMseqs2 A3Ms | min={depths_s[0]} med={depths_s[len(depths_s)//2]} max={depths_s[-1]}")

df = pd.read_csv(f"{vdj}/vdjdb_af3_100.csv")

for r in df[df.complex_id.isin(["C5_00263", "C5_00356", "C5_00380"])].itertuples(index=False):
    seqs_tmpl, seqs_notmpl = [], []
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

n_shards = 10
for s in range(n_shards):
    os.makedirs(f"{mdir}/stitched_100_notmpl/shard_{s}", exist_ok=True)
    os.makedirs(f"{mdir}/stitched_100_tmpl/shard_{s}", exist_ok=True)
for i, r in enumerate(df.itertuples(index=False)):
    st, sn = [], []
    for cid, s_str in [("A", r.a_seq), ("B", r.b_seq), ("M", r.mhc_seq)]:
        a3m = seq_to_a3m[s_str]
        st.append({"protein": {"id": cid, "sequence": s_str, "unpairedMsa": a3m, "pairedMsa": ""}})
        sn.append({"protein": {"id": cid, "sequence": s_str, "modifications": [], "unpairedMsa": a3m, "pairedMsa": "", "templates": []}})
    st.append({"protein": {"id": "P", "sequence": r.peptide, "unpairedMsa": "", "pairedMsa": "", "templates": []}})
    sn.append({"protein": {"id": "P", "sequence": r.peptide, "modifications": [], "unpairedMsa": "", "pairedMsa": "", "templates": []}})
    sh = i % n_shards
    with open(f"{mdir}/stitched_100_tmpl/shard_{sh}/{r.complex_id}.json", "w") as fh:
        json.dump({"dialect": "alphafold3", "version": 2, "name": r.complex_id, "modelSeeds": [1], "sequences": st}, fh)
    with open(f"{mdir}/stitched_100_notmpl/shard_{sh}/{r.complex_id}.json", "w") as fh:
        json.dump({"dialect": "alphafold3", "version": 4, "name": r.complex_id, "modelSeeds": [1], "sequences": sn, "bondedAtomPairs": None, "userCCD": None}, fh)
print("Prepared showcase3 + 100-pair MMseqs2 AF3 JSONs")
PY

if [ -d /gpfs/jaeohshin/work/dream/immrep25_af3/fast_bench/jax_cache ] && [ ! -f "$MDIR/jax_cache/.copied" ]; then
  cp -a /gpfs/jaeohshin/work/dream/immrep25_af3/fast_bench/jax_cache/* "$MDIR/jax_cache/" 2>/dev/null || true
  touch "$MDIR/jax_cache/.copied"
fi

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

JID=$(sbatch --parsable "$MDIR/run_mmseqs_af3_step4.sbatch")
echo "Submitted MMseqs2+AF3 step4 job: $JID"

