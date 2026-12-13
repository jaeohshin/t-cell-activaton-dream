#!/bin/bash
set -euo pipefail

TR_DIR=/gpfs/jaeohshin/work/dream/vdjdb_train3139
IM_DIR=/gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs
mkdir -p "$TR_DIR/a3m_out" "$TR_DIR/af3_shards" "$TR_DIR/pt2_a3m" "$TR_DIR/pt2_shards" "$TR_DIR/pt2_out" "$TR_DIR/af3_out" "$TR_DIR/logs"
mkdir -p "$IM_DIR/a3m_out" "$IM_DIR/af3_shards" "$IM_DIR/pt2_a3m" "$IM_DIR/pt2_shards" "$IM_DIR/pt2_out" "$IM_DIR/af3_out" "$IM_DIR/logs"
cp /gpfs/jaeohshin/work/dream/scripts/vdjdb_train_3139.csv "$TR_DIR/"
cp /gpfs/jaeohshin/work/dream/scripts/vdjdb_train3139_unique_chains.fasta "$TR_DIR/"
cp /gpfs/jaeohshin/work/dream/scripts/immrep25_pilot1k.csv "$IM_DIR/"
cp /gpfs/jaeohshin/work/dream/scripts/immrep25_pilot1k_unique_chains.fasta "$IM_DIR/"

cat << 'EOF' > "$TR_DIR/run_mmseqs_stitch_tr3139.sbatch"
#!/bin/bash
#SBATCH --job-name=tr3139_mm
#SBATCH --partition=h100,a100,a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/jaeohshin/work/dream/vdjdb_train3139/logs/mm_%j.out
#SBATCH --error=/gpfs/jaeohshin/work/dream/vdjdb_train3139/logs/mm_%j.err
set -euo pipefail

WDIR=/gpfs/jaeohshin/work/dream/vdjdb_train3139
CF_SIF=/gpfs/deepfold/containers/colabfold.sif
UNI50_GPU=/gpfs/database/mmseqs_uniref50/uniref50_gpu

rm -rf "$WDIR/qdb"* "$WDIR/res"* "$WDIR/msa_db"* "$WDIR/tmp_mm" "$WDIR/a3m_out/"*
mkdir -p "$WDIR/tmp_mm" "$WDIR/a3m_out"

T0=$(date +%s)
apptainer exec -B /gpfs:/gpfs "$CF_SIF" mmseqs createdb "$WDIR/vdjdb_train3139_unique_chains.fasta" "$WDIR/qdb" --shuffle 0
if ! apptainer exec --nv -B /gpfs:/gpfs "$CF_SIF" mmseqs search \
  "$WDIR/qdb" "$UNI50_GPU" "$WDIR/res" "$WDIR/tmp_mm" \
  --gpu 1 --prefilter-mode 1 -e 0.1 --max-seqs 10000 --threads 16; then
  rm -rf "$WDIR/res"* "$WDIR/tmp_mm"/*
  apptainer exec -B /gpfs:/gpfs "$CF_SIF" mmseqs search \
    "$WDIR/qdb" /gpfs/database/mmseqs_uniref50/uniref50 "$WDIR/res" "$WDIR/tmp_mm" \
    --db-load-mode 2 -s 5.7 -e 0.1 --max-seqs 10000 --threads 16
fi
apptainer exec -B /gpfs:/gpfs "$CF_SIF" mmseqs result2msa \
  "$WDIR/qdb" "$UNI50_GPU" "$WDIR/res" "$WDIR/msa_db" \
  --msa-format-mode 5 --filter-msa 1 --max-seq-id 0.9 --diff 1000 --threads 16
apptainer exec -B /gpfs:/gpfs "$CF_SIF" mmseqs unpackdb \
  "$WDIR/msa_db" "$WDIR/a3m_out" --unpack-name-mode 1 --unpack-suffix .a3m
rm -rf "$WDIR/tmp_mm" "$WDIR/res"* "$WDIR/msa_db"*
T1=$(date +%s)
echo "MMSEQS_TR3139_ELAPSED=$((T1-T0))s"

~/miniforge3/envs/boltz/bin/python - << 'PY'
import hashlib, json, os, pandas as pd
from pathlib import Path

wdir = "/gpfs/jaeohshin/work/dream/vdjdb_train3139"
uid_to_seq = {}
cur, buf = None, []
for ln in open(f"{wdir}/vdjdb_train3139_unique_chains.fasta"):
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
seq_to_path = {}
for key, uid in key_to_uid.items():
    p = f"{wdir}/a3m_out/{key}.a3m"
    seq = uid_to_seq[uid]
    if os.path.exists(p):
        raw = open(p, "rb").read().replace(b"\x00", b"").decode("utf-8", errors="ignore")
        lines = [l for l in raw.splitlines() if l.strip() and not l.startswith("#")]
        if lines and lines[0].startswith(">"):
            lines[0] = ">query"
        else:
            lines = [">query", seq] + lines
        if len(lines) >= 2:
            lines[1] = seq
        txt = "\n".join(lines) + "\n"
    else:
        txt = f">query\n{seq}\n"
    seq_to_a3m[seq] = txt
    h = hashlib.md5(seq.encode()).hexdigest()[:12]
    ap = f"{wdir}/pt2_a3m/{h}.a3m"
    Path(ap).write_text(txt)
    seq_to_path[seq] = ap

df = pd.read_csv(f"{wdir}/vdjdb_train_3139.csv")
# AF3 24 shards
n_af3 = 24
for s in range(n_af3):
    os.makedirs(f"{wdir}/af3_shards/shard_{s}", exist_ok=True)
# PT2 32 shards
n_pt2 = 32
pt2_buckets = [[] for _ in range(n_pt2)]

for i, r in enumerate(df.itertuples(index=False)):
    af_seqs, pt_seqs = [], []
    for cid, s_str in [("A", r.a_seq), ("B", r.b_seq), ("M", r.mhc_seq)]:
        txt = seq_to_a3m.get(s_str, f">query\n{s_str}\n")
        ap = seq_to_path.get(s_str)
        if ap is None:
            h = hashlib.md5(s_str.encode()).hexdigest()[:12]
            ap = f"{wdir}/pt2_a3m/{h}.a3m"
            Path(ap).write_text(txt)
            seq_to_path[s_str] = ap
        af_seqs.append({"protein": {"id": cid, "sequence": s_str, "modifications": [], "unpairedMsa": txt, "pairedMsa": "", "templates": []}})
        pt_seqs.append({"proteinChain": {"sequence": s_str, "count": 1, "id": [cid], "unpairedMsaPath": ap}})
    af_seqs.append({"protein": {"id": "P", "sequence": r.peptide, "modifications": [], "unpairedMsa": "", "pairedMsa": "", "templates": []}})
    pt_seqs.append({"proteinChain": {"sequence": r.peptide, "count": 1, "id": ["P"], "unpairedMsaPath": f">query\n{r.peptide}\n"}})
    # Wait: PT2 requires file path or omit unpairedMsaPath for peptide! Put minimal peptide a3m file:
    pep_h = hashlib.md5(r.peptide.encode()).hexdigest()[:12]
    pep_ap = f"{wdir}/pt2_a3m/pep_{pep_h}.a3m"
    if not os.path.exists(pep_ap):
        Path(pep_ap).write_text(f">query\n{r.peptide}\n")
    pt_seqs[-1]["proteinChain"]["unpairedMsaPath"] = pep_ap

    with open(f"{wdir}/af3_shards/shard_{i % n_af3}/{r.complex_id}.json", "w") as fh:
        json.dump({"dialect": "alphafold3", "version": 4, "name": r.complex_id, "modelSeeds": [1], "sequences": af_seqs, "bondedAtomPairs": None, "userCCD": None}, fh)
    pt2_buckets[i % n_pt2].append({"name": r.complex_id, "modelSeeds": [1], "sequences": pt_seqs})

for s, sub in enumerate(pt2_buckets):
    Path(f"{wdir}/pt2_shards/shard_{s:02d}.json").write_text(json.dumps(sub))
print(f"Stitched TR3139: {len(df)} pairs -> {n_af3} AF3 shards, {n_pt2} PT2 shards, {len(seq_to_path)} unique A3Ms")
PY
EOF

cat << 'EOF' > "$IM_DIR/run_mmseqs_stitch_im1k.sbatch"
#!/bin/bash
#SBATCH --job-name=im1k_mm
#SBATCH --partition=h100,a100,a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=/gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/logs/mm_%j.out
#SBATCH --error=/gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs/logs/mm_%j.err
set -euo pipefail

WDIR=/gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs
CF_SIF=/gpfs/deepfold/containers/colabfold.sif
UNI50_GPU=/gpfs/database/mmseqs_uniref50/uniref50_gpu

rm -rf "$WDIR/qdb"* "$WDIR/res"* "$WDIR/msa_db"* "$WDIR/tmp_mm" "$WDIR/a3m_out/"*
mkdir -p "$WDIR/tmp_mm" "$WDIR/a3m_out"

T0=$(date +%s)
apptainer exec -B /gpfs:/gpfs "$CF_SIF" mmseqs createdb "$WDIR/immrep25_pilot1k_unique_chains.fasta" "$WDIR/qdb" --shuffle 0
if ! apptainer exec --nv -B /gpfs:/gpfs "$CF_SIF" mmseqs search \
  "$WDIR/qdb" "$UNI50_GPU" "$WDIR/res" "$WDIR/tmp_mm" \
  --gpu 1 --prefilter-mode 1 -e 0.1 --max-seqs 10000 --threads 16; then
  rm -rf "$WDIR/res"* "$WDIR/tmp_mm"/*
  apptainer exec -B /gpfs:/gpfs "$CF_SIF" mmseqs search \
    "$WDIR/qdb" /gpfs/database/mmseqs_uniref50/uniref50 "$WDIR/res" "$WDIR/tmp_mm" \
    --db-load-mode 2 -s 5.7 -e 0.1 --max-seqs 10000 --threads 16
fi
apptainer exec -B /gpfs:/gpfs "$CF_SIF" mmseqs result2msa \
  "$WDIR/qdb" "$UNI50_GPU" "$WDIR/res" "$WDIR/msa_db" \
  --msa-format-mode 5 --filter-msa 1 --max-seq-id 0.9 --diff 1000 --threads 16
apptainer exec -B /gpfs:/gpfs "$CF_SIF" mmseqs unpackdb \
  "$WDIR/msa_db" "$WDIR/a3m_out" --unpack-name-mode 1 --unpack-suffix .a3m
rm -rf "$WDIR/tmp_mm" "$WDIR/res"* "$WDIR/msa_db"*
T1=$(date +%s)
echo "MMSEQS_IM1K_ELAPSED=$((T1-T0))s"

~/miniforge3/envs/boltz/bin/python - << 'PY'
import hashlib, json, os, pandas as pd
from pathlib import Path

wdir = "/gpfs/jaeohshin/work/dream/immrep25_pilot1k_mmseqs"
uid_to_seq = {}
cur, buf = None, []
for ln in open(f"{wdir}/immrep25_pilot1k_unique_chains.fasta"):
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
seq_to_path = {}
for key, uid in key_to_uid.items():
    p = f"{wdir}/a3m_out/{key}.a3m"
    seq = uid_to_seq[uid]
    if os.path.exists(p):
        raw = open(p, "rb").read().replace(b"\x00", b"").decode("utf-8", errors="ignore")
        lines = [l for l in raw.splitlines() if l.strip() and not l.startswith("#")]
        if lines and lines[0].startswith(">"):
            lines[0] = ">query"
        else:
            lines = [">query", seq] + lines
        if len(lines) >= 2:
            lines[1] = seq
        txt = "\n".join(lines) + "\n"
    else:
        txt = f">query\n{seq}\n"
    seq_to_a3m[seq] = txt
    h = hashlib.md5(seq.encode()).hexdigest()[:12]
    ap = f"{wdir}/pt2_a3m/{h}.a3m"
    Path(ap).write_text(txt)
    seq_to_path[seq] = ap

df = pd.read_csv(f"{wdir}/immrep25_pilot1k.csv")
n_af3 = 10
for s in range(n_af3):
    os.makedirs(f"{wdir}/af3_shards/shard_{s}", exist_ok=True)
n_pt2 = 10
pt2_buckets = [[] for _ in range(n_pt2)]

for i, r in enumerate(df.itertuples(index=False)):
    af_seqs, pt_seqs = [], []
    for cid, s_str in [("A", r.tcra_trimmed), ("B", r.tcrb_trimmed), ("M", r.hla_trimmed)]:
        txt = seq_to_a3m.get(s_str, f">query\n{s_str}\n")
        ap = seq_to_path.get(s_str)
        if ap is None:
            h = hashlib.md5(s_str.encode()).hexdigest()[:12]
            ap = f"{wdir}/pt2_a3m/{h}.a3m"
            Path(ap).write_text(txt)
            seq_to_path[s_str] = ap
        af_seqs.append({"protein": {"id": cid, "sequence": s_str, "modifications": [], "unpairedMsa": txt, "pairedMsa": "", "templates": []}})
        pt_seqs.append({"proteinChain": {"sequence": s_str, "count": 1, "id": [cid], "unpairedMsaPath": ap}})
    pep_h = hashlib.md5(r.peptide.encode()).hexdigest()[:12]
    pep_ap = f"{wdir}/pt2_a3m/pep_{pep_h}.a3m"
    if not os.path.exists(pep_ap):
        Path(pep_ap).write_text(f">query\n{r.peptide}\n")
    af_seqs.append({"protein": {"id": "P", "sequence": r.peptide, "modifications": [], "unpairedMsa": "", "pairedMsa": "", "templates": []}})
    pt_seqs.append({"proteinChain": {"sequence": r.peptide, "count": 1, "id": ["P"], "unpairedMsaPath": pep_ap}})

    with open(f"{wdir}/af3_shards/shard_{i % n_af3}/{r.pair_id}.json", "w") as fh:
        json.dump({"dialect": "alphafold3", "version": 4, "name": r.pair_id, "modelSeeds": [1], "sequences": af_seqs, "bondedAtomPairs": None, "userCCD": None}, fh)
    pt2_buckets[i % n_pt2].append({"name": r.pair_id, "modelSeeds": [1], "sequences": pt_seqs})

for s, sub in enumerate(pt2_buckets):
    Path(f"{wdir}/pt2_shards/shard_{s:02d}.json").write_text(json.dumps(sub))
print(f"Stitched IM1K: {len(df)} pairs -> {n_af3} AF3 shards, {n_pt2} PT2 shards, {len(seq_to_path)} unique A3Ms")
PY
EOF

sbatch "$TR_DIR/run_mmseqs_stitch_tr3139.sbatch"
sbatch "$IM_DIR/run_mmseqs_stitch_im1k.sbatch"
squeue -u jaeohshin -o "%.12i %.10j %.4t %.8M %.10R"
