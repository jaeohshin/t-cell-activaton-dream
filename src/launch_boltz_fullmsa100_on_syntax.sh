#!/bin/bash
# Run Boltz-2 on the identical 100 VDJdb complexes WITH Full MMseqs2 MSA on TCRa, TCRb, AND MHC
# (reusing the exact 196 MMseqs2 A3Ms generated for AF3) for a 100% apples-to-apples comparison.
set -euo pipefail

VDJ=/gpfs/jaeohshin/work/dream/vdjdb_af3_100
MDIR="$VDJ/mmseqs_bench"
BDIR="$VDJ/boltz_fullmsa"
mkdir -p "$BDIR/a3m" "$BDIR/shards" "$BDIR/out" "$BDIR/logs"

~/miniforge3/envs/boltz/bin/python - << 'PY'
import os, pandas as pd

vdj = "/gpfs/jaeohshin/work/dream/vdjdb_af3_100"
mdir = f"{vdj}/mmseqs_bench"
bdir = f"{vdj}/boltz_fullmsa"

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

seq_to_a3m_path = {}
for key, uid in key_to_uid.items():
    src = f"{mdir}/a3m_out/{key}.a3m"
    if not os.path.exists(src): continue
    seq = uid_to_seq[uid]
    raw = open(src, "rb").read().replace(b"\x00", b"").decode("utf-8", errors="ignore")
    lines = [l for l in raw.splitlines() if l.strip() and not l.startswith("#")]
    if lines and lines[0].startswith(">"):
        lines[0] = ">query"
    else:
        lines = [">query", seq] + lines
    if len(lines) >= 2:
        lines[1] = seq
    dst = f"{bdir}/a3m/{uid}.a3m"
    with open(dst, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    seq_to_a3m_path[seq] = dst

df = pd.read_csv(f"{vdj}/vdjdb_af3_100.csv")
n_shards = 8
for s in range(n_shards):
    os.makedirs(f"{bdir}/shards/shard_{s}", exist_ok=True)

for i, r in enumerate(df.itertuples(index=False)):
    sh = i % n_shards
    yp = f"{bdir}/shards/shard_{sh}/{r.complex_id}.yaml"
    with open(yp, "w") as fh:
        fh.write(
            f"version: 1\nsequences:\n"
            f"  - protein:\n      id: A\n      sequence: {r.a_seq}\n      msa: {seq_to_a3m_path[r.a_seq]}\n"
            f"  - protein:\n      id: B\n      sequence: {r.b_seq}\n      msa: {seq_to_a3m_path[r.b_seq]}\n"
            f"  - protein:\n      id: M\n      sequence: {r.mhc_seq}\n      msa: {seq_to_a3m_path[r.mhc_seq]}\n"
            f"  - protein:\n      id: P\n      sequence: {r.peptide}\n      msa: empty\n"
        )
print(f"Prepared {len(df)} Boltz-2 Full-MSA YAMLs across {n_shards} shards in {bdir}/shards/")
PY

cat << 'EOF' > "$BDIR/run_boltz_fullmsa.sbatch"
#!/bin/bash
#SBATCH --job-name=bz_full100
#SBATCH --partition=a40,a10
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-7%8
#SBATCH --output=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/boltz_fullmsa/logs/bz_%A_%a.out
#SBATCH --error=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/boltz_fullmsa/logs/bz_%A_%a.err
set -euo pipefail
BOLTZ_BIN=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/boltz/bin/boltz
BDIR=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/boltz_fullmsa
S="${SLURM_ARRAY_TASK_ID}"
"$BOLTZ_BIN" predict "$BDIR/shards/shard_${S}" \
  --out_dir "$BDIR/out/shard_${S}" \
  --model boltz2 \
  --recycling_steps 3 \
  --sampling_steps 200 \
  --diffusion_samples 5 \
  --output_format pdb \
  --write_full_pae \
  --num_workers 2
EOF

JID=$(sbatch --parsable "$BDIR/run_boltz_fullmsa.sbatch")
echo "Submitted Boltz-2 Full-MMseqs2-MSA 100-pair job: $JID"

