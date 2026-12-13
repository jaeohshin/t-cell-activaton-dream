#!/bin/bash
set -euo pipefail

BASE=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100
mkdir -p "$BASE/inputs" "$BASE/smoke_out" "$BASE/logs"

python3 - <<'PY'
import glob, json, os
from pathlib import Path

mm_dir = Path("/gpfs/jaeohshin/work/dream/vdjdb_af3_100/mmseqs_bench")
# Map fasta header -> sequence
seq_by_hdr = {}
cur_h = None
cur_s = []
for line in Path("/gpfs/jaeohshin/work/dream/vdjdb_af3_100/unique_chains.fasta").read_text().splitlines():
    if line.startswith(">"):
        if cur_h is not None:
            seq_by_hdr[cur_h] = "".join(cur_s)
        cur_h = line[1:].strip().split()[0]
        cur_s = []
    else:
        cur_s.append(line.strip())
if cur_h is not None:
    seq_by_hdr[cur_h] = "".join(cur_s)

# Map header -> a3m path from qdb.lookup
seq_to_a3m = {}
for line in (mm_dir / "qdb.lookup").read_text().splitlines():
    parts = line.strip().split("\t")
    if len(parts) >= 2:
        idx, hdr = parts[0], parts[1]
        seq = seq_by_hdr.get(hdr)
        a3m = mm_dir / "a3m_out" / f"{idx}.a3m"
        if seq and a3m.exists():
            seq_to_a3m[seq] = str(a3m)

print(f"Mapped {len(seq_to_a3m)} unique chain sequences to MMseqs2 a3m files")

# Build Protenix2 native JSONs for all 100 complexes from stitched_100_notmpl
jsons = sorted(glob.glob(str(mm_dir / "stitched_100_notmpl" / "shard_*" / "*.json")))
assert len(jsons) == 100, f"Expected 100 jsons, found {len(jsons)}"

out_jobs = []
fallback_chains = []
extra_dir = Path("/gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/extra_a3m")
extra_dir.mkdir(parents=True, exist_ok=True)
for jp in jsons:
    d = json.load(open(jp))
    cid = d["name"]
    pt2_seqs = []
    for blk in d["sequences"]:
        p = blk["protein"]
        seq = p["sequence"]
        a3m_path = seq_to_a3m.get(seq)
        pc = {"sequence": seq, "count": 1, "id": [p["id"]]}
        if a3m_path:
            pc["unpairedMsaPath"] = a3m_path
        else:
            fallback_chains.append((cid, p["id"], len(seq)))
            msa_txt = p.get("unpairedMsa") or f">query\n{seq}\n"
            ep = extra_dir / f"{cid}_{p['id']}.a3m"
            ep.write_text(msa_txt)
            pc["unpairedMsaPath"] = str(ep)
        pt2_seqs.append({"proteinChain": pc})
    job = {
        "name": cid,
        "modelSeeds": [1],
        "sequences": pt2_seqs,
    }
    Path(f"/gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/inputs/{cid}.json").write_text(
        json.dumps([job], indent=2)
    )
    out_jobs.append(job)

print(f"Fallback query-only a3m chains: {len(fallback_chains)} sample={fallback_chains[:5]}")

# Write 2 shards of 50 jobs for 2-GPU batch run later
for si in range(2):
    chunk = out_jobs[si*50:(si+1)*50]
    Path(f"/gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/shard_{si}.json").write_text(
        json.dumps(chunk, indent=2)
    )
print("Wrote 100 individual JSONs and 2x50 bulk JSON shards.")
PY

cat > "$BASE/run_pt2_smoke.sbatch" <<'SB'
#!/bin/bash
#SBATCH -J pt2_smoke
#SBATCH -p h100,a100,h200,a100_pcie
#SBATCH -c 4
#SBATCH -t 00:30:00
#SBATCH --gres=gpu:1
#SBATCH -o /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/logs/smoke.%j.out
#SBATCH -e /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/logs/smoke.%j.err

set -euo pipefail
REPO=/gpfs/deepfold/casp/casp17/Bio-TRT
CHECKPOINT_DIR=/gpfs/deepfold/casp/casp17/checkpoints
PYTHON="$REPO/.venv-jax/bin/python"
export PYTHONPATH="$REPO/models/protenix:$REPO/thirdparty:$REPO:${PYTHONPATH:-}"
export JAX_COMPILATION_CACHE_DIR=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/jax_cache
mkdir -p "$JAX_COMPILATION_CACHE_DIR"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.65
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export BIO_TRT_JAX_TOKAMAX=0
export BIO_TRT_JAX_CUEQ=1
export BIO_TRT_JAX_PAIRFORMER_SCAN=1
export BIO_TRT_JAX_TOKEN_TRANSFORMER_SCAN=1
export BIO_TRT_JAX_ATTENTION_IMPL=auto

cd "$REPO"
T0=$(date +%s)
"$PYTHON" "$REPO/protenix/inference_jax.py" \
    --jax_dtype bf16 \
    --jax_variant v2 \
    --jax_cache_dir "$JAX_COMPILATION_CACHE_DIR" \
    --model_name protenix-v2 \
    --input_json_path /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/inputs/C5_00263.json \
    --dump_dir /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/smoke_out \
    --load_checkpoint_dir "$CHECKPOINT_DIR" \
    --use_template false \
    --use_msa true \
    --use_seeds_in_json true \
    --cycle 10 \
    --triangle_attention torch \
    --triangle_multiplicative torch
T1=$(date +%s)
echo "SMOKE_ELAPSED=$((T1-T0))s"
find /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/smoke_out -maxdepth 5 | head -n 40
SB

sbatch "$BASE/run_pt2_smoke.sbatch"
squeue -u jaeohshin -o "%.10i %.12j %.6t %.8M %.10R %.20E"
