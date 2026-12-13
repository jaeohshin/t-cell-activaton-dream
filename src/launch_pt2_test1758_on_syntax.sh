#!/bin/bash
set -euo pipefail

WDIR=/gpfs/jaeohshin/work/dream/vdjdb_test1858
PT2_DIR="$WDIR/pt2"
mkdir -p "$PT2_DIR/a3m_clean" "$PT2_DIR/shards" "$PT2_DIR/out" "$PT2_DIR/logs"

python3 - <<'PY'
import glob, hashlib, json
from pathlib import Path

wdir = Path("/gpfs/jaeohshin/work/dream/vdjdb_test1858")
pt2_dir = wdir / "pt2"
a3m_dir = pt2_dir / "a3m_clean"
shards_dir = pt2_dir / "shards"

af3_jsons = sorted(glob.glob(str(wdir / "stitched_shards" / "shard_*" / "*.json")))
print(f"Found {len(af3_jsons)} AF3 stitched test JSONs")
assert len(af3_jsons) == 1758, f"Expected 1758 JSONs, found {len(af3_jsons)}"

seq_to_path = {}
jobs = []
for jp in af3_jsons:
    d = json.loads(Path(jp).read_text())
    cid = d["name"]
    pt2_seqs = []
    for blk in d["sequences"]:
        p = blk["protein"]
        seq = p["sequence"]
        if seq not in seq_to_path:
            h = hashlib.md5(seq.encode()).hexdigest()[:12]
            ap = a3m_dir / f"{h}.a3m"
            msa_txt = p.get("unpairedMsa") or f">query\n{seq}\n"
            ap.write_text(msa_txt)
            seq_to_path[seq] = str(ap)
        pt2_seqs.append({
            "proteinChain": {
                "sequence": seq,
                "count": 1,
                "id": [p["id"]],
                "unpairedMsaPath": seq_to_path[seq],
            }
        })
    jobs.append({"name": cid, "modelSeeds": [1], "sequences": pt2_seqs})

# Split into 18 shards (~98 complexes per shard)
n_shards = 18
chunk = (len(jobs) + n_shards - 1) // n_shards
for s in range(n_shards):
    sub = jobs[s * chunk : (s + 1) * chunk]
    (shards_dir / f"shard_{s:02d}.json").write_text(json.dumps(sub))
print(f"Wrote {len(seq_to_path)} clean unique .a3m files and {n_shards} PT2 JSON shards (~{chunk} each).")
PY

cat > "$PT2_DIR/run_pt2_1758.sbatch" <<'SB'
#!/bin/bash
#SBATCH -J pt2_1758
#SBATCH -p h100,a100,h200,a100_pcie
#SBATCH -c 4
#SBATCH -t 04:00:00
#SBATCH --gres=gpu:1
#SBATCH --array=0-17%2
#SBATCH -o /gpfs/jaeohshin/work/dream/vdjdb_test1858/pt2/logs/pt2_%A_%a.out
#SBATCH -e /gpfs/jaeohshin/work/dream/vdjdb_test1858/pt2/logs/pt2_%A_%a.err

set -euo pipefail
PTX_REPO=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/external/Protenix
PYTHON=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin/python
export PROTENIX_ROOT_DIR=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/protenix_root
export PATH="/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin:$PATH"
export PYTHONPATH="$PTX_REPO:${PYTHONPATH:-}"
export LAYERNORM_TYPE=torch

SID=$(printf "%02d" "${SLURM_ARRAY_TASK_ID}")
SHARD_JSON="/gpfs/jaeohshin/work/dream/vdjdb_test1858/pt2/shards/shard_${SID}.json"
cd "$PTX_REPO"
T0=$(date +%s)
"$PYTHON" "$PTX_REPO/runner/inference.py" \
    --model_name protenix-v2 \
    --input_json_path "$SHARD_JSON" \
    --dump_dir /gpfs/jaeohshin/work/dream/vdjdb_test1858/pt2/out \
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
echo "PT2_1758_SHARD_${SID}_ELAPSED=$((T1-T0))s"
SB

sbatch "$PT2_DIR/run_pt2_1758.sbatch"
squeue -u jaeohshin -o "%.12i %.10j %.4t %.8M %.10R %.20E"

