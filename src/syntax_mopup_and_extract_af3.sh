#!/bin/bash
set -euo pipefail
WDIR=/gpfs/jaeohshin/work/dream/vdjdb_test1858
PYTHON=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin/python

rm -rf "$WDIR/missing_af3_in"
mkdir -p "$WDIR/missing_af3_in"

python3 - <<'PY'
import glob, json, os
from pathlib import Path

wdir = Path("/gpfs/jaeohshin/work/dream/vdjdb_test1858")
stitched = sorted(glob.glob(str(wdir / "stitched_shards" / "shard_*" / "*.json")))
missing_valid = []
bad_stop = []
for jp in stitched:
    cid = Path(jp).stem
    od = wdir / "out" / cid
    if not od.exists():
        od = wdir / "out" / cid.lower()
    cifs = list(od.glob("*_model.cif")) if od.exists() else []
    if cifs:
        continue
    d = json.loads(Path(jp).read_text())
    has_bad = any("*" in s["protein"]["sequence"] for s in d["sequences"])
    if has_bad:
        bad_stop.append(cid)
    else:
        missing_valid.append(jp)
        os.symlink(jp, wdir / "missing_af3_in" / Path(jp).name)

print(f"Total: {len(stitched)} | Bad('*' stop codon): {bad_stop} | Valid missing: {len(missing_valid)}")
PY

N_MISS=$(ls "$WDIR/missing_af3_in" | wc -l)
if [ "$N_MISS" -gt 0 ]; then
cat > "$WDIR/run_af3_mopup.sbatch" <<'SB'
#!/bin/bash
#SBATCH --job-name=af3_mopup
#SBATCH --partition=a40,a10
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/jaeohshin/work/dream/vdjdb_test1858/logs/af3_mopup_%j.out
#SBATCH --error=/gpfs/jaeohshin/work/dream/vdjdb_test1858/logs/af3_mopup_%j.err
set -euo pipefail
SIF=/gpfs/deepfold/containers/alphafold3.sif
DB=/gpfs/database/af3
WDIR=/gpfs/jaeohshin/work/dream/vdjdb_test1858
apptainer exec --nv -B /gpfs:/gpfs "$SIF" python /app/alphafold/run_alphafold.py \
  --input_dir="$WDIR/missing_af3_in" \
  --output_dir="$WDIR/out" \
  --db_dir="$DB" \
  --model_dir="$DB" \
  --jax_compilation_cache_dir="$WDIR/jc_1" \
  --buckets=512 \
  --num_diffusion_samples=5 \
  --norun_data_pipeline \
  --run_inference \
  --force_output_dir
SB
sbatch "$WDIR/run_af3_mopup.sbatch"
fi

echo "=== EXTRACTING CURRENT 1,730 + 100 = 1,830 AF3 FEATURES NOW ==="
"$PYTHON" /gpfs/jaeohshin/work/dream/scripts/extract_vdjdb_test1758_af3.py
ls -lh "$WDIR/vdjdb_af3_test1858_mmseqs_features.csv"
wc -l "$WDIR/vdjdb_af3_test1858_mmseqs_features.csv"

