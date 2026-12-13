#!/bin/bash
rm -rf /gpfs/jaeohshin/work/dream/vdjdb_test1858/missing_af3_in
ls -la /gpfs/jaeohshin/work/dream/vdjdb_test1858/out/c5_00001* 2>/dev/null || ls /gpfs/jaeohshin/work/dream/vdjdb_test1858/out/ | head -n 5
echo "=== LOG AF3_496004_1.ERR ==="
tail -n 30 /gpfs/jaeohshin/work/dream/vdjdb_test1858/logs/af3_496004_1.err 2>/dev/null || true

python3 - <<'PY'
import glob, os
from pathlib import Path

wdir = Path("/gpfs/jaeohshin/work/dream/vdjdb_test1858")
stitched = sorted(glob.glob(str(wdir / "stitched_shards" / "shard_*" / "*.json")))
missing = []
for jp in stitched:
    cid = Path(jp).stem.lower()
    od = wdir / "out" / cid
    # AF3 writes <cid>_model.cif inside out/<cid>/
    cifs = list(od.glob("*_model.cif")) if od.exists() else []
    if not cifs:
        missing.append(jp)
print(f"Total stitched: {len(stitched)} | Actual missing/incomplete: {len(missing)}")
mdir = wdir / "missing_af3_in"
mdir.mkdir(exist_ok=True)
for jp in missing:
    os.symlink(jp, mdir / Path(jp).name)
print("Missing IDs:", [Path(x).stem for x in missing])
PY

