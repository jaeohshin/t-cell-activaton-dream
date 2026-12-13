#!/bin/bash
set -euo pipefail
echo "=== CHECK AF3 EXIT / TIMEOUTS ==="
sacct -j 496004 --format=JobID%14,State%12,Elapsed%12,NodeList%10 | grep -v "\.batch\|\.extern" || true

python3 - <<'PY'
import glob, json, os
from pathlib import Path

wdir = Path("/gpfs/jaeohshin/work/dream/vdjdb_test1858")
stitched = sorted(glob.glob(str(wdir / "stitched_shards" / "shard_*" / "*.json")))
missing = []
for jp in stitched:
    cid = Path(jp).stem
    out_dir = wdir / "out" / cid.lower()
    if not out_dir.exists():
        missing.append(jp)
        continue
    cifs = list(out_dir.glob("*_model.cif")) + list(out_dir.glob("*_sample_*/model.cif"))
    if not cifs:
        missing.append(jp)

print(f"Total stitched: {len(stitched)} | Missing/incomplete AF3: {len(missing)}")
if missing:
    mdir = wdir / "missing_af3_in"
    mdir.mkdir(exist_ok=True)
    for jp in missing:
        dst = mdir / Path(jp).name
        if not dst.exists():
            os.symlink(jp, dst)
    print("Sample missing:", [Path(x).stem for x in missing[:10]])
PY

