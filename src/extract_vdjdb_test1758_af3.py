"""
Extract full AF3 confidence + TAPAS geometry + 5-sample 3D ensemble RMSD & chemistry features
for the 1,758 unseen VDJdb test pairs on syntax, and merge with vdjdb_af3_100_mmseqs_features.csv
into the full 1,858-pair test feature table.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

WDIR = "/gpfs/jaeohshin/work/dream/vdjdb_test1858"
PILOT_SCRIPT_DIR = "/gpfs/jaeohshin/work/dream/immrep25_af3/pilot1k"
CSV_IN = f"{WDIR}/vdjdb_test_1758.csv"
CSV_100 = "/gpfs/jaeohshin/work/dream/vdjdb_af3_100/mmseqs_bench/mmseqs100_af3_features.csv"
CSV_OUT_1758 = f"{WDIR}/vdjdb_af3_test1758_mmseqs_features.csv"
CSV_OUT_1858 = f"{WDIR}/vdjdb_af3_test1858_mmseqs_features.csv"

sys.path.insert(0, PILOT_SCRIPT_DIR)
import extract_af3_pilot1k_features as base_ext  # noqa: E402

base_ext.OUT_DIR = f"{WDIR}/out"


def _extract_row(row_dict):
    cid = row_dict["complex_id"]
    if os.path.isdir(f"{base_ext.OUT_DIR}/{cid}"):
        pid = cid
    elif os.path.isdir(f"{base_ext.OUT_DIR}/{cid.lower()}"):
        pid = cid.lower()
    else:
        return None
    mod = dict(row_dict)
    mod["pair_id"] = pid
    try:
        out = base_ext.extract_one_complex(mod)
    except Exception:
        return None
    out["complex_id"] = cid
    out.pop("pair_id", None)
    return out


def main():
    t0 = time.time()
    df = pd.read_csv(CSV_IN)
    rows = df[["complex_id", "a_cdr3_start", "a_cdr3_end", "b_cdr3_start", "b_cdr3_end"]].to_dict("records")
    n_workers = min(48, os.cpu_count() or 16)
    print(f"Extracting AF3+MMseqs2 features for {len(rows)} complexes across 5 samples ({n_workers} workers)...")
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        feats = [r for r in ex.map(_extract_row, rows, chunksize=4) if r is not None]
    fdf = pd.DataFrame(feats)
    cols = ["complex_id"] + [c for c in fdf.columns if c != "complex_id"]
    fdf = fdf[cols]
    fdf.to_csv(CSV_OUT_1758, index=False)
    print(f"Wrote {CSV_OUT_1758} shape={fdf.shape} in {time.time() - t0:.1f}s")

    # Merge with 100-pair mmseqs benchmark if present on syntax
    mm100_p = "/gpfs/jaeohshin/work/dream/vdjdb_af3_100/mmseqs100_af3_features.csv"
    if not os.path.exists(mm100_p):
        mm100_p = CSV_100
    if os.path.exists(mm100_p):
        df100 = pd.read_csv(mm100_p)
        full = pd.concat([df100, fdf], ignore_index=True).drop_duplicates(subset=["complex_id"])
        full.to_csv(CSV_OUT_1858, index=False)
        print(f"Merged {CSV_OUT_1858} shape={full.shape}")


if __name__ == "__main__":
    main()

