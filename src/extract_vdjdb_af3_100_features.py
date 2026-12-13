"""
Extract full AF3 confidence + TAPAS geometry + 5-sample 3D ensemble RMSD & chemistry features
for the 100-pair MSA-ON AlphaFold 3 benchmark (vdjdb_af3_100) on syntax.
Reuses exact parsing, Kabsch alignment, and pDockQ2 calculations from extract_af3_pilot1k_features.py.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

WDIR = "/gpfs/jaeohshin/work/dream/vdjdb_af3_100"
PILOT_SCRIPT_DIR = "/gpfs/jaeohshin/work/dream/immrep25_af3/pilot1k"
CSV_IN = f"{WDIR}/vdjdb_af3_100.csv"
CSV_OUT = f"{WDIR}/vdjdb_af3_100_features.csv"

sys.path.insert(0, PILOT_SCRIPT_DIR)
import extract_af3_pilot1k_features as base_ext  # noqa: E402

base_ext.OUT_DIR = f"{WDIR}/out"


def _extract_row(row_dict):
    cid = row_dict["complex_id"]
    pid = cid.lower() if os.path.isdir(f"{base_ext.OUT_DIR}/{cid.lower()}") else cid
    mod = dict(row_dict)
    mod["pair_id"] = pid
    out = base_ext.extract_one_complex(mod)
    out["complex_id"] = cid
    out.pop("pair_id", None)
    return out


def main():
    t0 = time.time()
    df = pd.read_csv(CSV_IN)
    rows = df[["complex_id", "a_cdr3_start", "a_cdr3_end", "b_cdr3_start", "b_cdr3_end"]].to_dict("records")
    n_workers = min(32, os.cpu_count() or 8)
    print(f"Extracting MSA-ON AF3 features for {len(rows)} complexes across 5 samples ({n_workers} workers)...")
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        feats = list(ex.map(_extract_row, rows, chunksize=2))
    fdf = pd.DataFrame(feats)
    cols = ["complex_id"] + [c for c in fdf.columns if c != "complex_id"]
    fdf = fdf[cols]
    fdf.to_csv(CSV_OUT, index=False)
    print(f"Wrote {CSV_OUT} shape={fdf.shape} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

