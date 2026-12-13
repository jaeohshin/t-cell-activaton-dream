"""
Generalized AF3+MMseqs2 feature extractor for any cohort (train_3139, immrep25_pilot1k_mmseqs, etc.).
Imports extract_one_complex from /gpfs/jaeohshin/work/dream/immrep25_af3/pilot1k/extract_af3_pilot1k_features.py.
"""
import argparse
import json
from pathlib import Path
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

PILOT_SCRIPT_DIR = "/gpfs/jaeohshin/work/dream/immrep25_af3/pilot1k"
sys.path.insert(0, PILOT_SCRIPT_DIR)
import extract_af3_pilot1k_features as base_ext  # noqa: E402


def _extract_row(row_dict):
    id_col = row_dict["_id_col"]
    cid = row_dict[id_col]
    if os.path.isdir(f"{base_ext.OUT_DIR}/{cid}"):
        pid = cid
    elif os.path.isdir(f"{base_ext.OUT_DIR}/{cid.lower()}"):
        pid = cid.lower()
    else:
        return None, {"id": cid, "error": "missing output directory"}
    mod = dict(row_dict)
    mod["pair_id"] = pid
    try:
        out = base_ext.extract_one_complex(mod)
    except Exception as exc:
        return None, {"id": cid, "error": repr(exc)}
    if not out or len(out) <= 1:
        return None, {"id": cid, "error": "no sample features"}
    out[id_col] = cid
    if id_col != "pair_id":
        out.pop("pair_id", None)
    return out, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--id-col", default="complex_id")
    ap.add_argument("--workers", type=int, default=48)
    args = ap.parse_args()

    base_ext.OUT_DIR = args.out_dir
    t0 = time.time()
    df = pd.read_csv(args.meta_csv)
    if df[args.id_col].isna().any() or df[args.id_col].duplicated().any():
        raise ValueError("Metadata IDs must be nonempty and unique")
    rows = df[[args.id_col, "a_cdr3_start", "a_cdr3_end", "b_cdr3_start", "b_cdr3_end"]].to_dict("records")
    for r in rows:
        r["_id_col"] = args.id_col

    n_workers = min(args.workers, os.cpu_count() or 16)
    print(f"Extracting AF3 features for {len(rows)} complexes from {args.out_dir} ({n_workers} workers)...")
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        feats, errors = [], []
        for i, (feat, error) in enumerate(ex.map(_extract_row, rows, chunksize=4), 1):
            if error:
                errors.append(error)
            else:
                feats.append(feat)
            if i % 100 == 0:
                print(f"Processed {i}/{len(rows)}; failures={len(errors)}", flush=True)
    Path(args.out_csv + ".audit.json").write_text(json.dumps({"expected": len(rows), "extracted": len(feats), "errors": errors}, indent=2))
    if errors or len(feats) != len(rows):
        raise RuntimeError("Incomplete extraction; inspect audit JSON; final CSV not published")
    fdf = pd.DataFrame(feats)
    cols = [args.id_col] + [c for c in fdf.columns if c != args.id_col]
    fdf = fdf[cols]
    fdf.to_csv(args.out_csv + ".tmp", index=False)
    os.replace(args.out_csv + ".tmp", args.out_csv)
    print(f"Wrote {args.out_csv} shape={fdf.shape} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

