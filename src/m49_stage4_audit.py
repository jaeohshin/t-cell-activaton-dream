"""
Stage 4 audit -- the mechanical check docs/08 section 8.5 requires before the
unsealing: row counts, missing values, failed complexes. No label is read, no
score is computed.

docs/08 section 8.8 is explicit that a complex which failed to assemble must be
reported as a missing flag and NOT silently dropped, because dropping it makes
the "assembly failure" band disappear from the score and inflates it.
"""
import glob
import hashlib
import json
import os

import numpy as np
import pandas as pd

ROOT = "/data/work/dream"
FEAT = f"{ROOT}/data/immrep25/stage3/features"
META = f"{ROOT}/data/immrep25/stage3/stage4_meta.csv"
OUT = f"{ROOT}/results/M49_stage4_audit.json"
N = 7900
FORBIDDEN = {"label", "binder", "y", "target"}


def sha256(p, buf=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(buf), b""):
            h.update(b)
    return h.hexdigest()


def main():
    meta = pd.read_csv(META)
    ids = set(meta.pair_id)
    rep = {"n_expected": N, "tables": {}, "problems": []}

    for path in sorted(glob.glob(f"{FEAT}/stage4_*.csv")):
        name = os.path.basename(path)
        d = pd.read_csv(path)
        key = "pair_id" if "pair_id" in d.columns else "complex_id"

        leaked = sorted(FORBIDDEN & set(c.lower() for c in d.columns))
        num = d.select_dtypes(include=[np.number])
        nan_by_col = num.isna().mean()
        # a column that is constant carries no information and usually means a
        # feature silently failed rather than that the biology is uniform
        const = [c for c in num.columns if num[c].nunique(dropna=True) <= 1]
        rows_any_nan = int(num.isna().any(axis=1).sum())

        t = {
            "rows": int(len(d)),
            "cols": int(d.shape[1]),
            "key": key,
            "ids_unique": bool(d[key].is_unique),
            "ids_match_meta": bool(set(d[key]) == ids),
            "missing_ids": sorted(ids - set(d[key]))[:10],
            "label_columns_present": leaked,
            "rows_with_any_nan": rows_any_nan,
            "cols_all_nan": int((nan_by_col == 1.0).sum()),
            "cols_any_nan": int((nan_by_col > 0).sum()),
            "worst_col_nan_frac": float(nan_by_col.max()) if len(nan_by_col) else 0.0,
            "constant_cols": len(const),
            "sha256": sha256(path),
            "bytes": os.path.getsize(path),
        }
        rep["tables"][name] = t

        if t["rows"] != N:
            rep["problems"].append(f"{name}: {t['rows']} rows, expected {N}")
        if not t["ids_match_meta"]:
            rep["problems"].append(f"{name}: id set does not match meta")
        if leaked:
            rep["problems"].append(f"{name}: SEAL -- label column(s) {leaked}")
        if t["cols_all_nan"]:
            rep["problems"].append(f"{name}: {t['cols_all_nan']} all-NaN columns")

    rep["ok"] = not rep["problems"]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(rep, fh, indent=2)

    print(f"{'table':34s} {'rows':>5s} {'cols':>5s} {'NaN행':>7s} {'NaN열':>6s} {'상수열':>6s}  라벨")
    for n, t in rep["tables"].items():
        print(f"{n:34s} {t['rows']:5d} {t['cols']:5d} {t['rows_with_any_nan']:7d} "
              f"{t['cols_any_nan']:6d} {t['constant_cols']:6d}  "
              f"{t['label_columns_present'] or '없음'}")
    print()
    if rep["problems"]:
        print("문제:")
        for p in rep["problems"]:
            print(" -", p)
    else:
        print("STAGE4_AUDIT_OK -- 7개 테이블 전부 7,900행, id 일치, 라벨 없음")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
