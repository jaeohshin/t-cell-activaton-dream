"""
Stage 4 -- feature extraction for the 7,900 sealed IMMREP25 complexes.

RUNS ON SYNTAX. The stage 3 output is ~159 GB; only the feature CSVs come back
(docs/09 section 9.6).

Recipe is the pilot's, unchanged (docs/08 section 8.5). In particular there is
NO change to sample aggregation: all three engines already read all five
diffusion samples. The earlier note claiming Boltz-2 ran on one sample was
withdrawn on 2026-12-17 -- m11b_struct_features.py does use model_0 only, but
m11b is a VDJdb-era script and is not in this pipeline.

Seal: the input metadata (stage4_meta.csv) carries no label column, so nothing
here can read one. Written by m45_stage4_meta.py.

Usage (on syntax):
    python m46_stage4_extract.py --engine all
    python m46_stage4_extract.py --engine boltz --workers 32
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

# CSV float precision.  pandas' default writes the full float64
# round-trip repr (up to 17 significant digits); these features come
# from 5-seed structure predictions whose seed-to-seed spread is in
# the third decimal, so the extra digits are float noise, not signal.
# 6 significant digits: no order reversals, max relative error 5e-6.
FLOAT_FMT = "%.6g"

S = os.environ.get("STAGE3_ROOT", "/gpfs/jaeohshin/work/dream/immrep25_full10k/stage3")
SRC = os.environ.get("DREAM_SRC", f"{S}/src")
PY = sys.executable

META = f"{S}/stage4_meta.csv"
AF3_OUT = f"{S}/af3_out"
PT2_OUT = f"{S}/pt2_out"
BOLTZ_PRED = f"{S}/boltz_pred"
FEAT = f"{S}/features"

N_EXPECT = 7900

sys.path.insert(0, SRC)


def banner(msg):
    print(f"\n{'=' * 70}\n{msg}\n{'=' * 70}", flush=True)


LIMIT = 0
TAG = ""


def meta_path():
    """The metadata file to extract over -- a truncated copy when --limit is set."""
    if not LIMIT:
        return META
    sm = f"{FEAT}/smoke_meta.csv"
    pd.read_csv(META).head(LIMIT).to_csv(sm, index=False, float_format=FLOAT_FMT)
    return sm


def out(name):
    return f"{FEAT}/{TAG}{name}"


def check_meta():
    m = pd.read_csv(META)
    if "label" in m.columns:
        sys.exit("[m46] stage4_meta.csv carries a label column -- seal violation, refusing to run")
    if not LIMIT and len(m) != N_EXPECT:
        sys.exit(f"[m46] expected {N_EXPECT} rows, found {len(m)}")
    return m


# --------------------------------------------------------------- AF3
def run_af3(workers):
    banner(f"AF3  ({N_EXPECT} complexes x 5 samples)")
    import extract_af3_pilot1k_features as af3
    af3.OUT_DIR = AF3_OUT
    af3.CSV_IN = meta_path()
    af3.CSV_OUT = out("stage4_af3_features.csv")
    t0 = time.time()
    df = pd.read_csv(meta_path())
    rows = df[["pair_id", "a_cdr3_start", "a_cdr3_end", "b_cdr3_start", "b_cdr3_end"]].to_dict("records")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        feats = list(ex.map(af3.extract_one_complex, rows, chunksize=8))
    fdf = pd.DataFrame(feats)
    fdf.to_csv(af3.CSV_OUT, index=False, float_format=FLOAT_FMT)
    print(f"[m46/af3] {fdf.shape} -> {af3.CSV_OUT} ({time.time() - t0:.1f}s)", flush=True)


# --------------------------------------------------------------- Protenix
def run_pt2(workers):
    banner(f"Protenix-v2  ({N_EXPECT} complexes x 5 samples)")
    out_csv = out("stage4_pt2_features.csv")
    subprocess.run(
        [PY, f"{SRC}/extract_pt2_100_features.py",
         "--meta-csv", meta_path(), "--out-root", PT2_OUT,
         "--out-csv", out_csv, "--workers", str(workers)],
        check=True,
    )
    print(f"[m46/pt2] -> {out_csv}", flush=True)


# --------------------------------------------------------------- Boltz-2
def run_boltz(workers):
    banner(f"Boltz-2  ({N_EXPECT} complexes x 5 samples, 5 feature families)")
    idx = out("boltz_index.csv")
    pd.read_csv(meta_path()).to_csv(idx, index=False, float_format=FLOAT_FMT)

    for script, out_name in (("m22_extra_3d_features.py", "stage4_boltz_extra_3d.csv"),
                             ("m17b_nma_features.py", "stage4_boltz_nma.csv")):
        t0 = time.time()
        subprocess.run([PY, f"{SRC}/{script}", "--pred", BOLTZ_PRED, "--idx", idx,
                        "--out", f"{FEAT}/{TAG}{out_name}", "--workers", str(workers)], check=True)
        print(f"[m46/boltz] {script} ({time.time() - t0:.1f}s)", flush=True)

    import m27_physics_energy as m27
    t0 = time.time()
    ix = pd.read_csv(idx)
    tasks = [(r.complex_id, int(r.a_cdr3_start), int(r.a_cdr3_end),
              int(r.b_cdr3_start), int(r.b_cdr3_end), BOLTZ_PRED)
             for r in ix.itertuples(index=False) if os.path.isdir(f"{BOLTZ_PRED}/{r.complex_id}")]
    print(f"[m46/boltz] m27 over {len(tasks)} complexes", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = [r for r in ex.map(m27.process_complex, tasks, chunksize=16) if r is not None]
    pd.DataFrame(rows).sort_values("complex_id").to_csv(out("stage4_boltz_m27.csv"), index=False, float_format=FLOAT_FMT)
    print(f"[m46/boltz] m27 {len(rows)} rows ({time.time() - t0:.1f}s)", flush=True)

    import m28_shear_catchbond as m28
    t0 = time.time()
    m28.PRED, m28.IDX, m28.OUT = BOLTZ_PRED, idx, out("stage4_boltz_m28.csv")
    sys.argv = ["m28_shear_catchbond.py", "--out", m28.OUT, "--workers", str(workers), "--batch", "128"]
    m28.main()
    print(f"[m46/boltz] m28 ({time.time() - t0:.1f}s)", flush=True)

    import m31_tapas_interface_features as m31
    t0 = time.time()
    m31.PRED, m31.IDX = BOLTZ_PRED, idx
    tasks = [(r.complex_id, int(r.a_cdr3_start), int(r.a_cdr3_end),
              int(r.b_cdr3_start), int(r.b_cdr3_end))
             for r in ix.itertuples(index=False) if os.path.isdir(f"{BOLTZ_PRED}/{r.complex_id}")]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = [r for r in ex.map(m31.process_complex, tasks, chunksize=32) if r is not None]
    pd.DataFrame(rows).sort_values("complex_id").to_csv(out("stage4_boltz_tapas.csv"), index=False, float_format=FLOAT_FMT)
    print(f"[m46/boltz] m31 {len(rows)} rows ({time.time() - t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="all", choices=["af3", "pt2", "boltz", "all"])
    ap.add_argument("--workers", type=int, default=min(48, os.cpu_count() or 8))
    ap.add_argument("--limit", type=int, default=0, help="smoke test over the first N complexes")
    a = ap.parse_args()

    global LIMIT, TAG
    LIMIT = a.limit
    TAG = f"smoke{a.limit}_" if a.limit else ""

    os.makedirs(FEAT, exist_ok=True)
    check_meta()
    print(f"[m46] root={S} workers={a.workers} python={PY}", flush=True)

    t0 = time.time()
    if a.engine in ("af3", "all"):
        run_af3(a.workers)
    if a.engine in ("pt2", "all"):
        run_pt2(a.workers)
    if a.engine in ("boltz", "all"):
        run_boltz(a.workers)
    print(f"\n[m46] STAGE4_OK engine={a.engine} total {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
