"""
Extract full Boltz-2 M32b_PlusMD5 feature family (m22_ext, m27_physics, m28_shear,
m17b_nma, m31_tapas) for the IMMREP25 1,000-pair Boltz-2 HLA-only pilot.
"""
import multiprocessing as mp
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

ROOT = "/data/work/dream"
META = f"{ROOT}/data/immrep25/immrep25_pilot1k.csv"
PRED = f"{ROOT}/data/immrep25/boltz_pilot1k/out/boltz_results_yaml/predictions"
IDX_OUT = f"{ROOT}/data/immrep25/boltz_pilot1k/index.csv"
RES_DIR = f"{ROOT}/immrep25/results"
PY = f"{ROOT}/env/tabpfn/bin/python"

sys.path.insert(0, f"{ROOT}/src")


def build_index():
    df = pd.read_csv(META).copy()
    df["complex_id"] = df["pair_id"]
    df.to_csv(IDX_OUT, index=False)
    return df


def run_cli_extractor(script, out_csv, workers=16):
    subprocess.run(
        [PY, f"{ROOT}/src/{script}", "--pred", PRED, "--idx", IDX_OUT, "--out", out_csv, "--workers", str(workers)],
        check=True,
    )


def run_m27(out_csv, workers=16):
    import m27_physics_energy as m27
    t0 = time.time()
    ix = pd.read_csv(IDX_OUT)
    tasks = [
        (r.complex_id, int(r.a_cdr3_start), int(r.a_cdr3_end), int(r.b_cdr3_start), int(r.b_cdr3_end), PRED)
        for r in ix.itertuples(index=False) if os.path.isdir(f"{PRED}/{r.complex_id}")
    ]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = [r for r in ex.map(m27.process_complex, tasks, chunksize=16) if r is not None]
    pd.DataFrame(rows).sort_values("complex_id").to_csv(out_csv, index=False)
    print(f"[im1k_m27] {len(rows)} rows -> {out_csv} ({time.time()-t0:.1f}s)")


def run_m28(out_csv, workers=16):
    import m28_shear_catchbond as m28
    m28.PRED = PRED
    m28.IDX = IDX_OUT
    m28.OUT = out_csv
    sys.argv = ["m28_shear_catchbond.py", "--out", out_csv, "--workers", str(workers), "--batch", "128"]
    m28.main()


def run_m31(out_csv, workers=16):
    import m31_tapas_interface_features as m31
    t0 = time.time()
    m31.PRED = PRED
    m31.IDX = IDX_OUT
    ix = pd.read_csv(IDX_OUT)[["complex_id", "a_cdr3_start", "a_cdr3_end", "b_cdr3_start", "b_cdr3_end"]]
    tasks = list(ix.itertuples(index=False, name=None))
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        rows = list(ex.map(m31.process_complex, tasks, chunksize=32))
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[im1k_m31] {len(rows)} rows -> {out_csv} ({time.time()-t0:.1f}s)")


def main():
    os.makedirs(RES_DIR, exist_ok=True)
    build_index()
    run_cli_extractor("m22_extra_3d_features.py", f"{RES_DIR}/immrep25_boltz_extra_3d_1k.csv", workers=16)
    run_cli_extractor("m17b_nma_features.py", f"{RES_DIR}/immrep25_boltz_nma_1k.csv", workers=16)
    run_m27(f"{RES_DIR}/immrep25_boltz_m27_1k.csv", workers=16)
    run_m31(f"{RES_DIR}/immrep25_boltz_tapas_1k.csv", workers=16)
    run_m28(f"{RES_DIR}/immrep25_boltz_m28_1k.csv", workers=16)


if __name__ == "__main__":
    main()

