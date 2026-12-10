"""
M17a -- Apply our training-free M12 STCRDab log-odds potential to 3D contacts (<= 5.0 A)
across every Boltz-2 5-seed ensemble structure, extracting mean and std per complex.

Writes data/processed/m12_3d_features.csv keyed by complex_id.
"""
import argparse
import glob
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

ROOT = "/data/work/dream"
PRED = f"{ROOT}/data/structures/cplx/out/boltz_results_yaml/predictions"
IDX = f"{ROOT}/data/structures/cplx/index.csv"
POT = f"{ROOT}/results/m12_potential.npz"
OUT = f"{ROOT}/data/processed/m12_3d_features.csv"

AA = "ACDEFGHIKLMNPQRSTVWY"
AIDX = {a: i for i, a in enumerate(AA)}
THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}
CUTOFF = 5.0
NBINS_T, NBINS_P = 8, 9

_ENERGY = None
_PM_A = None
_PM_B = None


def _init_worker(energy, pm_a, pm_b):
    global _ENERGY, _PM_A, _PM_B
    _ENERGY = energy
    _PM_A = pm_a
    _PM_B = pm_b


def parse_pdb_heavy(path):
    """Return dict chain -> list of (aa_idx, heavy_atom_xyz[K,3], centroid[3])."""
    by_chain = {"A": [], "B": [], "M": [], "P": []}
    cur = {}
    order = []
    with open(path) as fh:
        for ln in fh:
            if not ln.startswith(("ATOM  ", "HETATM")):
                continue
            if (ln[76:78].strip() or ln[12:16].strip()[:1]).upper() == "H":
                continue
            ch = ln[21]
            if ch not in by_chain:
                continue
            rn = ln[17:20].strip()
            aa1 = THREE2ONE.get(rn)
            if aa1 is None:
                continue
            key = (ch, int(ln[22:26]))
            if key not in cur:
                cur[key] = [AIDX[aa1], []]
                order.append(key)
            cur[key][1].append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
    for key in order:
        aa_i, pts = cur[key]
        arr = np.asarray(pts, dtype=np.float32)
        by_chain[key[0]].append((aa_i, arr, arr.mean(0)))
    return by_chain


def chain_contacts(res_list, pep_list, energy, pm=None):
    """Return (energy_sum, posw_sum, energies_list, n_contacts) for <= CUTOFF."""
    nt, np_len = len(res_list), len(pep_list)
    if nt == 0 or np_len == 0:
        return 0.0, 0.0, [], 0
    pep_cen = np.stack([p[2] for p in pep_list])
    tcr_cen = np.stack([t[2] for t in res_list])
    dc = np.linalg.norm(tcr_cen[:, None, :] - pep_cen[None, :, :], axis=2)

    esum, psum, elist, ncon = 0.0, 0.0, [], 0
    for i, j in np.argwhere(dc < 22.0):
        xt = res_list[i][1]
        xp = pep_list[j][1]
        d2 = ((xt[:, None, :] - xp[None, :, :]) ** 2).sum(-1)
        if d2.min() <= CUTOFF * CUTOFF:
            e = float(energy[res_list[i][0], pep_list[j][0]])
            esum += e
            elist.append(e)
            ncon += 1
            if pm is not None:
                bt = min(NBINS_T - 1, int(i / nt * NBINS_T))
                bp = min(NBINS_P - 1, int(j / np_len * NBINS_P))
                psum += float(pm[bt, bp]) * e
    return esum, psum, elist, ncon


def score_one_pdb(pdb_path, a0, a1, b0, b1):
    ch = parse_pdb_heavy(pdb_path)
    pep = ch["P"]
    ca = ch["A"][a0:a1]
    cb = ch["B"][b0:b1]
    if not pep or not ca or not cb:
        return None

    eb, pwb, lb, nb = chain_contacts(cb, pep, _ENERGY, _PM_B)
    ea, pwa, la, na = chain_contacts(ca, pep, _ENERGY, _PM_A)

    # Remaining non-CDR3 V-domain contacts (for all-TCR comparison)
    other_a = ch["A"][:a0] + ch["A"][a1:]
    other_b = ch["B"][:b0] + ch["B"][b1:]
    e_oa, _, _, _ = chain_contacts(other_a, pep, _ENERGY, None)
    e_ob, _, _, _ = chain_contacts(other_b, pep, _ENERGY, None)

    el_all = la + lb
    n_tot = na + nb
    lp = len(pep)
    norm_b = -eb / math.sqrt(len(cb) * lp)
    norm_a = -ea / math.sqrt(len(ca) * lp)
    posw_b = -pwb / math.sqrt(len(cb) * lp)
    posw_a = -pwa / math.sqrt(len(ca) * lp)

    return {
        "m12_3d_cdr3b_sum": eb,
        "m12_3d_cdr3a_sum": ea,
        "m12_3d_cdr3_sum": ea + eb,
        "m12_3d_cdr3_paired_sum": 0.65 * eb + 0.35 * ea,
        "m12_3d_cdr3_mean": (ea + eb) / n_tot if n_tot > 0 else 0.0,
        "m12_3d_cdr3_norm": 0.65 * norm_b + 0.35 * norm_a,
        "m12_3d_cdr3_posw": 0.65 * posw_b + 0.35 * posw_a,
        "m12_3d_cdr3_min": min(el_all) if el_all else 0.0,
        "m12_3d_ncont_cdr3a": float(na),
        "m12_3d_ncont_cdr3b": float(nb),
        "m12_3d_all_tcr_sum": ea + eb + e_oa + e_ob,
    }


def process_complex(args):
    cid, a0, a1, b0, b1, pred_dir = args
    pdbs = sorted(glob.glob(f"{pred_dir}/{cid}/{cid}_model_*.pdb"))
    per = []
    for p in pdbs:
        k = int(p.rsplit("_model_", 1)[1].split(".")[0])
        f = score_one_pdb(p, a0, a1, b0, b1)
        if f is not None:
            per.append((k, f))
    if not per:
        return None
    per.sort()
    keys = sorted(per[0][1].keys())
    mat = np.array([[p[1][k] for k in keys] for p in per], dtype=np.float64)
    rec = {"complex_id": cid, "m12_3d_n_models": len(per)}
    for ki, k in enumerate(keys):
        rec[f"s0_{k}"] = float(mat[0, ki])
    for ki, k in enumerate(keys):
        rec[f"mean_{k}"] = float(mat[:, ki].mean())
        rec[f"std_{k}"] = float(mat[:, ki].std())
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=PRED)
    ap.add_argument("--idx", default=IDX)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    z = np.load(POT, allow_pickle=True)
    energy, pm_a, pm_b = z["energy"], z["pm_a"], z["pm_b"]
    ix = pd.read_csv(args.idx)
    tasks = [
        (r.complex_id, int(r.a_cdr3_start), int(r.a_cdr3_end),
         int(r.b_cdr3_start), int(r.b_cdr3_end), args.pred)
        for r in ix.itertuples(index=False)
        if os.path.isdir(f"{args.pred}/{r.complex_id}")
    ]
    print(f"[m17a] extracting 3D M12 features for {len(tasks)} complexes ...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(energy, pm_a, pm_b)) as ex:
        for i, res in enumerate(ex.map(process_complex, tasks, chunksize=16)):
            if res is not None:
                rows.append(res)
            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)
    df = pd.DataFrame(rows).sort_values("complex_id").reset_index(drop=True)
    df.to_csv(args.out, index=False)
    print(f"[m17a] wrote {len(df)} complexes x {df.shape[1]} cols -> {args.out} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

