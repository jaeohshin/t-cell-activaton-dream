"""
M17b -- mmCSM-PPI style Anisotropic Network Model (ANM) dynamics features
for the 741 Boltz-2 TCRab-pMHC 5-seed ensembles.

For each predicted structure:
  - Build exact CA ANM Hessian (Rc = 15.0 A, gamma = 1.0) in Bound (A+B+M+P)
    and Unbound (TCR A+B, pMHC M+P) states.
  - Extract low-frequency eigenvalues (lambda_1..lambda_5), bound-vs-unbound
    interface Delta MSF (stiffening upon complexation) at CDR3-peptide 5 A
    interface residues, and shear-vs-normal directional compliance ratio.

Writes data/processed/nma_features.csv keyed by complex_id.
"""
import argparse
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.linalg import eigh

# CSV float precision.  pandas' default writes the full float64
# round-trip repr (up to 17 significant digits); these features come
# from 5-seed structure predictions whose seed-to-seed spread is in
# the third decimal, so the extra digits are float noise, not signal.
# 6 significant digits: no order reversals, max relative error 5e-6.
FLOAT_FMT = "%.6g"

ROOT = "/data/work/dream"
PRED = f"{ROOT}/data/structures/cplx/out/boltz_results_yaml/predictions"
IDX = f"{ROOT}/data/structures/cplx/index.csv"
OUT = f"{ROOT}/data/processed/nma_features.csv"

RC2 = 15.0 ** 2
CONTACT_CUTOFF2 = 5.0 ** 2
THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}


def parse_pdb_ca_and_heavy(path):
    """Return ordered lists per chain (A,B,M,P) of (ca_xyz[3], heavy_xyz[K,3])."""
    order = []
    res = {}
    with open(path) as fh:
        for ln in fh:
            if not ln.startswith(("ATOM  ", "HETATM")):
                continue
            atom_name = ln[12:16].strip()
            elem = (ln[76:78].strip() or atom_name[:1]).upper()
            if elem == "H":
                continue
            ch = ln[21]
            if ch not in ("A", "B", "M", "P"):
                continue
            if ln[17:20].strip() not in THREE2ONE:
                continue
            key = (ch, int(ln[22:26]))
            if key not in res:
                res[key] = [None, []]
                order.append(key)
            xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            res[key][1].append(xyz)
            if atom_name == "CA":
                res[key][0] = xyz
    chains = {"A": [], "B": [], "M": [], "P": []}
    for key in order:
        ca, pts = res[key]
        arr = np.asarray(pts, dtype=np.float32)
        if ca is None:
            ca = arr.mean(0)
        chains[key[0]].append((np.asarray(ca, dtype=np.float64), arr, arr.mean(0)))
    return chains


def build_anm_hessian(ca):
    """Vectorised exact 3N x 3N ANM Hessian (Rc=15 A, gamma=1)."""
    n = len(ca)
    diff = ca[:, None, :] - ca[None, :, :]
    dist2 = (diff ** 2).sum(-1)
    mask = (dist2 > 1e-8) & (dist2 <= RC2)
    inv_d2 = np.zeros_like(dist2)
    inv_d2[mask] = -1.0 / dist2[mask]
    B = inv_d2[:, :, None, None] * (diff[:, :, :, None] * diff[:, :, None, :])
    idx = np.arange(n)
    B[idx, idx] = -B.sum(axis=1)
    return B.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)


def solve_anm(ca, return_vecs=False):
    """Return (evals_nz, msf_all, msf_slow20, evecs_nz_or_None)."""
    n = len(ca)
    H = build_anm_hessian(ca)
    evals, evecs = eigh(H, check_finite=False)
    nz = np.where(evals > 1e-5)[0]
    if len(nz) < 6:
        return None
    ev = evals[nz]
    V = evecs[:, nz]
    V_sq = (V.reshape(n, 3, -1) ** 2).sum(axis=1)
    msf_all = (V_sq / ev[None, :]).sum(axis=1)
    k_slow = min(20, len(ev))
    msf_slow = (V_sq[:, :k_slow] / ev[None, :k_slow]).sum(axis=1)
    return ev, msf_all, msf_slow, (V if return_vecs else None)


def find_interface_residues(ca_list, cb_list, pep_list):
    """Return sets of indices within each list making <= 5.0 A heavy-atom contact."""
    cdr3_all = ca_list + cb_list
    t_cen = np.stack([x[2] for x in cdr3_all])
    p_cen = np.stack([x[2] for x in pep_list])
    dc = np.linalg.norm(t_cen[:, None, :] - p_cen[None, :, :], axis=2)

    icdr3, ipep = set(), set()
    for i, j in np.argwhere(dc < 22.0):
        xt = cdr3_all[i][1]
        xp = pep_list[j][1]
        d2 = ((xt[:, None, :] - xp[None, :, :]) ** 2).sum(-1)
        if d2.min() <= CONTACT_CUTOFF2:
            icdr3.add(int(i))
            ipep.add(int(j))
    return sorted(icdr3), sorted(ipep)


def nma_one_pdb(pdb_path, a0, a1, b0, b1):
    ch = parse_pdb_ca_and_heavy(pdb_path)
    if any(len(ch[c]) == 0 for c in ("A", "B", "M", "P")):
        return None

    la, lb, lm, lp = len(ch["A"]), len(ch["B"]), len(ch["M"]), len(ch["P"])
    ca_A = np.stack([x[0] for x in ch["A"]])
    ca_B = np.stack([x[0] for x in ch["B"]])
    ca_M = np.stack([x[0] for x in ch["M"]])
    ca_P = np.stack([x[0] for x in ch["P"]])

    ca_all = np.vstack([ca_A, ca_B, ca_M, ca_P])
    ca_tcr = np.vstack([ca_A, ca_B])
    ca_pmhc = np.vstack([ca_M, ca_P])

    sol_b = solve_anm(ca_all, return_vecs=True)
    sol_t = solve_anm(ca_tcr, return_vecs=False)
    sol_p = solve_anm(ca_pmhc, return_vecs=False)
    if sol_b is None or sol_t is None or sol_p is None:
        return None

    ev_b, msf_b, msf_b_slow, V_b = sol_b
    ev_t, msf_t, _, _ = sol_t
    ev_p, msf_p, _, _ = sol_p
    msf_u = np.concatenate([msf_t, msf_p])

    cdr3a_sub = ch["A"][a0:a1]
    cdr3b_sub = ch["B"][b0:b1]
    if not cdr3a_sub or not cdr3b_sub:
        return None

    # Global indices in ca_all: A=[0..la), B=[la..la+lb), M=[la+lb..la+lb+lm), P=[la+lb+lm..)
    cdr3_gidx = list(range(a0, a1)) + list(range(la + b0, la + b1))
    pep_offset = la + lb + lm
    pep_gidx = list(range(pep_offset, pep_offset + lp))

    icdr_loc, ipep_loc = find_interface_residues(cdr3a_sub, cdr3b_sub, ch["P"])
    has_contact = 1.0 if (icdr_loc and ipep_loc) else 0.0
    if not icdr_loc:
        icdr_g = cdr3_gidx
    else:
        icdr_g = [cdr3_gidx[i] for i in icdr_loc]
    if not ipep_loc:
        ipep_g = pep_gidx
    else:
        ipep_g = [pep_gidx[j] for j in ipep_loc]
    iface_g = icdr_g + ipep_g

    dmsf = msf_b - msf_u
    rel_dmsf = dmsf / np.maximum(msf_u, 1e-8)

    # Shear axis (peptide N->C) vs normal axis (MHC centroid -> CDR3 centroid)
    e_shear = ca_P[-1] - ca_P[0]
    e_shear = e_shear / max(np.linalg.norm(e_shear), 1e-8)
    v_norm = ca_all[cdr3_gidx].mean(0) - ca_M.mean(0)
    v_norm = v_norm - np.dot(v_norm, e_shear) * e_shear
    e_norm = v_norm / max(np.linalg.norm(v_norm), 1e-8)

    V_iface = V_b.reshape(len(ca_all), 3, -1)[iface_g]
    proj_s = np.einsum("kdm,d->km", V_iface, e_shear)
    proj_n = np.einsum("kdm,d->km", V_iface, e_norm)
    msf_shear = float(((proj_s ** 2) / ev_b[None, :]).sum(axis=1).mean())
    msf_norm = float(((proj_n ** 2) / ev_b[None, :]).sum(axis=1).mean())

    return {
        "nma_lam1": float(ev_b[0]),
        "nma_lam2": float(ev_b[1]),
        "nma_lam3": float(ev_b[2]),
        "nma_lam4": float(ev_b[3]),
        "nma_lam5": float(ev_b[4]),
        "nma_lam5_1": float(ev_b[4] / max(ev_b[0], 1e-8)),
        "nma_dlam1": float(ev_b[0] - min(ev_t[0], ev_p[0])),
        "nma_bound_msf_iface": float(msf_b[iface_g].mean()),
        "nma_bound_slow_iface": float(msf_b_slow[iface_g].mean()),
        "nma_dmsf_iface_mean": float(dmsf[iface_g].mean()),
        "nma_dmsf_iface_min": float(dmsf[iface_g].min()),
        "nma_rel_dmsf_iface_mean": float(rel_dmsf[iface_g].mean()),
        "nma_rel_dmsf_cdr3_mean": float(rel_dmsf[icdr_g].mean()),
        "nma_rel_dmsf_pep_mean": float(rel_dmsf[ipep_g].mean()),
        "nma_shear_normal_ratio": float(msf_shear / max(msf_norm, 1e-8)),
        "nma_has_5A_contact": has_contact,
    }


def process_complex(args):
    cid, a0, a1, b0, b1, pred_dir = args
    pdbs = sorted(glob.glob(f"{pred_dir}/{cid}/{cid}_model_*.pdb"))
    per = []
    for p in pdbs:
        k = int(p.rsplit("_model_", 1)[1].split(".")[0])
        f = nma_one_pdb(p, a0, a1, b0, b1)
        if f is not None:
            per.append((k, f))
    if not per:
        return None
    per.sort()
    keys = sorted(per[0][1].keys())
    mat = np.array([[p[1][k] for k in keys] for p in per], dtype=np.float64)
    rec = {"complex_id": cid, "nma_n_models": len(per)}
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
    ix = pd.read_csv(args.idx)
    tasks = [
        (r.complex_id, int(r.a_cdr3_start), int(r.a_cdr3_end),
         int(r.b_cdr3_start), int(r.b_cdr3_end), args.pred)
        for r in ix.itertuples(index=False)
        if os.path.isdir(f"{args.pred}/{r.complex_id}")
    ]
    print(f"[m17b] extracting bound-vs-unbound ANM features for {len(tasks)} complexes ...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(process_complex, tasks, chunksize=8)):
            if res is not None:
                rows.append(res)
            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)
    df = pd.DataFrame(rows).sort_values("complex_id").reset_index(drop=True)
    df.to_csv(args.out, index=False, float_format=FLOAT_FMT)
    print(f"[m17b] wrote {len(df)} complexes x {df.shape[1]} cols -> {args.out} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

