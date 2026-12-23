"""
M22 -- Extract unused Boltz-2 5-seed outputs and biophysical 3D interface features
for the 5k complex cohort (data/structures/cplx_5k).

Strictly excludes TCR/HLA scaffold identity features; focuses on:
  1. Asymmetric pair_chains_iptm (P->A, P->B) and global/interface confidence (complex_iplddt, complex_ipde)
  2. Unused PDE (Predicted Distance Error) submatrices at CDR3a/b-P and A/B-P
  3. True 5-seed 3D structural RMSD/RMSF after Kabsch alignment on MHC groove (Chain M)
     and on peptide frame (Chain P)
  4. Biophysical interface chemistry & packing:
     - Local Shrake-Rupley buried SASA (total, apolar, polar) of peptide by TCR
     - H-bond proxies, salt bridges, hydrophobic contacts, aromatic contacts
     - Distance-shell packing (4.0 / 5.0 / 6.0 A) and CDR1/2-peptide contacts

Writes data/processed/extra_3d_features_5k.csv keyed by complex_id.
"""
import argparse
import glob
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

# CSV float precision.  pandas' default writes the full float64
# round-trip repr (up to 17 significant digits); these features come
# from 5-seed structure predictions whose seed-to-seed spread is in
# the third decimal, so the extra digits are float noise, not signal.
# 6 significant digits: no order reversals, max relative error 5e-6.
FLOAT_FMT = "%.6g"

ROOT = "/data/work/dream"
PRED = f"{ROOT}/data/structures/cplx_5k/predictions"
IDX = f"{ROOT}/data/structures/cplx_5k/index.csv"
OUT = f"{ROOT}/data/processed/extra_3d_features_5k.csv"

THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}
HYDROPHOBIC_AA = {"A", "V", "I", "L", "M", "F", "W", "P"}
AROMATIC_AA = {"F", "W", "Y", "H"}
POS_AA = {"R", "K", "H"}
NEG_AA = {"D", "E"}

VDW_RAD = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}
PROBE_R = 1.40


def _fibonacci_sphere(n_pts=92):
    i = np.arange(n_pts, dtype=np.float32) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n_pts)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    x = np.cos(theta) * np.sin(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(phi)
    return np.stack([x, y, z], axis=1)


SPHERE_PTS = _fibonacci_sphere(92)


def parse_pdb_detailed(path):
    """Parse heavy atoms per residue in file order, keeping atom names and CA."""
    order = []
    res = {}
    with open(path) as fh:
        for ln in fh:
            if not ln.startswith(("ATOM  ", "HETATM")):
                continue
            aname = ln[12:16].strip()
            elem = (ln[76:78].strip() or aname[:1]).upper()
            if elem == "H":
                continue
            rn = ln[17:20].strip()
            aa1 = THREE2ONE.get(rn)
            if aa1 is None:
                continue
            ch = ln[21]
            key = (ch, int(ln[22:26]))
            if key not in res:
                res[key] = [aa1, None, [], []]
                order.append(key)
            xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            res[key][2].append(xyz)
            res[key][3].append((aname, elem))
            if aname == "CA":
                res[key][1] = xyz
    chains = np.array([k[0] for k in order])
    aa = [res[k][0] for k in order]
    coords = [np.asarray(res[k][2], dtype=np.float32) for k in order]
    atoms = [res[k][3] for k in order]
    ca = np.array(
        [res[k][1] if res[k][1] is not None else coords[i].mean(0) for i, k in enumerate(order)],
        dtype=np.float64,
    )
    return chains, aa, coords, atoms, ca


def kabsch_rmsd(P, Q, eval_P, eval_Q):
    """Align P onto Q (N,3) via Kabsch and return RMSD on (eval_P, eval_Q)."""
    if len(P) < 3 or len(eval_P) == 0:
        return 0.0
    p_c = P.mean(axis=0)
    q_c = Q.mean(axis=0)
    P0 = P - p_c
    Q0 = Q - q_c
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    aligned = (eval_P - p_c) @ R.T + q_c
    return float(np.sqrt(((aligned - eval_Q) ** 2).sum(axis=1).mean()))


def align_coords(P, Q, target):
    """Return target aligned into Q's frame using Kabsch fit on P->Q."""
    p_c = P.mean(axis=0)
    q_c = Q.mean(axis=0)
    H = (P - p_c).T @ (Q - q_c)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return (target - p_c) @ R.T + q_c


def local_buried_sasa(pep_xyz, pep_rad, pep_apolar, ctx_xyz, ctx_rad):
    """Fast vectorized Shrake-Rupley SASA of peptide atoms alone vs in complex context."""
    if len(pep_xyz) == 0:
        return 0.0, 0.0, 0.0
    eff_pep = pep_rad + PROBE_R  # (Np,)
    # Filter context atoms within 10 A of any peptide atom
    if len(ctx_xyz) > 0:
        d_pc = np.linalg.norm(pep_xyz[:, None, :] - ctx_xyz[None, :, :], axis=2)
        near = d_pc.min(axis=0) < 10.5
        ctx_xyz = ctx_xyz[near]
        ctx_rad = ctx_rad[near]

    def _sasa(occ_xyz, occ_rad):
        # Test points: (Np, 92, 3)
        pts = pep_xyz[:, None, :] + eff_pep[:, None, None] * SPHERE_PTS[None, :, :]
        eff_occ2 = (occ_rad + PROBE_R) ** 2
        # Check against all occ atoms in chunks to keep memory tiny
        diff = pts[:, :, None, :] - occ_xyz[None, None, :, :]
        d2 = (diff ** 2).sum(axis=-1)  # (Np, 92, Nocc)
        # Ignore self-occlusion when occ is pep itself
        occluded = (d2 < eff_occ2[None, None, :] - 1e-4)
        # If occ includes pep, self atom distance is eff_pep^2 > 0, wait: eff_pep^2 == eff_occ^2!
        # Self-distance from atom center to its own sphere points equals eff_pep^2, so strict `< eff^2 - 1e-4` safely excludes self!
        free_frac = (~occluded.any(axis=-1)).mean(axis=1)  # (Np,)
        atom_area = 4.0 * np.pi * (eff_pep ** 2) * free_frac
        tot = float(atom_area.sum())
        apo = float(atom_area[pep_apolar].sum())
        pol = float(atom_area[~pep_apolar].sum())
        return tot, apo, pol

    s_free_tot, s_free_apo, s_free_pol = _sasa(pep_xyz, pep_rad)
    if len(ctx_xyz) == 0:
        return 0.0, 0.0, 0.0
    all_xyz = np.vstack([pep_xyz, ctx_xyz])
    all_rad = np.concatenate([pep_rad, ctx_rad])
    s_cplx_tot, s_cplx_apo, s_cplx_pol = _sasa(all_xyz, all_rad)
    return (
        max(0.0, s_free_tot - s_cplx_tot),
        max(0.0, s_free_apo - s_cplx_apo),
        max(0.0, s_free_pol - s_cplx_pol),
    )


def agg_pde(sub, prefix, out):
    out[f"{prefix}_mean"] = float(sub.mean())
    out[f"{prefix}_min"] = float(sub.min())
    out[f"{prefix}_max"] = float(sub.max())
    out[f"{prefix}_std"] = float(sub.std())


def extract_one_model(pdb_path, cj_path, pde_path, row):
    chains, aa, coords, atoms, ca = parse_pdb_detailed(pdb_path)
    pde = np.load(pde_path)["pde"].astype(np.float32)
    n = len(coords)
    if pde.shape[0] != n:
        return None
    idx = {c: np.where(chains == c)[0] for c in ("A", "B", "M", "P")}
    if any(len(idx[c]) == 0 for c in ("A", "B", "M", "P")):
        return None

    a_cdr3 = idx["A"][row.a_cdr3_start:row.a_cdr3_end]
    b_cdr3 = idx["B"][row.b_cdr3_start:row.b_cdr3_end]
    if len(a_cdr3) == 0 or len(b_cdr3) == 0:
        return None

    conf = json.load(open(cj_path))
    pci = conf.get("pair_chains_iptm", {})
    f = {}
    # Asymmetric & extra confidence metrics
    f["conf_score"] = float(conf.get("confidence_score", 0.0))
    f["complex_iplddt"] = float(conf.get("complex_iplddt", 0.0))
    f["complex_pde"] = float(conf.get("complex_pde", 0.0))
    f["complex_ipde"] = float(conf.get("complex_ipde", 0.0))
    pa_p = float(pci.get("3", {}).get("0", 0.0))  # P -> A
    pb_p = float(pci.get("3", {}).get("1", 0.0))  # P -> B
    ap_p = float(pci.get("0", {}).get("3", 0.0))  # A -> P
    bp_p = float(pci.get("1", {}).get("3", 0.0))  # B -> P
    f["pci_P_to_A"] = pa_p
    f["pci_P_to_B"] = pb_p
    f["pci_AP_sym"] = 0.5 * (pa_p + ap_p)
    f["pci_BP_sym"] = 0.5 * (pb_p + bp_p)
    f["pci_tcr_P_min"] = min(pa_p, ap_p, pb_p, bp_p)
    f["pci_tcr_P_mean"] = 0.25 * (pa_p + ap_p + pb_p + bp_p)

    # PDE submatrices (CDR3a-P, CDR3b-P, A-P, B-P)
    iP = idx["P"]
    for tag, grp in (("cdr3a_P", a_cdr3), ("cdr3b_P", b_cdr3), ("A_P", idx["A"]), ("B_P", idx["B"])):
        sub = np.concatenate([pde[np.ix_(grp, iP)].ravel(), pde[np.ix_(iP, grp)].ravel()])
        agg_pde(sub, f"pde_{tag}", f)

    # Biophysical interaction chemistry at TCR - Peptide interface
    a_non_cdr3 = np.setdiff1d(idx["A"], a_cdr3)
    b_non_cdr3 = np.setdiff1d(idx["B"], b_cdr3)
    tcr_non_cdr3 = np.concatenate([a_non_cdr3, b_non_cdr3])
    cdr3_all = np.concatenate([a_cdr3, b_cdr3])

    def _pair_stats(t_indices):
        n4, n5, n6 = 0, 0, 0
        hb, sb, hyd, aro = 0, 0, 0, 0
        dmin = 99.0
        for ti in t_indices:
            xt = coords[ti]
            aa_t = aa[ti]
            at_t = atoms[ti]
            for pi in iP:
                xp = coords[pi]
                if np.linalg.norm(xt.mean(0) - xp.mean(0)) > 20.0:
                    continue
                dmat = np.sqrt(((xt[:, None, :] - xp[None, :, :]) ** 2).sum(-1))
                md = float(dmat.min())
                if md < dmin:
                    dmin = md
                if md <= 4.0:
                    n4 += 1
                if md <= 5.0:
                    n5 += 1
                if md <= 6.0:
                    n6 += 1
                if md <= 5.5:
                    aa_p = aa[pi]
                    at_p = atoms[pi]
                    if aa_t in AROMATIC_AA and aa_p in AROMATIC_AA:
                        aro += 1
                    if md <= 4.5 and aa_t in HYDROPHOBIC_AA and aa_p in HYDROPHOBIC_AA:
                        hyd += 1
                    if md <= 4.5 and ((aa_t in POS_AA and aa_p in NEG_AA) or (aa_t in NEG_AA and aa_p in POS_AA)):
                        # check sidechain N/O proximity
                        sc_t = [k for k, (an, el) in enumerate(at_t) if an not in ("N", "CA", "C", "O") and el in ("N", "O")]
                        sc_p = [k for k, (an, el) in enumerate(at_p) if an not in ("N", "CA", "C", "O") and el in ("N", "O")]
                        if sc_t and sc_p and dmat[np.ix_(sc_t, sc_p)].min() <= 4.5:
                            sb += 1
                    if md <= 3.5:
                        pol_t = [k for k, (_, el) in enumerate(at_t) if el in ("N", "O")]
                        pol_p = [k for k, (_, el) in enumerate(at_p) if el in ("N", "O")]
                        if pol_t and pol_p and dmat[np.ix_(pol_t, pol_p)].min() <= 3.5:
                            hb += 1
        return n4, n5, n6, hb, sb, hyd, aro, (dmin if dmin < 90.0 else 20.0)

    na4, na5, na6, hba, sba, hyda, aroa, dmina = _pair_stats(a_cdr3)
    nb4, nb5, nb6, hbb, sbb, hydb, arob, dminb = _pair_stats(b_cdr3)
    _, n_cdr12_5, n_cdr12_6, hb12, _, hyd12, _, dmin12 = _pair_stats(tcr_non_cdr3)

    f["ncont4_cdr3a_P"] = float(na4)
    f["ncont5_cdr3a_P"] = float(na5)
    f["ncont6_cdr3a_P"] = float(na6)
    f["ncont4_cdr3b_P"] = float(nb4)
    f["ncont5_cdr3b_P"] = float(nb5)
    f["ncont6_cdr3b_P"] = float(nb6)
    f["ncont5_cdr12_P"] = float(n_cdr12_5)
    f["ncont6_cdr12_P"] = float(n_cdr12_6)
    f["hbonds_cdr3_P"] = float(hba + hbb)
    f["hbonds_tcr_P"] = float(hba + hbb + hb12)
    f["saltbridges_cdr3_P"] = float(sba + sbb)
    f["hydrophobic_cdr3_P"] = float(hyda + hydb)
    f["hydrophobic_tcr_P"] = float(hyda + hydb + hyd12)
    f["aromatic_cdr3_P"] = float(aroa + arob)
    f["mindist_cdr3a_P"] = float(dmina)
    f["mindist_cdr3b_P"] = float(dminb)
    f["mindist_cdr3_P"] = float(min(dmina, dminb))
    f["mindist_cdr12_P"] = float(dmin12)

    # Local buried SASA of peptide by TCR (A+B)
    pep_xyz = np.vstack([coords[i] for i in iP])
    pep_rad = np.array([VDW_RAD.get(el, 1.70) for i in iP for _, el in atoms[i]], dtype=np.float32)
    pep_apo = np.array([el == "C" for i in iP for _, el in atoms[i]], dtype=bool)
    tcr_idx = np.concatenate([idx["A"], idx["B"]])
    tcr_xyz = np.vstack([coords[i] for i in tcr_idx])
    tcr_rad = np.array([VDW_RAD.get(el, 1.70) for i in tcr_idx for _, el in atoms[i]], dtype=np.float32)
    bsa_tot, bsa_apo, bsa_pol = local_buried_sasa(pep_xyz, pep_rad, pep_apo, tcr_xyz, tcr_rad)
    f["bsa_pep_by_tcr_tot"] = bsa_tot
    f["bsa_pep_by_tcr_apolar"] = bsa_apo
    f["bsa_pep_by_tcr_polar"] = bsa_pol
    f["bsa_pep_apolar_frac"] = bsa_apo / max(bsa_tot, 1.0)

    # Return CA arrays for 5-seed structural alignment & RMSD/RMSF
    geom = {
        "M": ca[idx["M"]],
        "P": ca[iP],
        "cdr3a": ca[a_cdr3],
        "cdr3b": ca[b_cdr3],
    }
    return f, geom


def process_complex(args):
    cid, a0, a1, b0, b1, pred_dir = args

    class _Row:
        pass
    row = _Row()
    row.a_cdr3_start, row.a_cdr3_end = a0, a1
    row.b_cdr3_start, row.b_cdr3_end = b0, b1

    models = sorted(glob.glob(f"{pred_dir}/{cid}/{cid}_model_*.pdb"))
    per = []
    geoms = []
    for m in models:
        k = m.rsplit("_model_", 1)[1].split(".")[0]
        cj = f"{pred_dir}/{cid}/confidence_{cid}_model_{k}.json"
        pz = f"{pred_dir}/{cid}/pde_{cid}_model_{k}.npz"
        if not os.path.exists(cj) or not os.path.exists(pz):
            continue
        res = extract_one_model(m, cj, pz, row)
        if res is not None:
            per.append((int(k), res[0]))
            geoms.append((int(k), res[1]))
    if not per:
        return None
    per.sort(key=lambda x: x[0])
    geoms.sort(key=lambda x: x[0])

    keys = sorted(per[0][1].keys())
    mat = np.array([[p[1][k] for k in keys] for p in per], dtype=np.float64)
    rec = {"complex_id": cid}
    for ki, k in enumerate(keys):
        rec[f"mean_{k}"] = float(mat[:, ki].mean())
        rec[f"std_{k}"] = float(mat[:, ki].std())

    # 5-seed 3D structural RMSD & RMSF
    K = len(geoms)
    if K >= 2:
        ref = geoms[0][1]
        # Align each model to model 0 on Chain M (MHC groove)
        m_aligned_P = [ref["P"]]
        m_aligned_ca = [ref["cdr3a"]]
        m_aligned_cb = [ref["cdr3b"]]
        p_aligned_ca = [ref["cdr3a"]]
        p_aligned_cb = [ref["cdr3b"]]
        for _, g in geoms[1:]:
            m_aligned_P.append(align_coords(g["M"], ref["M"], g["P"]))
            m_aligned_ca.append(align_coords(g["M"], ref["M"], g["cdr3a"]))
            m_aligned_cb.append(align_coords(g["M"], ref["M"], g["cdr3b"]))
            p_aligned_ca.append(align_coords(g["P"], ref["P"], g["cdr3a"]))
            p_aligned_cb.append(align_coords(g["P"], ref["P"], g["cdr3b"]))

        def _rmsd_stats(arr_list):
            stack = np.stack(arr_list, axis=0)  # (K, L, 3)
            mean_struct = stack.mean(axis=0)
            # RMSF per residue around ensemble mean
            res_rmsf = np.sqrt(((stack - mean_struct[None, :, :]) ** 2).sum(axis=-1).mean(axis=0))
            mean_rmsd_to_avg = float(np.sqrt((res_rmsf ** 2).mean()))
            max_rmsf = float(res_rmsf.max())
            # Tip (middle residue) RMSF
            mid_rmsf = float(res_rmsf[len(res_rmsf) // 2])
            return mean_rmsd_to_avg, max_rmsf, mid_rmsf

        r_p, mx_p, mid_p = _rmsd_stats(m_aligned_P)
        r_a, mx_a, mid_a = _rmsd_stats(m_aligned_ca)
        r_b, mx_b, mid_b = _rmsd_stats(m_aligned_cb)
        rp_a, mxp_a, _ = _rmsd_stats(p_aligned_ca)
        rp_b, mxp_b, _ = _rmsd_stats(p_aligned_cb)

        rec["rmsd3d_mhc_P_mean"] = r_p
        rec["rmsd3d_mhc_P_max"] = mx_p
        rec["rmsd3d_mhc_P_mid"] = mid_p
        rec["rmsd3d_mhc_cdr3a_mean"] = r_a
        rec["rmsd3d_mhc_cdr3a_max"] = mx_a
        rec["rmsd3d_mhc_cdr3a_mid"] = mid_a
        rec["rmsd3d_mhc_cdr3b_mean"] = r_b
        rec["rmsd3d_mhc_cdr3b_max"] = mx_b
        rec["rmsd3d_mhc_cdr3b_mid"] = mid_b
        rec["rmsd3d_pep_cdr3a_mean"] = rp_a
        rec["rmsd3d_pep_cdr3a_max"] = mxp_a
        rec["rmsd3d_pep_cdr3b_mean"] = rp_b
        rec["rmsd3d_pep_cdr3b_max"] = mxp_b
        rec["rmsd3d_mhc_cdr3_mean"] = 0.5 * (r_a + r_b)
        rec["rmsd3d_pep_cdr3_mean"] = 0.5 * (rp_a + rp_b)
    else:
        for c in (
            "rmsd3d_mhc_P_mean", "rmsd3d_mhc_P_max", "rmsd3d_mhc_P_mid",
            "rmsd3d_mhc_cdr3a_mean", "rmsd3d_mhc_cdr3a_max", "rmsd3d_mhc_cdr3a_mid",
            "rmsd3d_mhc_cdr3b_mean", "rmsd3d_mhc_cdr3b_max", "rmsd3d_mhc_cdr3b_mid",
            "rmsd3d_pep_cdr3a_mean", "rmsd3d_pep_cdr3a_max",
            "rmsd3d_pep_cdr3b_mean", "rmsd3d_pep_cdr3b_max",
            "rmsd3d_mhc_cdr3_mean", "rmsd3d_pep_cdr3_mean",
        ):
            rec[c] = 0.0
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=PRED)
    ap.add_argument("--idx", default=IDX)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    ix = pd.read_csv(args.idx)
    tasks = [
        (r.complex_id, int(r.a_cdr3_start), int(r.a_cdr3_end),
         int(r.b_cdr3_start), int(r.b_cdr3_end), args.pred)
        for r in ix.itertuples(index=False)
        if os.path.isdir(f"{args.pred}/{r.complex_id}")
    ]
    if args.limit > 0:
        tasks = tasks[:args.limit]
    print(f"[m22] extracting extra 3D/PDE/RMSD/SASA features for {len(tasks)} complexes ({args.workers} workers)...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(process_complex, tasks, chunksize=16)):
            if res is not None:
                rows.append(res)
            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)
    df = pd.DataFrame(rows).sort_values("complex_id").reset_index(drop=True)
    df.to_csv(args.out, index=False, float_format=FLOAT_FMT)
    print(f"[m22] wrote {len(df)} complexes x {df.shape[1]} cols -> {args.out} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

