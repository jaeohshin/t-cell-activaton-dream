"""
Extract full TAPAS confidence + geometry + 5-sample 3D ensemble RMSD & interface physics
across all 1,000 IMMREP25 AF3 pilot complexes (1,000 x 5 diffusion samples) on syntax.
"""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

# CSV float precision.  pandas' default writes the full float64
# round-trip repr (up to 17 significant digits); these features come
# from 5-seed structure predictions whose seed-to-seed spread is in
# the third decimal, so the extra digits are float noise, not signal.
# 6 significant digits: no order reversals, max relative error 5e-6.
FLOAT_FMT = "%.6g"

WDIR = "/gpfs/jaeohshin/work/dream/immrep25_af3/pilot1k"
OUT_DIR = f"{WDIR}/out"
CSV_IN = f"{WDIR}/immrep25_pilot1k.csv"
CSV_OUT = f"{WDIR}/pilot1k_af3_features.csv"

PDOCKQ2_L = 1.31034849e00
PDOCKQ2_X0 = 8.47326239e01
PDOCKQ2_K = 7.47157696e-02
PDOCKQ2_B = 5.01886443e-03
PLDDT_CONF_CUTOFF = 70.0
PAE_CONF_CUTOFF = 10.0

HYDROPHOBIC_RES = {"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "PRO"}
POS_RES = {"ARG", "LYS", "HIS"}
NEG_RES = {"ASP", "GLU"}
POLAR_ATOMS = {"N", "O", "NZ", "NE", "NH1", "NH2", "ND1", "NE2", "OD1", "OD2", "OE1", "OE2", "OG", "OG1", "OH", "SG"}


def calc_pdockq2(ifpae_norm: float, ifplddt_100: float) -> float:
    if ifpae_norm <= 0.0 or ifplddt_100 <= 0.0:
        return 0.0
    prot = ifpae_norm * ifplddt_100
    return float(PDOCKQ2_L / (1.0 + np.exp(-PDOCKQ2_K * (prot - PDOCKQ2_X0))) + PDOCKQ2_B)


def kabsch_align(P: np.ndarray, Q: np.ndarray):
    """Return R, tP, tQ so P_aligned = (P - tP) @ R + tQ minimizes RMSD to Q."""
    tP = P.mean(axis=0)
    tQ = Q.mean(axis=0)
    P0 = P - tP
    Q0 = Q - tQ
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d if d != 0 else 1.0])
    R = U @ D @ Vt
    return R, tP, tQ


def parse_af3_cif(cif_path: str):
    """
    Fast fixed-schema mmCIF parser for AF3 outputs.
    Chains in pilot1k: A (TCRa), B (TCRb), M (HLA), P (peptide).
    """
    res_order = []
    res_map = {}
    heavy_xyz, heavy_res, heavy_atom, heavy_resname = [], [], [], []
    cacb_xyz, cacb_res = [], []
    ca_xyz, ca_res = [], []
    plddt_sums = []
    plddt_cnts = []

    with open(cif_path) as fh:
        for ln in fh:
            if not ln.startswith("ATOM "):
                continue
            toks = ln.split()
            atom = toks[3]
            if atom.startswith("H"):
                continue
            resname = toks[5]
            ch = toks[6]
            seq_id = int(toks[8])
            x, y, z = float(toks[10]), float(toks[11]), float(toks[12])
            bfac = float(toks[14])

            key = (ch, seq_id)
            r_idx = res_map.get(key)
            if r_idx is None:
                r_idx = len(res_order)
                res_map[key] = r_idx
                res_order.append(key)
                plddt_sums.append(0.0)
                plddt_cnts.append(0)
            plddt_sums[r_idx] += bfac
            plddt_cnts[r_idx] += 1

            xyz = (x, y, z)
            heavy_xyz.append(xyz)
            heavy_res.append(r_idx)
            heavy_atom.append(atom)
            heavy_resname.append(resname)

            if atom in ("CA", "CB"):
                cacb_xyz.append(xyz)
                cacb_res.append(r_idx)
            if atom == "CA":
                ca_xyz.append(xyz)
                ca_res.append(r_idx)

    n_res = len(res_order)
    res_plddt = np.array([plddt_sums[i] / max(1, plddt_cnts[i]) for i in range(n_res)], dtype=np.float64)

    # Representative CA (fallback CB) per residue for 8A residue-level PAE lookup
    rep_ca_cb = np.zeros((n_res, 3), dtype=np.float64)
    has_rep = np.zeros(n_res, dtype=bool)
    cacb_xyz_arr = np.asarray(cacb_xyz, dtype=np.float64)
    cacb_res_arr = np.asarray(cacb_res, dtype=np.int32)
    # Use CA coordinates as primary representative, fill missing (Gly or partial) from CB
    ca_xyz_arr = np.asarray(ca_xyz, dtype=np.float64)
    ca_res_arr = np.asarray(ca_res, dtype=np.int32)
    for pt, r_idx in zip(cacb_xyz_arr, cacb_res_arr):
        if not has_rep[r_idx]:
            rep_ca_cb[r_idx] = pt
            has_rep[r_idx] = True
    for pt, r_idx in zip(ca_xyz_arr, ca_res_arr):
        rep_ca_cb[r_idx] = pt
        has_rep[r_idx] = True

    return {
        "res_order": res_order,
        "res_plddt": res_plddt,
        "heavy_xyz": np.asarray(heavy_xyz, dtype=np.float64),
        "heavy_res": np.asarray(heavy_res, dtype=np.int32),
        "heavy_atom": heavy_atom,
        "heavy_resname": heavy_resname,
        "cacb_xyz": cacb_xyz_arr,
        "cacb_res": cacb_res_arr,
        "ca_xyz": ca_xyz_arr,
        "ca_res": ca_res_arr,
        "rep_ca_cb": rep_ca_cb,
        "has_rep": has_rep,
    }


def retrieve_stats(res_i, res_t, cacb_xyz, cacb_res, rep_ca_cb, has_rep, plddt_100, pae, max_dist=8.0):
    mi = np.isin(cacb_res, res_i)
    mt = np.isin(cacb_res, res_t)
    if not mi.any() or not mt.any():
        return 0.0, 0.0, 0.0
    d_atom = cdist(cacb_xyz[mi], cacb_xyz[mt])
    hit_i, _ = np.where(d_atom <= max_dist)
    if len(hit_i) == 0:
        return 0.0, 0.0, 0.0
    avg_ifplddt = float(plddt_100[cacb_res[mi][hit_i]].mean())

    ri = res_i[has_rep[res_i]]
    rt = res_t[has_rep[res_t]]
    if len(ri) == 0 or len(rt) == 0:
        return avg_ifplddt, 0.0, 0.0
    d_res = cdist(rep_ca_cb[ri], rep_ca_cb[rt])
    ii, jj = np.where(d_res <= max_dist)
    if len(ii) == 0:
        return avg_ifplddt, 0.0, 0.0
    pae_vals = pae[ri[ii], rt[jj]]
    avg_ipae_norm = float(np.mean(1.0 / (1.0 + (pae_vals / 10.0) ** 2)))
    return avg_ifplddt, avg_ipae_norm, calc_pdockq2(avg_ipae_norm, avg_ifplddt)


def contact_stats(prefix, r1_set, r2_set, h_xyz, h_res, plddt_100, pae_sym, n_tot):
    m1 = np.isin(h_res, r1_set)
    m2 = np.isin(h_res, r2_set)
    x1, r1 = h_xyz[m1], h_res[m1]
    x2, r2 = h_xyz[m2], h_res[m2]
    if len(x1) == 0 or len(x2) == 0:
        return {
            f"{prefix}_min_dist": np.nan,
            f"{prefix}_centroid_dist": np.nan,
            f"{prefix}_residue_contacts_5a": 0.0,
            f"{prefix}_confident_residue_contacts_5a": 0.0,
            f"{prefix}_confident_frac_5a": 0.0,
            f"{prefix}_group1_contact_fraction_5a": 0.0,
            f"{prefix}_group2_contact_fraction_5a": 0.0,
        }
    dmat = cdist(x1, x2)
    min_d = float(dmat.min())
    cent_d = float(np.linalg.norm(x1.mean(axis=0) - x2.mean(axis=0)))
    ai, aj = np.where(dmat <= 5.0)
    if len(ai) == 0:
        return {
            f"{prefix}_min_dist": min_d,
            f"{prefix}_centroid_dist": cent_d,
            f"{prefix}_residue_contacts_5a": 0.0,
            f"{prefix}_confident_residue_contacts_5a": 0.0,
            f"{prefix}_confident_frac_5a": 0.0,
            f"{prefix}_group1_contact_fraction_5a": 0.0,
            f"{prefix}_group2_contact_fraction_5a": 0.0,
        }
    codes = r1[ai].astype(np.int64) * n_tot + r2[aj].astype(np.int64)
    _, uid = np.unique(codes, return_index=True)
    u1, u2 = r1[ai][uid], r2[aj][uid]
    n_rc = int(len(u1))
    g1_frac = float(len(np.unique(u1)) / max(1, len(r1_set)))
    g2_frac = float(len(np.unique(u2)) / max(1, len(r2_set)))
    avg_p = 0.5 * (plddt_100[u1] + plddt_100[u2])
    ppae = pae_sym[u1, u2]
    n_conf = int(np.sum((avg_p >= PLDDT_CONF_CUTOFF) & (ppae <= PAE_CONF_CUTOFF)))
    return {
        f"{prefix}_min_dist": min_d,
        f"{prefix}_centroid_dist": cent_d,
        f"{prefix}_residue_contacts_5a": float(n_rc),
        f"{prefix}_confident_residue_contacts_5a": float(n_conf),
        f"{prefix}_confident_frac_5a": float(n_conf / max(1, n_rc)),
        f"{prefix}_group1_contact_fraction_5a": g1_frac,
        f"{prefix}_group2_contact_fraction_5a": g2_frac,
    }


def compute_angle_proxy(h_xyz, h_res, tra_r, trb_r, pep_r, cdr3_r):
    ma = h_xyz[np.isin(h_res, tra_r)]
    mb = h_xyz[np.isin(h_res, trb_r)]
    mp = h_xyz[np.isin(h_res, pep_r)]
    mc = h_xyz[np.isin(h_res, cdr3_r)]
    if len(ma) == 0 or len(mb) == 0 or len(mp) == 0:
        return np.nan
    va = ma.mean(axis=0)
    vb = mb.mean(axis=0)
    vp = mp.mean(axis=0)
    tcr_c = (mc if len(mc) else np.vstack([ma, mb])).mean(axis=0)
    v1 = vb - va
    v2 = vp - tcr_c
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-8 or n2 < 1e-8:
        return np.nan
    cos_t = np.clip(float(np.dot(v1, v2) / (n1 * n2)), -1.0, 1.0)
    deg = float(np.degrees(np.arccos(cos_t)))
    return max(deg, 180.0 - deg)


def extract_one_complex(row_dict):
    pid = row_dict["pair_id"]
    pdir = f"{OUT_DIR}/{pid}"
    a_s, a_e = int(row_dict["a_cdr3_start"]), int(row_dict["a_cdr3_end"])  # 0-based inclusive..exclusive
    b_s, b_e = int(row_dict["b_cdr3_start"]), int(row_dict["b_cdr3_end"])

    # Determine ranking scores for seed-1_sample-0..4
    rk_path = f"{pdir}/{pid}_ranking_scores.csv"
    sample_scores = {}
    if os.path.exists(rk_path):
        rdf = pd.read_csv(rk_path)
        for rr in rdf.itertuples(index=False):
            sample_scores[int(rr.sample)] = float(rr.ranking_score)

    per_sample = []
    aligned_coords = {}  # k -> (ca_A, ca_B, ca_P, ca_c3a, ca_c3b)
    ref_mhc_ca = None

    for k in range(5):
        sdir = f"{pdir}/seed-1_sample-{k}"
        cif = f"{sdir}/{pid}_seed-1_sample-{k}_model.cif"
        conf_p = f"{sdir}/{pid}_seed-1_sample-{k}_confidences.json"
        sum_p = f"{sdir}/{pid}_seed-1_sample-{k}_summary_confidences.json"
        if not (os.path.exists(cif) and os.path.exists(conf_p) and os.path.exists(sum_p)):
            continue

        parsed = parse_af3_cif(cif)
        with open(conf_p) as fh:
            conf = json.load(fh)
        with open(sum_p) as fh:
            summ = json.load(fh)

        pae = np.asarray(conf["pae"], dtype=np.float64)
        pae_sym = 0.5 * (pae + pae.T)
        plddt_100 = parsed["res_plddt"]
        res_order = parsed["res_order"]
        n_tot = len(res_order)

        # Verify token count matches res_order (standard proteins)
        if pae.shape[0] != n_tot:
            continue

        tra_r = np.array([i for i, (c, _) in enumerate(res_order) if c == "A"], dtype=np.int32)
        trb_r = np.array([i for i, (c, _) in enumerate(res_order) if c == "B"], dtype=np.int32)
        mhc_r = np.array([i for i, (c, _) in enumerate(res_order) if c == "M"], dtype=np.int32)
        pep_r = np.array([i for i, (c, _) in enumerate(res_order) if c == "P"], dtype=np.int32)
        c3a_r = np.array([i for i, (c, r) in enumerate(res_order) if c == "A" and (a_s + 1 <= r <= a_e)], dtype=np.int32)
        c3b_r = np.array([i for i, (c, r) in enumerate(res_order) if c == "B" and (b_s + 1 <= r <= b_e)], dtype=np.int32)
        c3_all = np.concatenate([c3a_r, c3b_r])
        tcr_r = np.concatenate([tra_r, trb_r])
        pmhc_r = np.concatenate([mhc_r, pep_r])

        # TAPAS exact 4 confidence features (averaged across PMHC chains vs TCR chains)
        _, ip_a, pd_a = retrieve_stats(tra_r, pmhc_r, parsed["cacb_xyz"], parsed["cacb_res"], parsed["rep_ca_cb"], parsed["has_rep"], plddt_100, pae)
        _, ip_b, pd_b = retrieve_stats(trb_r, pmhc_r, parsed["cacb_xyz"], parsed["cacb_res"], parsed["rep_ca_cb"], parsed["has_rep"], plddt_100, pae)
        _, ip_m, pd_m = retrieve_stats(mhc_r, tcr_r, parsed["cacb_xyz"], parsed["cacb_res"], parsed["rep_ca_cb"], parsed["has_rep"], plddt_100, pae)
        _, ip_p, pd_p = retrieve_stats(pep_r, tcr_r, parsed["cacb_xyz"], parsed["cacb_res"], parsed["rep_ca_cb"], parsed["has_rep"], plddt_100, pae)

        cpi = np.asarray(summ["chain_pair_iptm"], dtype=np.float64)
        cpp = np.asarray(summ["chain_pair_pae_min"], dtype=np.float64)

        met = {
            "sample": k,
            "ranking_score": float(sample_scores.get(k, summ.get("ranking_score", np.nan))),
            "iptm": float(summ.get("iptm", np.nan)),
            "ptm": float(summ.get("ptm", np.nan)),
            "has_clash": float(summ.get("has_clash", 0.0)),
            "iptm_tcrpmhc_mean": float(cpi[:2, 2:].mean()),
            "iptm_tcrpep_max": float(cpi[:2, 3].max()),
            "pae_min_tcrpmhc": float(np.minimum(cpp[:2, 2:], cpp[2:, :2].T).min()),
            "pae_min_tcrpep": float(np.minimum(cpp[:2, 3], cpp[3, :2]).min()),
            "global_plddt": float(plddt_100.mean()),
            "cdr3a_plddt": float(plddt_100[c3a_r].mean()) if len(c3a_r) else np.nan,
            "cdr3b_plddt": float(plddt_100[c3b_r].mean()) if len(c3b_r) else np.nan,
            "pep_plddt": float(plddt_100[pep_r].mean()) if len(pep_r) else np.nan,
            "avgipae_pmhc": 0.5 * (ip_m + ip_p),
            "avgipae_tcr": 0.5 * (ip_a + ip_b),
            "pdockq2_pmhc": 0.5 * (pd_m + pd_p),
            "pdockq2_tcr": 0.5 * (pd_a + pd_b),
            "avgipae_pep": ip_p,
            "pdockq2_pep": pd_p,
        }

        h_xyz, h_res = parsed["heavy_xyz"], parsed["heavy_res"]
        for pfx, g1, g2 in [
            ("cdr3a_pep", c3a_r, pep_r),
            ("cdr3b_pep", c3b_r, pep_r),
            ("cdr3_all_pep", c3_all, pep_r),
            ("tcr_pep", tcr_r, pep_r),
            ("tcr_pmhc", tcr_r, pmhc_r),
            ("cdr3_all_mhc", c3_all, mhc_r),
            ("tra_pmhc", tra_r, pmhc_r),
            ("trb_pmhc", trb_r, pmhc_r),
        ]:
            met.update(contact_stats(pfx, g1, g2, h_xyz, h_res, plddt_100, pae_sym, n_tot))

        met["tcr_over_peptide_angle_proxy"] = compute_angle_proxy(h_xyz, h_res, tra_r, trb_r, pep_r, c3_all)

        # Light interface chemistry (<4.5A heavy contacts TCR-pMHC, H-bond <3.5A polar-polar, salt-bridge <4.5A)
        mtcr = np.isin(h_res, tcr_r)
        mpmhc = np.isin(h_res, pmhc_r)
        dtp = cdist(h_xyz[mtcr], h_xyz[mpmhc])
        at, ap = np.where(dtp <= 4.5)
        met["tcr_pmhc_atom_contacts_45a"] = float(len(at))
        tcr_atoms = [parsed["heavy_atom"][i] for i in np.where(mtcr)[0]]
        pmhc_atoms = [parsed["heavy_atom"][i] for i in np.where(mpmhc)[0]]
        tcr_rn = [parsed["heavy_resname"][i] for i in np.where(mtcr)[0]]
        pmhc_rn = [parsed["heavy_resname"][i] for i in np.where(mpmhc)[0]]
        hb, sb, hyd = 0, 0, 0
        for ii, jj in zip(at, ap):
            d = dtp[ii, jj]
            a1, a2 = tcr_atoms[ii], pmhc_atoms[jj]
            r1, r2 = tcr_rn[ii], pmhc_rn[jj]
            if d <= 3.5 and (a1[0] in ("N", "O") and a2[0] in ("N", "O")):
                hb += 1
            if (r1 in POS_RES and r2 in NEG_RES) or (r1 in NEG_RES and r2 in POS_RES):
                if a1 in POLAR_ATOMS and a2 in POLAR_ATOMS:
                    sb += 1
            if r1 in HYDROPHOBIC_RES and r2 in HYDROPHOBIC_RES and a1[0] == "C" and a2[0] == "C":
                hyd += 1
        met["tcr_pmhc_hbonds_35a"] = float(hb)
        met["tcr_pmhc_salt_bridges_45a"] = float(sb)
        met["tcr_pmhc_hydrophobic_45a"] = float(hyd)
        met["beta_alpha_pep_contact_asym"] = float(
            (met["cdr3b_pep_residue_contacts_5a"] - met["cdr3a_pep_residue_contacts_5a"])
            / max(1.0, met["cdr3_all_pep_residue_contacts_5a"])
        )

        # Kabsch-aligned CA coordinates for 5-sample spread (aligned on MHC CA)
        ca_xyz, ca_res = parsed["ca_xyz"], parsed["ca_res"]
        m_ca = ca_xyz[np.isin(ca_res, mhc_r)]
        if len(m_ca) >= 10:
            if ref_mhc_ca is None:
                ref_mhc_ca = m_ca.copy()
                R, tP, tQ = np.eye(3), np.zeros(3), np.zeros(3)
            elif len(m_ca) == len(ref_mhc_ca):
                R, tP, tQ = kabsch_align(m_ca, ref_mhc_ca)
            else:
                R = None
            if R is not None:
                c_aligned = {
                    "pep": (ca_xyz[np.isin(ca_res, pep_r)] - tP) @ R + tQ,
                    "c3a": (ca_xyz[np.isin(ca_res, c3a_r)] - tP) @ R + tQ,
                    "c3b": (ca_xyz[np.isin(ca_res, c3b_r)] - tP) @ R + tQ,
                    "tcr": (ca_xyz[np.isin(ca_res, tcr_r)] - tP) @ R + tQ,
                }
                aligned_coords[k] = c_aligned

        per_sample.append(met)

    out = {"pair_id": pid}
    if not per_sample:
        return out

    # Identify best sample by ranking_score
    best_row = max(per_sample, key=lambda x: x["ranking_score"] if np.isfinite(x["ranking_score"]) else -1.0)
    skip_keys = {"sample"}
    for key in best_row:
        if key in skip_keys:
            continue
        vals = np.array([m[key] for m in per_sample], dtype=np.float64)
        fin = vals[np.isfinite(vals)]
        out[f"af3_best_{key}"] = float(best_row[key]) if np.isfinite(best_row[key]) else np.nan
        if len(fin) > 0:
            out[f"af3_mean_{key}"] = float(fin.mean())
            out[f"af3_std_{key}"] = float(fin.std())
            out[f"af3_min_{key}"] = float(fin.min())
            out[f"af3_max_{key}"] = float(fin.max())
        else:
            out[f"af3_mean_{key}"] = np.nan
            out[f"af3_std_{key}"] = np.nan
            out[f"af3_min_{key}"] = np.nan
            out[f"af3_max_{key}"] = np.nan

    # Cross-sample CA RMSD after MHC alignment
    ks = sorted(aligned_coords.keys())
    for reg in ("pep", "c3a", "c3b", "tcr"):
        rmsds = []
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                a1, a2 = aligned_coords[ks[i]][reg], aligned_coords[ks[j]][reg]
                if len(a1) > 0 and len(a1) == len(a2):
                    rmsds.append(float(np.sqrt(((a1 - a2) ** 2).sum(axis=1).mean())))
        out[f"af3_ens_rmsd_mean_{reg}"] = float(np.mean(rmsds)) if rmsds else np.nan
        out[f"af3_ens_rmsd_min_{reg}"] = float(np.min(rmsds)) if rmsds else np.nan

    # Shear / angular spread across TCR centroids anchored on MHC
    cents = [aligned_coords[k]["tcr"].mean(axis=0) for k in ks if len(aligned_coords[k]["tcr"]) > 0]
    if len(cents) >= 2:
        C = np.vstack(cents)
        out["af3_ens_tcr_centroid_spread"] = float(np.sqrt(((C - C.mean(axis=0)) ** 2).sum(axis=1).mean()))
    else:
        out["af3_ens_tcr_centroid_spread"] = np.nan

    return out


def main():
    t0 = time.time()
    df = pd.read_csv(CSV_IN)
    rows = df[["pair_id", "a_cdr3_start", "a_cdr3_end", "b_cdr3_start", "b_cdr3_end"]].to_dict("records")
    n_workers = min(48, os.cpu_count() or 8)
    print(f"Extracting AF3 features for {len(rows)} complexes across 5 samples using {n_workers} workers...")
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        feats = list(ex.map(extract_one_complex, rows, chunksize=8))
    fdf = pd.DataFrame(feats)
    fdf.to_csv(CSV_OUT, index=False, float_format=FLOAT_FMT)
    print(f"Wrote {CSV_OUT} shape={fdf.shape} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

