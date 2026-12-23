"""
Fast Protenix-v2 100-pair feature extractor (runs on syntax over pt2_test100/out).
Parses all 5 diffusion samples (sample_0..4) per complex:
  - summary_confidence_sample_{i}.json (iptm, ptm, gpde, plddt, chain_pair_iptm, chain_pair_pae_*, chain_pair_gpde)
  - sample_{i}.cif (3D coordinates + pLDDT B-factor -> CDR3-pep distance/contacts, salt bridges, H-bonds, crossing angle, alpha/beta asymmetry, ensemble RMSD)
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os
import sys
import time
import numpy as np
import pandas as pd

# CSV float precision.  pandas' default writes the full float64
# round-trip repr (up to 17 significant digits); these features come
# from 5-seed structure predictions whose seed-to-seed spread is in
# the third decimal, so the extra digits are float noise, not signal.
# 6 significant digits: no order reversals, max relative error 5e-6.
FLOAT_FMT = "%.6g"

META_CSV = "/gpfs/jaeohshin/work/dream/vdjdb_af3_100/vdjdb_af3_100.csv"
OUT_ROOT = "/gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/out"
OUT_CSV = "/gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/vdjdb_pt2_100_features.csv"

POS_RES = {"ARG", "LYS", "HIS"}
NEG_RES = {"ASP", "GLU"}
HYD_RES = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO"}
N_CH = {"A": 0, "B": 1, "M": 2, "P": 3}


def parse_cif_atoms(cif_path):
    """Fast vectorized parser for Protenix-v2 _atom_site loop (heavy atoms only)."""
    chains, resids, resnames, anames, bfacs, coords, elems = [], [], [], [], [], [], []
    cols = []
    in_atom = False
    with open(cif_path, "r") as fh:
        for line in fh:
            if line.startswith("_atom_site."):
                cols.append(line.strip().split(".")[1])
                in_atom = True
                continue
            if in_atom and (line.startswith("ATOM ") or line.startswith("HETATM ")):
                parts = line.split()
                if not cols:
                    continue
                # Protenix exact column positions verified in smoke check:
                # 0:group_PDB 1:type_symbol 2:label_atom_id 4:label_comp_id 5:label_asym_id 7:label_seq_id 13:B_iso 14:x 15:y 16:z
                elem = parts[1]
                if elem.startswith("H"):
                    continue
                chains.append(parts[5])
                resnames.append(parts[4])
                anames.append(parts[2])
                resids.append(int(parts[7]))
                bfacs.append(float(parts[13]))
                coords.append((float(parts[14]), float(parts[15]), float(parts[16])))
                elems.append(elem)
            elif in_atom and line.startswith("#"):
                if chains:
                    break
    return (
        np.array(chains),
        np.array(resids, dtype=np.int32),
        np.array(resnames),
        np.array(anames),
        np.array(bfacs, dtype=np.float32),
        np.array(coords, dtype=np.float32),
        np.array(elems),
    )


def kabsch_align(P, Q):
    """Align P onto Q returning rotated P."""
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    P0 = P - cP
    Q0 = Q - cQ
    H = P0.T @ Q0
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return cP, cQ, R


def crossing_angle_deg(mhc_ca, pep_ca, tra_ca, trb_ca):
    if len(pep_ca) < 3 or len(tra_ca) < 5 or len(trb_ca) < 5:
        return np.nan
    v_pep = pep_ca[-1] - pep_ca[0]
    v_tcr = trb_ca.mean(axis=0) - tra_ca.mean(axis=0)
    n1 = np.linalg.norm(v_pep)
    n2 = np.linalg.norm(v_tcr)
    if n1 < 1e-6 or n2 < 1e-6:
        return np.nan
    cos = np.clip(np.dot(v_pep, v_tcr) / (n1 * n2), -1.0, 1.0)
    ang = float(np.degrees(np.arccos(cos)))
    return ang


def extract_one(row):
    cid = row["complex_id"] if "complex_id" in row else row["pair_id"]
    a_s, a_e = int(row["a_cdr3_start"]) + 1, int(row["a_cdr3_end"])
    b_s, b_e = int(row["b_cdr3_start"]) + 1, int(row["b_cdr3_end"])
    pred_dir = os.path.join(OUT_ROOT, cid, "seed_1", "predictions")
    if not os.path.isdir(pred_dir):
        return None

    samples = []
    for i in range(5):
        jp = os.path.join(pred_dir, f"{cid}_summary_confidence_sample_{i}.json")
        cp = os.path.join(pred_dir, f"{cid}_sample_{i}.cif")
        if os.path.exists(jp) and os.path.exists(cp):
            samples.append((i, json.load(open(jp)), cp))
    if not samples:
        return None

    # Sort descending by ranking_score so index 0 is best
    samples.sort(key=lambda x: x[1].get("ranking_score", 0.0), reverse=True)

    per_sample_conf = []
    per_sample_geom = []
    aligned_coords = []
    ref_mhc_ca = None

    for idx_s, js, cp in samples:
        cp_iptm = np.array(js["chain_pair_iptm"], dtype=float)
        cp_pae_mean = np.array(js["chain_pair_pae_mean"], dtype=float)
        cp_pae_min = np.array(js["chain_pair_pae_min"], dtype=float)
        cp_gpde = np.array(js["chain_pair_gpde"], dtype=float)
        cp_plddt = np.array(js["chain_pair_plddt"], dtype=float)

        tcr_pmhc_iptm = float(np.mean([cp_iptm[0, 2], cp_iptm[0, 3], cp_iptm[1, 2], cp_iptm[1, 3]]))
        tcr_pep_iptm = float(np.mean([cp_iptm[0, 3], cp_iptm[1, 3]]))
        tcr_pmhc_pae_mean = float(np.mean([cp_pae_mean[0, 2], cp_pae_mean[0, 3], cp_pae_mean[1, 2], cp_pae_mean[1, 3],
                                           cp_pae_mean[2, 0], cp_pae_mean[3, 0], cp_pae_mean[2, 1], cp_pae_mean[3, 1]]))
        tcr_pmhc_pae_min = float(min(cp_pae_min[0, 2], cp_pae_min[0, 3], cp_pae_min[1, 2], cp_pae_min[1, 3],
                                     cp_pae_min[2, 0], cp_pae_min[3, 0], cp_pae_min[2, 1], cp_pae_min[3, 1]))
        tcr_pep_pae_mean = float(np.mean([cp_pae_mean[0, 3], cp_pae_mean[1, 3], cp_pae_mean[3, 0], cp_pae_mean[3, 1]]))
        tcr_pep_pae_min = float(min(cp_pae_min[0, 3], cp_pae_min[1, 3], cp_pae_min[3, 0], cp_pae_min[3, 1]))
        tra_pep_pae_min = float(min(cp_pae_min[0, 3], cp_pae_min[3, 0]))
        trb_pep_pae_min = float(min(cp_pae_min[1, 3], cp_pae_min[3, 1]))
        tcr_pmhc_gpde = float(np.mean([cp_gpde[0, 2], cp_gpde[0, 3], cp_gpde[1, 2], cp_gpde[1, 3]]))
        tcr_pep_gpde = float(np.mean([cp_gpde[0, 3], cp_gpde[1, 3]]))
        tcr_pep_plddt = float(np.mean([cp_plddt[0, 3], cp_plddt[1, 3]]))

        per_sample_conf.append({
            "ranking_score": float(js.get("ranking_score", np.nan)),
            "iptm": float(js.get("iptm", np.nan)),
            "ptm": float(js.get("ptm", np.nan)),
            "gpde": float(js.get("gpde", np.nan)),
            "plddt": float(js.get("plddt", np.nan)),
            "iptm_tcrpmhc": tcr_pmhc_iptm,
            "iptm_tcrpep": tcr_pep_iptm,
            "pae_mean_tcrpmhc": tcr_pmhc_pae_mean,
            "pae_min_tcrpmhc": tcr_pmhc_pae_min,
            "pae_mean_tcrpep": tcr_pep_pae_mean,
            "pae_min_tcrpep": tcr_pep_pae_min,
            "pae_min_trapep": tra_pep_pae_min,
            "pae_min_trbpep": trb_pep_pae_min,
            "gpde_tcrpmhc": tcr_pmhc_gpde,
            "gpde_tcrpep": tcr_pep_gpde,
            "plddt_tcrpep": tcr_pep_plddt,
        })

        ch, res, rname, aname, bfac, xyz, elem = parse_cif_atoms(cp)
        is_ca = aname == "CA"
        m_mhc_ca = (ch == "M") & is_ca
        m_pep = ch == "P"
        m_tra = ch == "A"
        m_trb = ch == "B"
        m_tcr = m_tra | m_trb
        m_pmhc = (ch == "M") | m_pep
        m_c3a = m_tra & (res >= a_s) & (res <= a_e)
        m_c3b = m_trb & (res >= b_s) & (res <= b_e)
        m_c3 = m_c3a | m_c3b

        # Distances TCR <-> pMHC and CDR3 <-> Pep
        d_c3_pep = np.linalg.norm(xyz[m_c3][:, None, :] - xyz[m_pep][None, :, :], axis=-1)
        c3_pep_min = float(d_c3_pep.min()) if d_c3_pep.size else np.nan
        # Residue-residue contacts <= 5.0A between CDR3 and Pep
        c3_keys = np.array([f"{c}_{r}" for c, r in zip(ch[m_c3], res[m_c3])])
        pep_keys = res[m_pep]
        hits = np.argwhere(d_c3_pep <= 5.0)
        res_pairs = set()
        conf_pairs = set()
        bf_c3 = bfac[m_c3]
        bf_pep = bfac[m_pep]
        for ii, jj in hits:
            rp = (c3_keys[ii], int(pep_keys[jj]))
            res_pairs.add(rp)
            if bf_c3[ii] >= 70.0 and bf_pep[jj] >= 70.0:
                conf_pairs.add(rp)

        # Alpha vs Beta contacts with Pep (<= 5.0A)
        d_a_pep = np.linalg.norm(xyz[m_c3a][:, None, :] - xyz[m_pep][None, :, :], axis=-1)
        d_b_pep = np.linalg.norm(xyz[m_c3b][:, None, :] - xyz[m_pep][None, :, :], axis=-1)
        a_res_c = len({(int(res[m_c3a][i]), int(res[m_pep][j])) for i, j in np.argwhere(d_a_pep <= 5.0)}) if d_a_pep.size else 0
        b_res_c = len({(int(res[m_c3b][i]), int(res[m_pep][j])) for i, j in np.argwhere(d_b_pep <= 5.0)}) if d_b_pep.size else 0
        asym = float((b_res_c - a_res_c) / (a_res_c + b_res_c + 1.0))

        # Salt bridges (<=4.5A) & H-bonds (<=3.5A) between TCR and pMHC
        d_tcr_pmhc = np.linalg.norm(xyz[m_tcr][:, None, :] - xyz[m_pmhc][None, :, :], axis=-1)
        el_tcr = elem[m_tcr]
        el_pmhc = elem[m_pmhc]
        pol_tcr = (el_tcr == "N") | (el_tcr == "O")
        pol_pmhc = (el_pmhc == "N") | (el_pmhc == "O")
        hb_idx = np.argwhere((d_tcr_pmhc <= 3.5) & pol_tcr[:, None] & pol_pmhc[None, :])
        hb_cnt = len({(ch[m_tcr][i], int(res[m_tcr][i]), ch[m_pmhc][j], int(res[m_pmhc][j])) for i, j in hb_idx})

        rn_tcr = rname[m_tcr]
        rn_pmhc = rname[m_pmhc]
        pos_t = np.isin(rn_tcr, list(POS_RES)) & (el_tcr == "N")
        neg_t = np.isin(rn_tcr, list(NEG_RES)) & (el_tcr == "O")
        pos_p = np.isin(rn_pmhc, list(POS_RES)) & (el_pmhc == "N")
        neg_p = np.isin(rn_pmhc, list(NEG_RES)) & (el_pmhc == "O")
        sb_mask = (pos_t[:, None] & neg_p[None, :]) | (neg_t[:, None] & pos_p[None, :])
        sb_idx = np.argwhere((d_tcr_pmhc <= 4.5) & sb_mask)
        sb_cnt = len({(ch[m_tcr][i], int(res[m_tcr][i]), ch[m_pmhc][j], int(res[m_pmhc][j])) for i, j in sb_idx})

        # Crossing angle
        ang = crossing_angle_deg(xyz[m_mhc_ca], xyz[m_pep & is_ca], xyz[m_tra & is_ca], xyz[m_trb & is_ca])

        # Align onto first sample MHC CA for ensemble RMSD
        if ref_mhc_ca is None:
            ref_mhc_ca = xyz[m_mhc_ca]
            xyz_al = xyz
        else:
            cP, cQ, R = kabsch_align(xyz[m_mhc_ca], ref_mhc_ca)
            xyz_al = (xyz - cP) @ R + cQ
        aligned_coords.append((xyz_al, m_tcr & is_ca, m_c3a & is_ca, m_c3b & is_ca))

        per_sample_geom.append({
            "cdr3_pep_min_dist": c3_pep_min,
            "cdr3_pep_contacts_5a": float(len(res_pairs)),
            "cdr3_pep_conf_contacts_5a": float(len(conf_pairs)),
            "beta_alpha_pep_asym": asym,
            "tcr_pmhc_hbonds_35a": float(hb_cnt),
            "tcr_pmhc_salt_bridges_45a": float(sb_cnt),
            "crossing_angle": ang,
            "docked": 1.0 if c3_pep_min <= 5.0 else 0.0,
        })

    out = {"complex_id": cid}
    # Aggregate conf + geom across 5 samples
    for src in (per_sample_conf, per_sample_geom):
        keys = list(src[0].keys())
        for k in keys:
            vals = np.array([s[k] for s in src], dtype=float)
            out[f"pt2_best_{k}"] = float(vals[0])
            if np.all(np.isnan(vals)):
                out[f"pt2_mean_{k}"] = np.nan
                out[f"pt2_min_{k}"] = np.nan
                out[f"pt2_max_{k}"] = np.nan
                out[f"pt2_std_{k}"] = np.nan
            else:
                out[f"pt2_mean_{k}"] = float(np.nanmean(vals))
                out[f"pt2_min_{k}"] = float(np.nanmin(vals))
                out[f"pt2_max_{k}"] = float(np.nanmax(vals))
                out[f"pt2_std_{k}"] = float(np.nanstd(vals))

    # Ensemble RMSD & centroid spread across aligned samples
    if len(aligned_coords) > 1:
        tcr_ca_list = [x[x_m] for (x, x_m, _, _) in aligned_coords]
        c3a_ca_list = [x[x_m] for (x, _, x_m, _) in aligned_coords]
        c3b_ca_list = [x[x_m] for (x, _, _, x_m) in aligned_coords]
        cents = np.array([a.mean(axis=0) for a in tcr_ca_list])
        out["pt2_ens_tcr_centroid_spread"] = float(np.mean(np.linalg.norm(cents - cents.mean(axis=0), axis=1)))
        def pair_rmsd(arrs):
            rs = []
            for ii in range(len(arrs)):
                for jj in range(ii + 1, len(arrs)):
                    rs.append(float(np.sqrt(np.mean(np.sum((arrs[ii] - arrs[jj]) ** 2, axis=-1)))))
            return float(np.mean(rs)) if rs else 0.0
        out["pt2_ens_rmsd_mean_tcr"] = pair_rmsd(tcr_ca_list)
        out["pt2_ens_rmsd_mean_c3a"] = pair_rmsd(c3a_ca_list)
        out["pt2_ens_rmsd_mean_c3b"] = pair_rmsd(c3b_ca_list)
    else:
        out["pt2_ens_tcr_centroid_spread"] = 0.0
        out["pt2_ens_rmsd_mean_tcr"] = 0.0
        out["pt2_ens_rmsd_mean_c3a"] = 0.0
        out["pt2_ens_rmsd_mean_c3b"] = 0.0

    return out


def main():
    global OUT_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-csv", default=META_CSV)
    ap.add_argument("--out-root", default=OUT_ROOT)
    ap.add_argument("--out-csv", default=OUT_CSV)
    ap.add_argument("--merge-csv", default="")
    ap.add_argument("--merged-out-csv", default="")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    OUT_ROOT = args.out_root
    t0 = time.time()
    meta = pd.read_csv(args.meta_csv)
    rows_in = [r for _, r in meta.iterrows()]
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(extract_one, rows_in, chunksize=4))
    res = [r for r in res if r is not None]
    df = pd.DataFrame(res)
    df.to_csv(args.out_csv, index=False, float_format=FLOAT_FMT)
    print(f"Saved {args.out_csv} with shape {df.shape} in {time.time() - t0:.1f}s")

    if args.merge_csv and args.merged_out_csv and os.path.exists(args.merge_csv):
        m = pd.read_csv(args.merge_csv)
        full = pd.concat([m, df], ignore_index=True).drop_duplicates(subset=["complex_id"])
        full.to_csv(args.merged_out_csv, index=False, float_format=FLOAT_FMT)
        print(f"Merged {args.merged_out_csv} with shape {full.shape}")


if __name__ == "__main__":
    main()

