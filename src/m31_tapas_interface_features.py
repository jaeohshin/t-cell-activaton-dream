"""
M31 -- Extract TAPAS-inspired interface-local confidence (pDockQ2, avg_ifpae_norm),
confident-residue filtered 5A contacts (pLDDT >= 70 & PAE <= 10), and 3D docking
geometry features across all 5 seeds of the 4,996 Boltz-2 complexes in cplx_5k.

Exact formulas adapted from ha01994/TAPAS:
  - pdockq2_json_interface.py / analyze_model_quality_metrics_common.py (8A CA/CB)
  - extract_af3_geometry_features_immrep25.py (5A heavy-atom contacts, centroids, angle)

Outputs:
  data/processed/tapas_iface_features_5k.csv (keyed by complex_id)
"""
import json
import multiprocessing as mp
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

ROOT = "/data/work/dream"
PRED = f"{ROOT}/data/structures/cplx_5k/predictions"
IDX = f"{ROOT}/data/structures/cplx_5k/index.csv"
OUT = f"{ROOT}/data/processed/tapas_iface_features_5k.csv"

THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}

PDOCKQ2_L = 1.31034849e00
PDOCKQ2_X0 = 8.47326239e01
PDOCKQ2_K = 7.47157696e-02
PDOCKQ2_B = 5.01886443e-03
PLDDT_CONF_CUTOFF = 70.0
PAE_CONF_CUTOFF = 10.0


def calc_pdockq2(ifpae_norm: float, ifplddt_100: float) -> float:
    if ifpae_norm <= 0.0 or ifplddt_100 <= 0.0:
        return 0.0
    prot = ifpae_norm * ifplddt_100
    return float(PDOCKQ2_L / (1.0 + np.exp(-PDOCKQ2_K * (prot - PDOCKQ2_X0))) + PDOCKQ2_B)


def parse_pdb_for_tapas(path: str):
    """
    Fast single-pass PDB parser returning per-residue ordering matching Boltz-2 PAE/pLDDT arrays,
    all heavy-atom coords + residue index, and CA/CB coordinates for 8A pDockQ2.
    """
    res_order = []
    res_map = {}
    heavy_xyz = []
    heavy_res = []
    cacb_xyz = []
    cacb_res = []

    with open(path) as fh:
        for ln in fh:
            if not ln.startswith(("ATOM  ", "HETATM")):
                continue
            aname = ln[12:16].strip()
            elem = (ln[76:78].strip() or aname[:1]).upper()
            if elem == "H":
                continue
            rn = ln[17:20].strip()
            if rn not in THREE2ONE:
                continue
            ch = ln[21]
            key = (ch, int(ln[22:26]))
            ridx = res_map.get(key)
            if ridx is None:
                ridx = len(res_order)
                res_map[key] = ridx
                res_order.append([ch, None, None])  # chain, CA xyz, CB xyz
            xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            heavy_xyz.append(xyz)
            heavy_res.append(ridx)
            if aname == "CA":
                res_order[ridx][1] = xyz
                cacb_xyz.append(xyz)
                cacb_res.append(ridx)
            elif aname == "CB":
                res_order[ridx][2] = xyz
                cacb_xyz.append(xyz)
                cacb_res.append(ridx)

    chains = np.array([x[0] for x in res_order])
    heavy_xyz = np.asarray(heavy_xyz, dtype=np.float32)
    heavy_res = np.asarray(heavy_res, dtype=np.int32)
    cacb_xyz = np.asarray(cacb_xyz, dtype=np.float32)
    cacb_res = np.asarray(cacb_res, dtype=np.int32)
    rep_ca_cb = np.array(
        [x[1] if x[1] is not None else (x[2] if x[2] is not None else (0.0, 0.0, 0.0)) for x in res_order],
        dtype=np.float32,
    )
    has_rep = np.array([(x[1] is not None or x[2] is not None) for x in res_order], dtype=bool)
    return chains, heavy_xyz, heavy_res, cacb_xyz, cacb_res, rep_ca_cb, has_rep


def directed_pdockq2(
    res_interest: np.ndarray,
    res_target: np.ndarray,
    cacb_xyz: np.ndarray,
    cacb_res: np.ndarray,
    rep_ca_cb: np.ndarray,
    has_rep: np.ndarray,
    plddt_100: np.ndarray,
    pae: np.ndarray,
    max_dist: float = 8.0,
):
    """Exact match to TAPAS pdockq2_json_interface.retrieve_stats for one chain vs target chains."""
    mask_i = np.isin(cacb_res, res_interest)
    mask_t = np.isin(cacb_res, res_target)
    if not mask_i.any() or not mask_t.any():
        return 0.0, 0.0, 0.0

    xyz_i = cacb_xyz[mask_i]
    res_i_atoms = cacb_res[mask_i]
    xyz_t = cacb_xyz[mask_t]

    d_atom = cdist(xyz_i, xyz_t)
    hit_i, _ = np.where(d_atom <= max_dist)
    if len(hit_i) == 0:
        return 0.0, 0.0, 0.0

    avg_ifplddt = float(plddt_100[res_i_atoms[hit_i]].mean())

    ri_valid = res_interest[has_rep[res_interest]]
    rt_valid = res_target[has_rep[res_target]]
    if len(ri_valid) == 0 or len(rt_valid) == 0:
        return avg_ifplddt, 0.0, 0.0

    d_res = cdist(rep_ca_cb[ri_valid], rep_ca_cb[rt_valid])
    ii, jj = np.where(d_res <= max_dist)
    if len(ii) == 0:
        return avg_ifplddt, 0.0, 0.0

    pae_vals = pae[ri_valid[ii], rt_valid[jj]]
    avg_ifpae_norm = float(np.mean(1.0 / (1.0 + (pae_vals / 10.0) ** 2)))
    score = calc_pdockq2(avg_ifpae_norm, avg_ifplddt)
    return avg_ifplddt, avg_ifpae_norm, score


def contact_stats_5a(
    prefix: str,
    res_g1: np.ndarray,
    res_g2: np.ndarray,
    heavy_xyz: np.ndarray,
    heavy_res: np.ndarray,
    plddt_100: np.ndarray,
    pae_sym: np.ndarray,
) -> dict[str, float]:
    """Exact match to TAPAS extract_af3_geometry_features_immrep25.contact_features (5.0A)."""
    m1 = np.isin(heavy_res, res_g1)
    m2 = np.isin(heavy_res, res_g2)
    xyz1 = heavy_xyz[m1]
    r1 = heavy_res[m1]
    xyz2 = heavy_xyz[m2]
    r2 = heavy_res[m2]

    if len(xyz1) == 0 or len(xyz2) == 0:
        return {
            f"{prefix}_min_dist": np.nan,
            f"{prefix}_centroid_dist": np.nan,
            f"{prefix}_residue_contacts_5a": 0.0,
            f"{prefix}_confident_residue_contacts_5a": 0.0,
            f"{prefix}_confident_frac_5a": 0.0,
            f"{prefix}_group1_contact_fraction_5a": np.nan,
            f"{prefix}_group2_contact_fraction_5a": np.nan,
        }

    dmat = cdist(xyz1, xyz2)
    min_dist = float(dmat.min())
    cent_dist = float(np.linalg.norm(xyz1.mean(axis=0) - xyz2.mean(axis=0)))

    ai, aj = np.where(dmat <= 5.0)
    if len(ai) == 0:
        return {
            f"{prefix}_min_dist": min_dist,
            f"{prefix}_centroid_dist": cent_dist,
            f"{prefix}_residue_contacts_5a": 0.0,
            f"{prefix}_confident_residue_contacts_5a": 0.0,
            f"{prefix}_confident_frac_5a": 0.0,
            f"{prefix}_group1_contact_fraction_5a": 0.0,
            f"{prefix}_group2_contact_fraction_5a": 0.0,
        }

    rp1 = r1[ai]
    rp2 = r2[aj]
    # Deduplicate (res1, res2) pairs via vectorized 1D encoding
    n_tot = len(plddt_100)
    codes = rp1.astype(np.int64) * n_tot + rp2.astype(np.int64)
    _, uniq_idx = np.unique(codes, return_index=True)
    u1 = rp1[uniq_idx]
    u2 = rp2[uniq_idx]

    n_res_contacts = int(len(u1))
    g1_frac = float(len(np.unique(u1)) / max(1, len(res_g1)))
    g2_frac = float(len(np.unique(u2)) / max(1, len(res_g2)))

    avg_plddt = 0.5 * (plddt_100[u1] + plddt_100[u2])
    pair_pae = pae_sym[u1, u2]
    n_conf = int(np.sum((avg_plddt >= PLDDT_CONF_CUTOFF) & (pair_pae <= PAE_CONF_CUTOFF)))

    return {
        f"{prefix}_min_dist": min_dist,
        f"{prefix}_centroid_dist": cent_dist,
        f"{prefix}_residue_contacts_5a": float(n_res_contacts),
        f"{prefix}_confident_residue_contacts_5a": float(n_conf),
        f"{prefix}_confident_frac_5a": float(n_conf / max(1, n_res_contacts)),
        f"{prefix}_group1_contact_fraction_5a": g1_frac,
        f"{prefix}_group2_contact_fraction_5a": g2_frac,
    }


def extract_seed(pdb_path: str, pae_path: str, plddt_path: str, a_s: int, a_e: int, b_s: int, b_e: int):
    chains, heavy_xyz, heavy_res, cacb_xyz, cacb_res, rep_ca_cb, has_rep = parse_pdb_for_tapas(pdb_path)
    pae = np.load(pae_path)["pae"].astype(np.float32)
    plddt = np.load(plddt_path)["plddt"].astype(np.float32)
    n = len(chains)
    if pae.shape[0] != n or len(plddt) != n:
        return None
    plddt_100 = plddt * (100.0 if float(plddt.max()) <= 1.01 else 1.0)
    pae_sym = 0.5 * (pae + pae.T)

    idx = {c: np.where(chains == c)[0] for c in ("A", "B", "M", "P")}
    if any(len(idx[c]) == 0 for c in ("A", "B", "M", "P")):
        return None

    res_a = idx["A"]
    res_b = idx["B"]
    res_m = idx["M"]
    res_p = idx["P"]
    res_tcr = np.concatenate([res_a, res_b])
    res_pmhc = np.concatenate([res_m, res_p])
    res_cdr3a = res_a[a_s:a_e]
    res_cdr3b = res_b[b_s:b_e]
    res_cdr3_all = np.concatenate([res_cdr3a, res_cdr3b])

    # 1. Bidirectional 8A interface confidence (exact TAPAS pDockQ2 formulation)
    pl_m, pae_m, dq_m = directed_pdockq2(res_m, res_tcr, cacb_xyz, cacb_res, rep_ca_cb, has_rep, plddt_100, pae)
    pl_p, pae_p, dq_p = directed_pdockq2(res_p, res_tcr, cacb_xyz, cacb_res, rep_ca_cb, has_rep, plddt_100, pae)
    pl_a, pae_a, dq_a = directed_pdockq2(res_a, res_pmhc, cacb_xyz, cacb_res, rep_ca_cb, has_rep, plddt_100, pae)
    pl_b, pae_b, dq_b = directed_pdockq2(res_b, res_pmhc, cacb_xyz, cacb_res, rep_ca_cb, has_rep, plddt_100, pae)
    pl_c3, pae_c3, dq_c3 = directed_pdockq2(res_cdr3_all, res_p, cacb_xyz, cacb_res, rep_ca_cb, has_rep, plddt_100, pae)
    pl_p_c3, pae_p_c3, dq_p_c3 = directed_pdockq2(res_p, res_cdr3_all, cacb_xyz, cacb_res, rep_ca_cb, has_rep, plddt_100, pae)

    feats = {
        "avgipae_pmhc": 0.5 * (pae_m + pae_p),
        "avgipae_tcr": 0.5 * (pae_a + pae_b),
        "ifplddt_pmhc": 0.5 * (pl_m + pl_p),
        "ifplddt_tcr": 0.5 * (pl_a + pl_b),
        "pdockq2_pmhc": 0.5 * (dq_m + dq_p),
        "pdockq2_tcr": 0.5 * (dq_a + dq_b),
        "avgipae_pep": pae_p,
        "ifplddt_pep": pl_p,
        "pdockq2_pep": dq_p,
        "avgipae_cdr3_pep": 0.5 * (pae_c3 + pae_p_c3),
        "ifplddt_cdr3_pep": 0.5 * (pl_c3 + pl_p_c3),
        "pdockq2_cdr3_pep": 0.5 * (dq_c3 + dq_p_c3),
    }

    # 2. TAPAS 5A contact & confident-contact geometry
    for name, grp in [("cdr3a", res_cdr3a), ("cdr3b", res_cdr3b), ("cdr3_all", res_cdr3_all), ("tcr", res_tcr)]:
        feats.update(contact_stats_5a(f"{name}_pep", grp, res_p, heavy_xyz, heavy_res, plddt_100, pae_sym))

    # 3. Peptide-vertex TCR-MHC docking angle proxy
    c_tcr = heavy_xyz[np.isin(heavy_res, res_tcr)].mean(axis=0)
    c_pep = heavy_xyz[np.isin(heavy_res, res_p)].mean(axis=0)
    c_mhc = heavy_xyz[np.isin(heavy_res, res_m)].mean(axis=0)
    v1 = c_pep - c_tcr
    v2 = c_pep - c_mhc
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 > 0 and n2 > 0:
        cos_ang = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        feats["tcr_over_peptide_angle_proxy"] = float(np.degrees(np.arccos(cos_ang)))
    else:
        feats["tcr_over_peptide_angle_proxy"] = np.nan

    return feats


def process_complex(row_tuple):
    cid, a_s, a_e, b_s, b_e = row_tuple
    cdir = f"{PRED}/{cid}"
    seed_feats = []
    conf_scores = []

    for m in range(5):
        pdb_p = f"{cdir}/{cid}_model_{m}.pdb"
        pae_p = f"{cdir}/pae_{cid}_model_{m}.npz"
        pl_p = f"{cdir}/plddt_{cid}_model_{m}.npz"
        cj_p = f"{cdir}/confidence_{cid}_model_{m}.json"
        if not (os.path.exists(pdb_p) and os.path.exists(pae_p) and os.path.exists(pl_p) and os.path.exists(cj_p)):
            continue
        f = extract_seed(pdb_p, pae_p, pl_p, int(a_s), int(a_e), int(b_s), int(b_e))
        if f is None:
            continue
        with open(cj_p) as fh:
            cs = float(json.load(fh)["confidence_score"])
        seed_feats.append(f)
        conf_scores.append(cs)

    if not seed_feats:
        return {"complex_id": cid}

    best_idx = int(np.argmax(conf_scores))
    out = {"complex_id": cid}
    keys = list(seed_feats[0].keys())
    for k in keys:
        vals = np.array([sf[k] for sf in seed_feats], dtype=np.float64)
        out[f"tapas_best_{k}"] = float(seed_feats[best_idx][k])
        valid = vals[~np.isnan(vals)]
        if len(valid) > 0:
            out[f"tapas_mean_{k}"] = float(valid.mean())
            out[f"tapas_std_{k}"] = float(valid.std())
            out[f"tapas_min_{k}"] = float(valid.min())
            out[f"tapas_max_{k}"] = float(valid.max())
        else:
            out[f"tapas_mean_{k}"] = np.nan
            out[f"tapas_std_{k}"] = np.nan
            out[f"tapas_min_{k}"] = np.nan
            out[f"tapas_max_{k}"] = np.nan
    return out


def main():
    t0 = time.time()
    ix = pd.read_csv(IDX, usecols=["complex_id", "a_cdr3_start", "a_cdr3_end", "b_cdr3_start", "b_cdr3_end"])
    tasks = list(ix.itertuples(index=False, name=None))
    n_workers = min(24, max(4, (os.cpu_count() or 8) - 2))
    print(f"[m31] Extracting TAPAS interface features for {len(tasks)} complexes using {n_workers} workers...", flush=True)

    rows = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for i, res in enumerate(ex.map(process_complex, tasks, chunksize=32), 1):
            rows.append(res)
            if i % 500 == 0 or i == len(tasks):
                print(f"  processed {i}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, float_format=FLOAT_FMT)
    print(f"[m31] Saved {df.shape} -> {OUT} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

