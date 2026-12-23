"""
M27 -- Improvement #1: Continuous All-Atom Biophysical Interface Energy Decomposition
across the 5,000 x 5-seed Boltz-2 TCR-pMHC complexes (strictly interface-only, no TCR-M scaffold).

For each structure (model_0..4), computes between TCR (CDR3a/b and full TCR A+B) and Peptide (P):
  1. Soft-core Lennard-Jones 12-6 vdW attraction (evdw_attr) and steric clash repulsion (evdw_rep)
  2. Screened Coulomb electrostatics with distance-dependent dielectric (eps = 4*r) + Debye screening
  3. Geometry-aware orientation-dependent H-bond energy (heavy-atom donor/acceptor angles + distance)
  4. Lazaridis-Karplus Gaussian desolvation energy (eef1/fa_sol style polar burial penalty vs apolar gain)
  5. Buried unsatisfied polar atom count on peptide & CDR3 (high burial without H-bond partner)
  6. Local atomic packing density / shape complementarity proxy at the TCR-peptide interface

Aggregates per complex: mean, std, min (best-energy seed), and Boltzmann-weighted mean across 5 seeds.
Writes data/processed/physics_energy_5k.csv keyed by complex_id.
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

# CSV float precision.  pandas' default writes the full float64
# round-trip repr (up to 17 significant digits); these features come
# from 5-seed structure predictions whose seed-to-seed spread is in
# the third decimal, so the extra digits are float noise, not signal.
# 6 significant digits: no order reversals, max relative error 5e-6.
FLOAT_FMT = "%.6g"

ROOT = "/data/work/dream"
PRED = f"{ROOT}/data/structures/cplx_5k/predictions"
IDX = f"{ROOT}/data/structures/cplx_5k/index.csv"
OUT = f"{ROOT}/data/processed/physics_energy_5k.csv"

THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}

VDW_R = {"C": 1.90, "N": 1.75, "O": 1.60, "S": 2.00}
VDW_EPS = {"C": 0.11, "N": 0.17, "O": 0.21, "S": 0.25}
# Lazaridis-Karplus free energy of solvation (kcal/mol) & reference volume / correlation length
LK_DG_FREE = {"C": 1.80, "N": -10.0, "O": -10.0, "S": -2.5}
LK_VOL = {"C": 21.0, "N": 15.0, "O": 12.0, "S": 24.0}
LK_LAMBDA = {"C": 3.5, "N": 3.5, "O": 3.5, "S": 3.5}

# Partial/formal charges on heavy atoms for screened electrostatics
BACKBONE_Q = {"N": -0.35, "O": -0.45, "C": 0.40}
SIDECHAIN_Q = {
    ("ARG", "NH1"): 0.45, ("ARG", "NH2"): 0.45, ("ARG", "NE"): 0.20,
    ("LYS", "NZ"): 0.90,
    ("HIS", "ND1"): 0.15, ("HIS", "NE2"): 0.15,
    ("ASP", "OD1"): -0.50, ("ASP", "OD2"): -0.50,
    ("GLU", "OE1"): -0.50, ("GLU", "OE2"): -0.50,
    ("SER", "OG"): -0.30, ("THR", "OG1"): -0.30, ("TYR", "OH"): -0.30,
    ("ASN", "OD1"): -0.35, ("ASN", "ND2"): 0.25,
    ("GLN", "OE1"): -0.35, ("GLN", "NE2"): 0.25,
    ("TRP", "NE1"): 0.20,
}

# H-bond donor / acceptor roles on heavy atoms
DONOR_ATOMS = {
    "N", "NE", "NH1", "NH2", "NZ", "ND1", "NE2", "ND2", "OG", "OG1", "OH", "NE1", "SG"
}
ACCEPTOR_ATOMS = {
    "O", "OXT", "OD1", "OD2", "OE1", "OE2", "OG", "OG1", "OH", "ND1", "NE2", "SD"
}


def parse_pdb_atoms(path):
    """Parse heavy atoms with residue membership, coords, element, atom name, charge, donor/acceptor."""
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
            if rn not in THREE2ONE:
                continue
            ch = ln[21]
            if ch not in ("A", "B", "M", "P"):
                continue
            key = (ch, int(ln[22:26]))
            if key not in res:
                res[key] = [rn, []]
                order.append(key)
            xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            q = BACKBONE_Q.get(aname, SIDECHAIN_Q.get((rn, aname), 0.0))
            is_don = (aname == "N" and rn != "PRO") or (aname in DONOR_ATOMS and aname != "N")
            is_acc = aname in ACCEPTOR_ATOMS
            res[key][1].append((xyz, elem, aname, q, is_don, is_acc))

    by_chain = {"A": [], "B": [], "M": [], "P": []}
    for key in order:
        rn, alist = res[key]
        xyz = np.array([a[0] for a in alist], dtype=np.float32)
        elem = [a[1] for a in alist]
        rad = np.array([VDW_R.get(e, 1.85) for e in elem], dtype=np.float32)
        eps = np.array([VDW_EPS.get(e, 0.12) for e in elem], dtype=np.float32)
        q = np.array([a[3] for a in alist], dtype=np.float32)
        don = np.array([a[4] for a in alist], dtype=bool)
        acc = np.array([a[5] for a in alist], dtype=bool)
        dg_f = np.array([LK_DG_FREE.get(e, 0.0) for e in elem], dtype=np.float32)
        vol = np.array([LK_VOL.get(e, 18.0) for e in elem], dtype=np.float32)

        # Estimate heavy-atom covalent base vector (mean of bonded neighbors <= 1.75 A) for H-bond angle
        n_a = len(xyz)
        dmat = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
        cov = (dmat > 0.4) & (dmat <= 1.78)
        base_dir = np.zeros_like(xyz)
        for i in range(n_a):
            nbrs = np.where(cov[i])[0]
            if len(nbrs) > 0:
                v = xyz[nbrs].mean(axis=0) - xyz[i]
                nv = np.linalg.norm(v)
                if nv > 1e-4:
                    base_dir[i] = v / nv

        by_chain[key[0]].append({
            "xyz": xyz, "rad": rad, "eps": eps, "q": q,
            "don": don, "acc": acc, "dg_f": dg_f, "vol": vol,
            "base": base_dir, "cen": xyz.mean(0),
        })
    return by_chain


def pack_res_list(rlist):
    return {
        "xyz": np.vstack([r["xyz"] for r in rlist]),
        "rad": np.concatenate([r["rad"] for r in rlist]),
        "eps": np.concatenate([r["eps"] for r in rlist]),
        "q": np.concatenate([r["q"] for r in rlist]),
        "don": np.concatenate([r["don"] for r in rlist]),
        "acc": np.concatenate([r["acc"] for r in rlist]),
        "dg_f": np.concatenate([r["dg_f"] for r in rlist]),
        "vol": np.concatenate([r["vol"] for r in rlist]),
        "base": np.vstack([r["base"] for r in rlist]),
    }


def compute_pair_energy(T, P, prefix):
    """Compute decomposed all-atom interface energy terms between atom sets T and P."""
    tx, px = T["xyz"], P["xyz"]
    diff = px[None, :, :] - tx[:, None, :]  # (Nt, Np, 3) vector T -> P
    d = np.sqrt((diff ** 2).sum(axis=-1) + 1e-8)

    # Cut off far pairs for efficiency (electrostatics up to 11 A, vdW/LK up to 8 A)
    active = d <= 11.0
    if not active.any():
        return {
            f"{prefix}_vdw_attr": 0.0, f"{prefix}_vdw_rep": 0.0,
            f"{prefix}_elec": 0.0, f"{prefix}_hbond_e": 0.0, f"{prefix}_hbond_geom_n": 0.0,
            f"{prefix}_lk_solv": 0.0, f"{prefix}_lk_apolar": 0.0, f"{prefix}_lk_polar": 0.0,
            f"{prefix}_unsat_pol": 0.0, f"{prefix}_pack_dens": 0.0, f"{prefix}_dG_tot": 0.0,
        }

    ti, pi = np.where(active)
    rij = d[ti, pi]
    v_tp = diff[ti, pi] / rij[:, None]  # unit vector T -> P

    # 1. Soft-core LJ 12-6 vdW
    r0 = T["rad"][ti] + P["rad"][pi]
    eps_ij = np.sqrt(T["eps"][ti] * P["eps"][pi])
    m_vdw = rij <= 8.0
    ratio = np.where(m_vdw, r0 / np.maximum(rij, 0.5 * r0), 0.0)
    # Cap repulsive term softly so Boltz local clashes stay smooth
    lj = eps_ij * (ratio ** 12 - 2.0 * (ratio ** 6))
    lj_attr = float(np.where(m_vdw & (lj < 0), lj, 0.0).sum())
    lj_rep = float(np.clip(np.where(m_vdw & (lj > 0), lj, 0.0), 0.0, 6.0).sum())

    # 2. Screened Coulomb electrostatics (332 kcal*A/(mol*e^2), eps(r)=4*r, Debye kappa=0.125/A)
    qq = T["q"][ti] * P["q"][pi]
    m_el = np.abs(qq) > 1e-4
    if m_el.any():
        r_el = np.maximum(rij[m_el], 2.2)
        e_elec = float((332.0 * qq[m_el] * np.exp(-0.125 * r_el) / (4.0 * r_el * r_el)).sum())
    else:
        e_elec = 0.0

    # 3. Geometry-aware H-bond energy (distance <= 3.6 A + donor/acceptor base angles)
    m_hb_cand = rij <= 3.6
    e_hb = 0.0
    n_hb_geom = 0.0
    hb_satisfied_p = np.zeros(len(px), dtype=bool)
    hb_satisfied_t = np.zeros(len(tx), dtype=bool)
    if m_hb_cand.any():
        t_h = ti[m_hb_cand]
        p_h = pi[m_hb_cand]
        r_h = rij[m_hb_cand]
        u_tp = v_tp[m_hb_cand]
        # Donor T -> Acceptor P, OR Donor P -> Acceptor T
        da_tp = T["don"][t_h] & P["acc"][p_h]
        da_pt = P["don"][p_h] & T["acc"][t_h]
        is_hb = da_tp | da_pt
        if is_hb.any():
            th_i, ph_i, rh_i, uh = t_h[is_hb], p_h[is_hb], r_h[is_hb], u_tp[is_hb]
            # Base direction points away from atom toward covalent partner; sp3/sp2 H-bond has angle >= 105 deg (-cos >= 0.26)
            cos_t = np.einsum("ij,ij->i", T["base"][th_i], uh)
            cos_p = np.einsum("ij,ij->i", P["base"][ph_i], -uh)
            ang_ok = np.clip((-cos_t) / 0.35, 0.0, 1.0) * np.clip((-cos_p) / 0.35, 0.0, 1.0)
            dist_score = np.exp(-((rh_i - 2.85) / 0.45) ** 2)
            strength = ang_ok * dist_score
            e_hb = float((-2.2 * strength).sum())
            good = strength > 0.25
            n_hb_geom = float(good.sum())
            if good.any():
                hb_satisfied_t[th_i[good]] = True
                hb_satisfied_p[ph_i[good]] = True

    # 4. Lazaridis-Karplus Gaussian desolvation
    m_lk = (rij <= 6.5) & (rij >= 1.5)
    if m_lk.any():
        tl, pl, rl = ti[m_lk], pi[m_lk], rij[m_lk]
        rt, rp = T["rad"][tl], P["rad"][pl]
        # Mutual exclusion desolvation contribution
        c_t = (2.0 * LK_DG_FREE["C"] if False else 1.0)
        g_tp = (T["dg_f"][tl] / (2.0 * np.pi ** 1.5 * 3.5 * rl * rl)) * np.exp(-((rl - rt) / 3.5) ** 2) * P["vol"][pl]
        g_pt = (P["dg_f"][pl] / (2.0 * np.pi ** 1.5 * 3.5 * rl * rl)) * np.exp(-((rl - rp) / 3.5) ** 2) * T["vol"][tl]
        # Negative dg_f (polar N/O) -> burying gives POSITIVE penalty (-dg_f > 0); apolar C (dg_f > 0) -> negative gain
        # LK formula: DeltaG_solv = - sum_j (2 * dg_free_i / ...) * V_j  (actually dg_free < 0 for polar means burial costs +energy!)
        lk_terms_t = -g_tp
        lk_terms_p = -g_pt
        e_lk_tot = float((lk_terms_t + lk_terms_p).sum())
        e_lk_apo = float(np.where(T["dg_f"][tl] > 0, lk_terms_t, 0.0).sum() + np.where(P["dg_f"][pl] > 0, lk_terms_p, 0.0).sum())
        e_lk_pol = float(np.where(T["dg_f"][tl] < 0, lk_terms_t, 0.0).sum() + np.where(P["dg_f"][pl] < 0, lk_terms_p, 0.0).sum())
    else:
        e_lk_tot = e_lk_apo = e_lk_pol = 0.0

    # 5. Buried unsatisfied polar atoms (polar atom within 4.2 A of partner without geometric H-bond)
    m_close = rij <= 4.2
    close_t = np.zeros(len(tx), dtype=bool)
    close_p = np.zeros(len(px), dtype=bool)
    if m_close.any():
        close_t[ti[m_close]] = True
        close_p[pi[m_close]] = True
    pol_t = T["don"] | T["acc"]
    pol_p = P["don"] | P["acc"]
    unsat = float((pol_t & close_t & (~hb_satisfied_t)).sum() + (pol_p & close_p & (~hb_satisfied_p)).sum())

    # 6. Local atomic packing density (mean partner atoms within 5.5 A per contacting peptide atom)
    m_55 = rij <= 5.5
    pack_dens = float(m_55.sum() / max(close_p.sum(), 1))

    dG_tot = 0.55 * lj_attr + 0.45 * lj_rep + 0.50 * e_elec + 1.0 * e_hb + 0.35 * e_lk_tot

    return {
        f"{prefix}_vdw_attr": lj_attr,
        f"{prefix}_vdw_rep": lj_rep,
        f"{prefix}_elec": e_elec,
        f"{prefix}_hbond_e": e_hb,
        f"{prefix}_hbond_geom_n": n_hb_geom,
        f"{prefix}_lk_solv": e_lk_tot,
        f"{prefix}_lk_apolar": e_lk_apo,
        f"{prefix}_lk_polar": e_lk_pol,
        f"{prefix}_unsat_pol": unsat,
        f"{prefix}_pack_dens": pack_dens,
        f"{prefix}_dG_tot": dG_tot,
    }


def score_one_pdb(pdb_path, a0, a1, b0, b1):
    ch = parse_pdb_atoms(pdb_path)
    if any(len(ch[c]) == 0 for c in ("A", "B", "M", "P")):
        return None
    ca = ch["A"][a0:a1]
    cb = ch["B"][b0:b1]
    if not ca or not cb:
        return None
    P = pack_res_list(ch["P"])
    C3 = pack_res_list(ca + cb)
    TCR = pack_res_list(ch["A"] + ch["B"])

    f = {}
    f.update(compute_pair_energy(C3, P, "e_cdr3_P"))
    f.update(compute_pair_energy(TCR, P, "e_tcr_P"))
    return f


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
    per.sort(key=lambda x: x[0])
    keys = sorted(per[0][1].keys())
    mat = np.array([[p[1][k] for k in keys] for p in per], dtype=np.float64)
    rec = {"complex_id": cid}
    # Boltzmann weights across 5 seeds based on e_cdr3_P_dG_tot
    dg_col = keys.index("e_cdr3_P_dG_tot")
    dgs = mat[:, dg_col]
    bw = np.exp(-np.clip((dgs - dgs.min()) / 2.0, 0.0, 20.0))
    bw = bw / bw.sum()

    for ki, k in enumerate(keys):
        rec[f"mean_{k}"] = float(mat[:, ki].mean())
        rec[f"std_{k}"] = float(mat[:, ki].std())
        if k.endswith(("dG_tot", "vdw_attr", "hbond_e", "elec", "lk_solv")):
            rec[f"min_{k}"] = float(mat[:, ki].min())
            rec[f"boltz_{k}"] = float((bw * mat[:, ki]).sum())
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    t0 = time.time()
    ix = pd.read_csv(IDX)
    tasks = [
        (r.complex_id, int(r.a_cdr3_start), int(r.a_cdr3_end),
         int(r.b_cdr3_start), int(r.b_cdr3_end), PRED)
        for r in ix.itertuples(index=False)
        if os.path.isdir(f"{PRED}/{r.complex_id}")
    ]
    if args.limit > 0:
        tasks = tasks[:args.limit]
    print(f"[m27] computing continuous physics energy decomposition for {len(tasks)} complexes ({args.workers} workers)...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(process_complex, tasks, chunksize=16)):
            if res is not None:
                rows.append(res)
            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)
    df = pd.DataFrame(rows).sort_values("complex_id").reset_index(drop=True)
    df.to_csv(args.out, index=False, float_format=FLOAT_FMT)
    print(f"[m27] wrote {len(df)} complexes x {df.shape[1]} cols -> {args.out} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
