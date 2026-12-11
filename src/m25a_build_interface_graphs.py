"""
M25a -- Build scaffold-free 5-seed 3D Bipartite Interface Graph tensors
for all 4,996 valid complexes in data/structures/cplx_5k.

For each complex and each of the K=5 Boltz-2 models, extracts:
  - Node features for CDR3a+CDR3b (max L_t=44) and Peptide (max L_p=11):
    * Physicochemical properties (Atchley 5 factors, hydrophobicity, charge, HBD/HBA, aromatic, volume)
    * Role (CDR3a vs CDR3b vs Peptide) & normalized loop position
    * Per-residue 5-seed pLDDT, min distance to partner, MHC-groove contact proximity,
      5-seed MHC-aligned CA RMSF, 5-seed peptide-aligned CA RMSF
  - Per-seed pairwise edge features between every (tcr_res i, pep_res j) (K=5, 44, 11, E_dim):
    * min heavy-atom distance (scaled), soft contact sigmoid((8-d)/1), contact <=5A flag
    * CA-CA distance (scaled)
    * PAE(i->j), PAE(j->i), PDE(i,j)
    * STCRDab M12 log-odds compatibility energy(aa_i, aa_j)
    * H-bond proxy, salt-bridge, hydrophobic, aromatic contact flags

Strictly excludes V-gene, HLA sequence, and Chain A/B-M scaffold features.
Saves data/processed/interface_graphs_5k.pt (~250 MB).
"""
import argparse
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/data/work/dream/src")
from m22_extra_3d_features import (  # noqa: E402
    AROMATIC_AA,
    HYDROPHOBIC_AA,
    NEG_AA,
    POS_AA,
    align_coords,
    parse_pdb_detailed,
)

ROOT = "/data/work/dream"
PRED = f"{ROOT}/data/structures/cplx_5k/predictions"
IDX = f"{ROOT}/data/structures/cplx_5k/index.csv"
M12_POT = f"{ROOT}/results/m12_potential.npz"
OUT = f"{ROOT}/data/processed/interface_graphs_5k.pt"

AA = "ACDEFGHIKLMNPQRSTVWY"
AIDX = {a: i for i, a in enumerate(AA)}

# Atchley 5 factors (normalized) + Kyte-Doolittle hydropathy + MW/volume proxy + charge + aromatic + H-bond donor/acceptor
# Source: Atchley et al. 2005 PNAS
ATCHLEY = {
    "A": [-0.591, -1.302, -0.733,  1.570, -0.146],
    "C": [-1.343,  0.465, -0.862, -1.020, -0.255],
    "D": [ 1.050,  0.302, -3.656, -0.259, -3.242],
    "E": [ 1.357, -1.453,  1.477,  0.113, -0.837],
    "F": [-1.006, -0.590,  1.891, -0.397,  0.412],
    "G": [-0.384,  1.652,  1.330,  1.045,  2.064],
    "H": [ 0.336, -0.417, -1.673, -1.474, -0.078],
    "I": [-1.239, -0.547,  2.131,  0.393,  0.816],
    "K": [ 1.831, -0.561,  0.533, -0.277,  1.648],
    "L": [-1.019, -0.987, -1.505,  1.266, -0.912],
    "M": [-0.663, -1.524,  2.219, -1.005,  1.212],
    "N": [ 0.945,  0.828,  1.299, -0.169,  0.933],
    "P": [ 0.189,  2.081, -1.628,  0.421, -1.392],
    "Q": [ 0.931, -0.179, -3.005, -0.503, -1.853],
    "R": [ 1.538, -0.055,  1.502,  0.440,  2.897],
    "S": [-0.228,  1.399, -4.760,  0.670, -2.647],
    "T": [-0.032,  0.326,  2.213,  0.908,  1.313],
    "V": [-1.337, -0.279, -0.544,  1.242, -1.262],
    "W": [-0.595,  0.009,  0.672, -2.128, -0.184],
    "Y": [ 0.260,  0.830,  3.097, -0.838,  1.512],
}
KD_HYDRO = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4, "H": -3.2,
    "I": 4.5, "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5,
    "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}

MAX_T = 44
MAX_P = 11
NODE_DIM = 17  # 5 Atchley + hydro + charge + aromatic + hbd + hba + is_cdr3a + is_cdr3b + pos_norm + plddt_m + plddt_s + rmsf_mhc + mhc_prox
EDGE_DIM = 12  # dmin, soft_c, c5, dca, pae_tp, pae_pt, pde_tp, m12_e, hb, sb, hyd, aro

_ENERGY = None


def _init_worker(energy):
    global _ENERGY
    _ENERGY = energy


def aa_props(a):
    at = ATCHLEY[a]
    hy = KD_HYDRO[a] / 4.5
    chg = 1.0 if a in ("R", "K") else (0.5 if a == "H" else (-1.0 if a in ("D", "E") else 0.0))
    aro = 1.0 if a in AROMATIC_AA else 0.0
    hbd = 1.0 if a in ("R", "K", "H", "W", "Y", "S", "T", "N", "Q") else 0.0
    hba = 1.0 if a in ("D", "E", "N", "Q", "S", "T", "Y", "H") else 0.0
    return at + [hy, chg, aro, hbd, hba]  # 10 dims


def process_complex(args):
    cid, a0, a1, b0, b1, pred_dir = args
    models = sorted(glob.glob(f"{pred_dir}/{cid}/{cid}_model_*.pdb"))
    per_seed = []
    for m in models:
        k = int(m.rsplit("_model_", 1)[1].split(".")[0])
        pz = f"{pred_dir}/{cid}/pae_{cid}_model_{k}.npz"
        dz = f"{pred_dir}/{cid}/pde_{cid}_model_{k}.npz"
        lz = f"{pred_dir}/{cid}/plddt_{cid}_model_{k}.npz"
        if not all(os.path.exists(x) for x in (pz, dz, lz)):
            continue
        chains, aa, coords, atoms, ca = parse_pdb_detailed(m)
        pae = np.load(pz)["pae"].astype(np.float32)
        pde = np.load(dz)["pde"].astype(np.float32)
        plddt = np.load(lz)["plddt"].astype(np.float32)
        n = len(coords)
        if pae.shape[0] != n or pde.shape[0] != n or plddt.shape[0] != n:
            continue
        idx = {c: np.where(chains == c)[0] for c in ("A", "B", "M", "P")}
        if any(len(idx[c]) == 0 for c in ("A", "B", "M", "P")):
            continue
        a_cdr3 = idx["A"][a0:a1]
        b_cdr3 = idx["B"][b0:b1]
        iP = idx["P"]
        iM = idx["M"]
        if len(a_cdr3) == 0 or len(b_cdr3) == 0 or len(a_cdr3) + len(b_cdr3) > MAX_T or len(iP) > MAX_P:
            continue
        per_seed.append((k, aa, coords, atoms, ca, pae, pde, plddt, a_cdr3, b_cdr3, iM, iP))

    if not per_seed:
        return None
    per_seed.sort(key=lambda x: x[0])
    K = len(per_seed)

    # Reference topology from seed 0
    _, aa0, _, _, _, _, _, _, a_c0, b_c0, iM0, iP0 = per_seed[0]
    tcr_idx0 = np.concatenate([a_c0, b_c0])
    Lt, Lp = len(tcr_idx0), len(iP0)
    La = len(a_c0)

    # Compute 5-seed MHC-aligned CA coordinates for RMSF
    ca_M_ref = per_seed[0][4][iM0]
    tcr_cas = [per_seed[0][4][tcr_idx0]]
    pep_cas = [per_seed[0][4][iP0]]
    for s in range(1, K):
        ca_s = per_seed[s][4]
        iMs = per_seed[s][10]
        t_s = np.concatenate([per_seed[s][8], per_seed[s][9]])
        p_s = per_seed[s][11]
        tcr_cas.append(align_coords(ca_s[iMs], ca_M_ref, ca_s[t_s]))
        pep_cas.append(align_coords(ca_s[iMs], ca_M_ref, ca_s[p_s]))
    tcr_stack = np.stack(tcr_cas, axis=0)  # (K, Lt, 3)
    pep_stack = np.stack(pep_cas, axis=0)  # (K, Lp, 3)
    tcr_rmsf = np.sqrt(((tcr_stack - tcr_stack.mean(0, keepdims=True)) ** 2).sum(-1).mean(0)) / 5.0
    pep_rmsf = np.sqrt(((pep_stack - pep_stack.mean(0, keepdims=True)) ** 2).sum(-1).mean(0)) / 5.0

    # Per-seed pLDDT & MHC proximity
    tcr_plddt = np.zeros((K, Lt), dtype=np.float32)
    pep_plddt = np.zeros((K, Lp), dtype=np.float32)
    tcr_mprox = np.zeros((K, Lt), dtype=np.float32)
    pep_mprox = np.zeros((K, Lp), dtype=np.float32)

    edges = np.zeros((5, MAX_T, MAX_P, EDGE_DIM), dtype=np.float16)

    for s, (_, aa, coords, atoms, ca, pae, pde, plddt, a_c, b_c, iM, iP) in enumerate(per_seed):
        if s >= 5:
            break
        t_idx = np.concatenate([a_c, b_c])
        tcr_plddt[s] = plddt[t_idx] / 100.0
        pep_plddt[s] = plddt[iP] / 100.0
        ca_M = ca[iM]
        d_tm = np.linalg.norm(ca[t_idx][:, None, :] - ca_M[None, :, :], axis=-1).min(1)
        d_pm = np.linalg.norm(ca[iP][:, None, :] - ca_M[None, :, :], axis=-1).min(1)
        tcr_mprox[s] = np.exp(-d_tm / 8.0)
        pep_mprox[s] = np.exp(-d_pm / 8.0)

        for i_loc, ti in enumerate(t_idx):
            xt = coords[ti]
            aa_t = aa[ti]
            at_t = atoms[ti]
            ca_ti = ca[ti]
            for j_loc, pi in enumerate(iP):
                xp = coords[pi]
                aa_p = aa[pi]
                at_p = atoms[pi]
                dmat = np.sqrt(((xt[:, None, :] - xp[None, :, :]) ** 2).sum(-1))
                dmin = float(dmat.min())
                soft_c = 1.0 / (1.0 + np.exp((dmin - 8.0)))
                c5 = 1.0 if dmin <= 5.0 else 0.0
                dca = float(np.linalg.norm(ca_ti - ca[pi]))
                pae_tp = float(pae[ti, pi]) / 31.75
                pae_pt = float(pae[pi, ti]) / 31.75
                pde_tp = float(pde[ti, pi]) / 10.0
                m12_e = float(_ENERGY[AIDX[aa_t], AIDX[aa_p]])

                hb, sb, hyd, aro = 0.0, 0.0, 0.0, 0.0
                if dmin <= 5.5:
                    if aa_t in AROMATIC_AA and aa_p in AROMATIC_AA:
                        aro = 1.0
                    if dmin <= 4.5 and aa_t in HYDROPHOBIC_AA and aa_p in HYDROPHOBIC_AA:
                        hyd = 1.0
                    if dmin <= 4.5 and ((aa_t in POS_AA and aa_p in NEG_AA) or (aa_t in NEG_AA and aa_p in POS_AA)):
                        sc_t = [q for q, (an, el) in enumerate(at_t) if an not in ("N", "CA", "C", "O") and el in ("N", "O")]
                        sc_p = [q for q, (an, el) in enumerate(at_p) if an not in ("N", "CA", "C", "O") and el in ("N", "O")]
                        if sc_t and sc_p and dmat[np.ix_(sc_t, sc_p)].min() <= 4.5:
                            sb = 1.0
                    if dmin <= 3.5:
                        pol_t = [q for q, (_, el) in enumerate(at_t) if el in ("N", "O")]
                        pol_p = [q for q, (_, el) in enumerate(at_p) if el in ("N", "O")]
                        if pol_t and pol_p and dmat[np.ix_(pol_t, pol_p)].min() <= 3.5:
                            hb = 1.0

                edges[s, i_loc, j_loc] = np.array([
                    min(dmin, 30.0) / 15.0, soft_c, c5, min(dca, 35.0) / 15.0,
                    pae_tp, pae_pt, pde_tp, m12_e, hb, sb, hyd, aro
                ], dtype=np.float16)

    # If fewer than 5 seeds existed, tile last seed
    for s in range(K, 5):
        edges[s] = edges[K - 1]

    node_t = np.zeros((MAX_T, NODE_DIM), dtype=np.float16)
    node_p = np.zeros((MAX_P, NODE_DIM), dtype=np.float16)
    for i_loc, ti in enumerate(tcr_idx0):
        is_a = 1.0 if i_loc < La else 0.0
        is_b = 1.0 - is_a
        pos = (i_loc / max(La - 1, 1)) if is_a else ((i_loc - La) / max(Lt - La - 1, 1))
        feat = aa_props(aa0[ti]) + [
            is_a, is_b, pos,
            float(tcr_plddt[:, i_loc].mean()), float(tcr_plddt[:, i_loc].std()),
            float(tcr_rmsf[i_loc]), float(tcr_mprox[:, i_loc].mean()),
        ]
        node_t[i_loc] = np.array(feat, dtype=np.float16)

    for j_loc, pi in enumerate(iP0):
        pos = j_loc / max(Lp - 1, 1)
        feat = aa_props(aa0[pi]) + [
            0.0, 0.0, pos,
            float(pep_plddt[:, j_loc].mean()), float(pep_plddt[:, j_loc].std()),
            float(pep_rmsf[j_loc]), float(pep_mprox[:, j_loc].mean()),
        ]
        node_p[j_loc] = np.array(feat, dtype=np.float16)

    return cid, node_t, node_p, edges, Lt, Lp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    z = np.load(M12_POT, allow_pickle=True)
    energy = z["energy"]
    ix = pd.read_csv(IDX)
    tasks = [
        (r.complex_id, int(r.a_cdr3_start), int(r.a_cdr3_end),
         int(r.b_cdr3_start), int(r.b_cdr3_end), PRED)
        for r in ix.itertuples(index=False)
        if os.path.isdir(f"{PRED}/{r.complex_id}")
    ]
    print(f"[m25a] building 5-seed interface graphs for {len(tasks)} complexes...", flush=True)
    cids, n_ts, n_ps, edgs, lts, lps = [], [], [], [], [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(energy,)) as ex:
        for i, res in enumerate(ex.map(process_complex, tasks, chunksize=16)):
            if res is not None:
                cid, nt, np_, ed, lt, lp = res
                cids.append(cid)
                n_ts.append(nt)
                n_ps.append(np_)
                edgs.append(ed)
                lts.append(lt)
                lps.append(lp)
            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)

    payload = {
        "complex_id": cids,
        "node_t": torch.from_numpy(np.stack(n_ts, axis=0)),  # (N, 44, 17)
        "node_p": torch.from_numpy(np.stack(n_ps, axis=0)),  # (N, 11, 17)
        "edges": torch.from_numpy(np.stack(edgs, axis=0)),   # (N, 5, 44, 11, 12)
        "lt": torch.tensor(lts, dtype=torch.int16),
        "lp": torch.tensor(lps, dtype=torch.int16),
    }
    torch.save(payload, OUT)
    print(f"[m25a] saved {len(cids)} graphs -> {OUT} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

