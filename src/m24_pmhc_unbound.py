"""
M24 -- Stage 2: Prepare & fold the 142 unique unbound pMHC (M+P) structures
from cplx_5k/index.csv using Boltz-2 (5-seed ensemble), then extract bound-vs-unbound
induced-fit & confidence-normalization features.

Usage:
  1. Prepare inputs:   python src/m24_pmhc_unbound.py --prep
  2. Run Boltz-2:      CUDA_VISIBLE_DEVICES=0 env/boltz/bin/boltz predict ...
  3. Extract deltas:   python src/m24_pmhc_unbound.py --extract
"""
import argparse
import glob
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

ROOT = "/data/work/dream"
IDX_5K = f"{ROOT}/data/structures/cplx_5k/index.csv"
CPLX_PRED = f"{ROOT}/data/structures/cplx_5k/predictions"
PMHC_DIR = f"{ROOT}/data/structures/pmhc_5k"
OUT_PMHC_IDX = f"{PMHC_DIR}/index.csv"
OUT_FEAT = f"{ROOT}/data/processed/pmhc_delta_features_5k.csv"

THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}


def prep_inputs():
    os.makedirs(f"{PMHC_DIR}/yaml", exist_ok=True)
    os.makedirs(f"{PMHC_DIR}/msa", exist_ok=True)
    ix = pd.read_csv(IDX_5K)
    uq = ix[["peptide", "hla", "mhc_seq"]].drop_duplicates(["peptide", "hla"]).sort_values(["peptide", "hla"]).reset_index(drop=True)

    rows = []
    for i, r in enumerate(uq.itertuples(index=False)):
        pid = f"P5_{i:04d}"
        tag = r.hla.replace("*", "_").replace(":", "_")
        src_msa = f"{ROOT}/data/structures/cplx_5k/msa/{tag}.a3m"
        if os.path.exists(src_msa):
            dst_msa = f"{PMHC_DIR}/msa/{tag}.a3m"
            if not os.path.exists(dst_msa):
                os.link(src_msa, dst_msa)
            msa_line = f"msa/{tag}.a3m"
        else:
            msa_line = "empty"

        y = [
            "version: 1",
            "sequences:",
            f"  - protein:\n      id: M\n      sequence: {r.mhc_seq}\n      msa: {msa_line}",
            f"  - protein:\n      id: P\n      sequence: {r.peptide}\n      msa: empty",
        ]
        with open(f"{PMHC_DIR}/yaml/{pid}.yaml", "w") as fh:
            fh.write("\n".join(y) + "\n")
        rows.append({"pmhc_id": pid, "peptide": r.peptide, "hla": r.hla, "mhc_len": len(r.mhc_seq), "pep_len": len(r.peptide)})

    pd.DataFrame(rows).to_csv(OUT_PMHC_IDX, index=False)
    print(f"[m24] prepped {len(rows)} unique pMHC YAMLs -> {PMHC_DIR}/yaml/")


def parse_ca(pdb_path, target_chains=("M", "P")):
    order, res = [], {}
    with open(pdb_path) as fh:
        for ln in fh:
            if not ln.startswith(("ATOM  ", "HETATM")):
                continue
            aname = ln[12:16].strip()
            if aname != "CA":
                continue
            ch = ln[21]
            if ch not in target_chains:
                continue
            if ln[17:20].strip() not in THREE2ONE:
                continue
            key = (ch, int(ln[22:26]))
            if key not in res:
                res[key] = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
                order.append(key)
    out = {c: [] for c in target_chains}
    for k in order:
        out[k[0]].append(res[k])
    return {c: np.asarray(v, dtype=np.float64) for c, v in out.items()}


def kabsch_rmsd(P_fit, Q_fit, P_eval, Q_eval):
    if len(P_fit) < 3 or len(P_eval) != len(Q_eval) or len(P_eval) == 0:
        return 0.0
    pc, qc = P_fit.mean(0), Q_fit.mean(0)
    H = (P_fit - pc).T @ (Q_fit - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    al = (P_eval - pc) @ R.T + qc
    return float(np.sqrt(((al - Q_eval) ** 2).sum(1).mean()))


def summarize_unbound_pmhc():
    pmhc_ix = pd.read_csv(OUT_PMHC_IDX)
    pred_root = f"{PMHC_DIR}/out/boltz_results_yaml/predictions"
    stats = {}
    for r in pmhc_ix.itertuples(index=False):
        pdir = f"{pred_root}/{r.pmhc_id}"
        pdbs = sorted(glob.glob(f"{pdir}/{r.pmhc_id}_model_*.pdb"))
        if not pdbs:
            continue
        plddt_P_means, pae_MP_means, pde_MP_means, iptms, ptms = [], [], [], [], []
        ca_models = []
        for p in pdbs:
            k = p.rsplit("_model_", 1)[1].split(".")[0]
            cj = f"{pdir}/confidence_{r.pmhc_id}_model_{k}.json"
            pz = f"{pdir}/pae_{r.pmhc_id}_model_{k}.npz"
            dz = f"{pdir}/pde_{r.pmhc_id}_model_{k}.npz"
            lz = f"{pdir}/plddt_{r.pmhc_id}_model_{k}.npz"
            if not all(os.path.exists(x) for x in (cj, pz, dz, lz)):
                continue
            ca = parse_ca(p, ("M", "P"))
            lm, lp = len(ca["M"]), len(ca["P"])
            if lm == 0 or lp == 0:
                continue
            plddt = np.load(lz)["plddt"].astype(np.float32)
            pae = np.load(pz)["pae"].astype(np.float32)
            pde = np.load(dz)["pde"].astype(np.float32)
            if len(plddt) != lm + lp:
                continue
            conf = json.load(open(cj))
            plddt_P_means.append(float(plddt[lm:].mean()))
            pae_MP_means.append(float(np.concatenate([pae[:lm, lm:].ravel(), pae[lm:, :lm].ravel()]).mean()))
            pde_MP_means.append(float(np.concatenate([pde[:lm, lm:].ravel(), pde[lm:, :lm].ravel()]).mean()))
            iptms.append(float(conf.get("iptm", 0.0)))
            ptms.append(float(conf.get("ptm", 0.0)))
            ca_models.append((int(k), ca["M"], ca["P"]))
        if not ca_models:
            continue
        ca_models.sort(key=lambda x: x[0])
        # Unbound peptide RMSD across 5 seeds
        rmsd_unb = []
        ref_M, ref_P = ca_models[0][1], ca_models[0][2]
        for _, m_ca, p_ca in ca_models[1:]:
            rmsd_unb.append(kabsch_rmsd(m_ca, ref_M, p_ca, ref_P))
        stats[(r.peptide, r.hla)] = {
            "unb_plddt_P_mean": float(np.mean(plddt_P_means)),
            "unb_plddt_P_std": float(np.std(plddt_P_means)),
            "unb_pae_MP_mean": float(np.mean(pae_MP_means)),
            "unb_pde_MP_mean": float(np.mean(pde_MP_means)),
            "unb_iptm_mean": float(np.mean(iptms)),
            "unb_ptm_mean": float(np.mean(ptms)),
            "unb_pep_rmsd_5seed": float(np.mean(rmsd_unb)) if rmsd_unb else 0.0,
            "ref_M": ref_M,
            "ref_P": ref_P,
            "all_MP": [(m, p) for _, m, p in ca_models],
        }
    return stats


_UNB_STATS = None


def _init_worker(u):
    global _UNB_STATS
    _UNB_STATS = u


def _extract_one(args):
    cid, pep, hla = args
    u = _UNB_STATS.get((pep, hla))
    if u is None:
        return None
    pdir = f"{CPLX_PRED}/{cid}"
    pdbs = sorted(glob.glob(f"{pdir}/{cid}_model_*.pdb"))
    if not pdbs:
        return None
    rmsd_to_unb0, rmsd_to_unb_min, rmsd_mid_to_unb0 = [], [], []
    for p in pdbs:
        ca = parse_ca(p, ("M", "P"))
        if len(ca["M"]) != len(u["ref_M"]) or len(ca["P"]) != len(u["ref_P"]):
            continue
        r0 = kabsch_rmsd(ca["M"], u["ref_M"], ca["P"], u["ref_P"])
        rmsd_to_unb0.append(r0)
        r_all = [kabsch_rmsd(ca["M"], m_u, ca["P"], p_u) for m_u, p_u in u["all_MP"]]
        rmsd_to_unb_min.append(min(r_all))
        # Central peptide TCR-facing residues (positions 3..-2)
        if len(ca["P"]) >= 7:
            pc, qc = ca["M"].mean(0), u["ref_M"].mean(0)
            H = (ca["M"] - pc).T @ (u["ref_M"] - qc)
            U, _, Vt = np.linalg.svd(H)
            d = np.sign(np.linalg.det(Vt.T @ U.T))
            R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
            al_P = (ca["P"] - pc) @ R.T + qc
            mid_r = float(np.sqrt(((al_P[3:-2] - u["ref_P"][3:-2]) ** 2).sum(1).mean()))
            rmsd_mid_to_unb0.append(mid_r)
    if not rmsd_to_unb0:
        return None
    return {
        "complex_id": cid,
        "unb_plddt_P_mean": u["unb_plddt_P_mean"],
        "unb_pae_MP_mean": u["unb_pae_MP_mean"],
        "unb_pde_MP_mean": u["unb_pde_MP_mean"],
        "unb_iptm_mean": u["unb_iptm_mean"],
        "unb_pep_rmsd_5seed": u["unb_pep_rmsd_5seed"],
        "induced_fit_pep_rmsd_mean": float(np.mean(rmsd_to_unb0)),
        "induced_fit_pep_rmsd_std": float(np.std(rmsd_to_unb0)),
        "induced_fit_pep_rmsd_min_ensemble": float(np.mean(rmsd_to_unb_min)),
        "induced_fit_pep_mid_rmsd": float(np.mean(rmsd_mid_to_unb0)) if rmsd_mid_to_unb0 else float(np.mean(rmsd_to_unb0)),
    }


def extract_deltas():
    t0 = time.time()
    unb = summarize_unbound_pmhc()
    print(f"[m24] loaded unbound pMHC stats for {len(unb)} (peptide, hla) pairs", flush=True)
    ix = pd.read_csv(IDX_5K)
    tasks = [(r.complex_id, r.peptide, r.hla) for r in ix.itertuples(index=False) if os.path.isdir(f"{CPLX_PRED}/{r.complex_id}")]
    rows = []
    with ProcessPoolExecutor(max_workers=16, initializer=_init_worker, initargs=(unb,)) as ex:
        for i, res in enumerate(ex.map(_extract_one, tasks, chunksize=32)):
            if res is not None:
                rows.append(res)
    df = pd.DataFrame(rows).sort_values("complex_id").reset_index(drop=True)
    df.to_csv(OUT_FEAT, index=False)
    print(f"[m24] wrote {len(df)} complexes x {df.shape[1]} cols -> {OUT_FEAT} ({time.time()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--extract", action="store_true")
    args = ap.parse_args()
    if args.prep:
        prep_inputs()
    if args.extract:
        extract_deltas()


if __name__ == "__main__":
    main()

