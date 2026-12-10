"""
M13 stage 2 -- the enFoldX 106-feature set, extracted from Boltz-2 outputs.

Feature list reproduced exactly from enFoldX's own scripts/extract_features.py
and the paper's Methods (M = 106 per structure):

  pLDDT, pAE : global mean (2)
               per-chain mean/max/min/std (4 chains x 4 agg x 2 metrics = 32)
  pTM        : global (1) + per-chain mean (4)
  ipAE       : mean/max/min/std over the PAE submatrix of each chain pair
               (6 pairs x 4 = 24)
               and of CDR3a/CDR3b against MHC and peptide (2 x 2 x 4 = 16)
  ipTM       : per chain pair (6) + global (1)
  contact    : mean + max between each chain pair (6 x 2 = 12)
               and CDR3a/b against MHC and peptide (2 x 2 x 2 = 8)
                                                            --------
                                                               106

Deviation: AF3 emits `contact_probs` (P[representative atoms within 8 A]).
Boltz-2 does not. We build a soft contact from the predicted coordinates,
    c_ij = sigmoid((8 - d_ij) / 1.0)      d = min heavy-atom distance
which is 0.5 exactly at the 8 A threshold AF3 uses and saturates either side.
enFoldX report that changing their contact definition "did not change
performance significantly", so this substitution is in the spirit of the method.

Ensemble aggregation follows enFoldX: for each of the M features we store the
mean and the standard deviation across the K structures -> 2M = 212 features.
Writes data/processed/enfoldx_features.csv (one row per complex).
"""
import argparse, json, os, sys, glob, time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = "/data/work/dream"
PRED = f"{ROOT}/data/structures/cplx/out/boltz_results_yaml/predictions"
IDX = f"{ROOT}/data/structures/cplx/index.csv"
OUT = f"{ROOT}/data/processed/enfoldx_features.csv"
CHAINS = ["A", "B", "M", "P"]
THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}


def parse_pdb_residues(path):
    """-> (chain_of_residue array, list of per-residue coordinate arrays) in file order"""
    order, res = [], {}
    with open(path) as fh:
        for ln in fh:
            if not ln.startswith(("ATOM  ", "HETATM")):
                continue
            if (ln[76:78].strip() or ln[12:16].strip()[:1]).upper() == "H":
                continue
            rn = ln[17:20].strip()
            if rn not in THREE2ONE:
                continue
            key = (ln[21], int(ln[22:26]))
            if key not in res:
                res[key] = []
                order.append(key)
            res[key].append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
    ch = np.array([k[0] for k in order])
    coords = [np.asarray(res[k], dtype=np.float32) for k in order]
    return ch, coords


def soft_contact_matrix(ch, coords):
    """residue x residue soft contact; min heavy-atom distance through a sigmoid"""
    n = len(coords)
    cen = np.stack([c.mean(0) for c in coords])
    # coarse screen on centroids so we only do the exact min-dist where it matters
    dc = np.linalg.norm(cen[:, None, :] - cen[None, :, :], axis=2)
    C = np.zeros((n, n), dtype=np.float32)
    cand = np.argwhere(dc < 30.0)
    for i, j in cand:
        if j < i:
            continue
        d = np.sqrt(((coords[i][:, None, :] - coords[j][None, :, :]) ** 2).sum(-1)).min()
        v = 1.0 / (1.0 + np.exp((d - 8.0) / 1.0))
        C[i, j] = C[j, i] = v
    return C


def agg4(x, prefix, out):
    out[f"avg_{prefix}"] = float(np.mean(x))
    out[f"min_{prefix}"] = float(np.min(x))
    out[f"max_{prefix}"] = float(np.max(x))
    out[f"std_{prefix}"] = float(np.std(x))


def features_one_structure(pdb, conf_json, pae, plddt, row):
    ch, coords = parse_pdb_residues(pdb)
    n = len(coords)
    if pae.shape[0] != n or plddt.shape[0] != n:
        return None
    C = soft_contact_matrix(ch, coords)
    idx = {c: np.where(ch == c)[0] for c in CHAINS}
    if any(len(idx[c]) == 0 for c in CHAINS):
        return None

    conf = json.load(open(conf_json))
    f = {}
    f["ptm"] = float(conf.get("ptm", 0.0))
    f["iptm"] = float(conf.get("iptm", 0.0))
    cptm = conf.get("chains_ptm", {})
    pci = conf.get("pair_chains_iptm", {})
    for i, c in enumerate(CHAINS):
        f[f"chain_ptm_{c}"] = float(cptm.get(str(i), 0.0))
    for i, c1 in enumerate(CHAINS):
        for j, c2 in enumerate(CHAINS):
            if c1 < c2:
                try:
                    f[f"chain_pair_iptm_{c1}_{c2}"] = float(pci[str(i)][str(j)])
                except Exception:
                    f[f"chain_pair_iptm_{c1}_{c2}"] = 0.0

    f["avg_plddt"] = float(np.mean(plddt))
    f["avg_pae"] = float(np.mean(pae))

    for c in CHAINS:
        ii = idx[c]
        agg4(plddt[ii], f"plddt_{c}", f)
        agg4(pae[np.ix_(ii, ii)], f"pae_{c}", f)

    for a in range(4):
        for b in range(a + 1, 4):
            c1, c2 = CHAINS[a], CHAINS[b]
            i1, i2 = idx[c1], idx[c2]
            sub = np.concatenate([pae[np.ix_(i1, i2)].ravel(), pae[np.ix_(i2, i1)].ravel()])
            agg4(sub, f"pae_interaction_{c1}_{c2}", f)
            cs = C[np.ix_(i1, i2)]
            f[f"avg_contact_probs_{c1}_{c2}"] = float(cs.mean())
            f[f"max_contact_probs_{c1}_{c2}"] = float(cs.max())

    a_cdr3 = idx["A"][int(row.a_cdr3_start):int(row.a_cdr3_end)]
    b_cdr3 = idx["B"][int(row.b_cdr3_start):int(row.b_cdr3_end)]
    for tag, loop in (("cdr3a", a_cdr3), ("cdr3b", b_cdr3)):
        if len(loop) == 0:
            return None
        for c in ("M", "P"):
            i2 = idx[c]
            sub = np.concatenate([pae[np.ix_(loop, i2)].ravel(), pae[np.ix_(i2, loop)].ravel()])
            agg4(sub, f"pae_interaction_{tag}_{c}", f)
            cs = C[np.ix_(loop, i2)]
            f[f"avg_contact_probs_{tag}_{c}"] = float(cs.mean())
            f[f"max_contact_probs_{tag}_{c}"] = float(cs.max())
    return f


def process_complex(args):
    tag, a0, a1, b0, b1, pred_dir = args

    class _Row:
        pass
    row = _Row()
    row.a_cdr3_start, row.a_cdr3_end = a0, a1
    row.b_cdr3_start, row.b_cdr3_end = b0, b1

    models = sorted(glob.glob(f"{pred_dir}/{tag}/{tag}_model_*.pdb"))
    per = []
    for m in models:
        k = m.rsplit("_model_", 1)[1].split(".")[0]
        cj = f"{pred_dir}/{tag}/confidence_{tag}_model_{k}.json"
        pz = f"{pred_dir}/{tag}/pae_{tag}_model_{k}.npz"
        lz = f"{pred_dir}/{tag}/plddt_{tag}_model_{k}.npz"
        if not all(os.path.exists(x) for x in (cj, pz, lz)):
            continue
        pae = np.load(pz)["pae"].astype(np.float32)
        plddt = np.load(lz)["plddt"].astype(np.float32)
        f = features_one_structure(m, cj, pae, plddt, row)
        if f is not None:
            per.append((int(k), f))
    if not per:
        return None
    per.sort()
    keys = sorted(per[0][1].keys())
    M = np.array([[p[1][k] for k in keys] for p in per], dtype=np.float64)
    rec = {"complex_id": tag, "n_models": len(per)}
    for ki, k in enumerate(keys):
        rec[f"s0_{k}"] = M[0, ki]
    for ki, k in enumerate(keys):
        rec[f"mean_{k}"] = M[:, ki].mean()
        rec[f"std_{k}"] = M[:, ki].std()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=PRED)
    ap.add_argument("--idx", default=IDX)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    ix = pd.read_csv(args.idx).set_index("complex_id")
    tags = sorted(os.listdir(args.pred)) if os.path.isdir(args.pred) else []
    tasks = [
        (tag, int(ix.loc[tag, "a_cdr3_start"]), int(ix.loc[tag, "a_cdr3_end"]),
         int(ix.loc[tag, "b_cdr3_start"]), int(ix.loc[tag, "b_cdr3_end"]), args.pred)
        for tag in tags if tag in ix.index
    ]
    print(f"[m13b] {len(tasks)} predicted complexes ({args.workers} workers)", flush=True)
    rows = []
    nmiss = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, rec in enumerate(ex.map(process_complex, tasks, chunksize=16)):
            if rec is None:
                nmiss += 1
            else:
                rows.append(rec)
            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    nfeat = sum(1 for c in df.columns if c.startswith("s0_"))
    print(f"[m13b] {len(df)} complexes, M={nfeat} per structure, "
          f"{df.shape[1]-2} columns total ({nmiss} skipped, {time.time()-t0:.1f}s) -> {args.out}")


if __name__ == "__main__":
    main()
