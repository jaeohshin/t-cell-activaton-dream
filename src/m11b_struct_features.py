"""
M11 stage 1 -- turn Boltz-2 predicted pMHC structures into features.

For each predicted HLA(alpha1/alpha2) + peptide complex we measure what a TCR
would actually see when it lands on the groove:

  per peptide position (padded to 11)
    plddt      model confidence for that residue
    relsasa    residue SASA in the complex / reference max SASA for that AA
               (Shrake-Rupley, implemented here, peptide atoms only but in the
                presence of every HLA atom -- so this is burial by the groove)
    bulge      perpendicular distance of CA from the N-term..C-term axis
               = how much the peptide arches up out of the groove
    updot      sidechain centroid direction . groove-outward normal
               (does the sidechain point at the TCR or into the floor)
    ncont      HLA heavy atoms within 4.5 A
    rim_chg    mean formal charge of contacting HLA residues
    rim_hyd    mean Kyte-Doolittle of contacting HLA residues

  global
    complex_plddt / ptm / iptm from Boltz confidence json
    buried fraction, mean/max bulge, peptide length
    exposure-weighted Atchley profile + exposed charge / hydrophobicity
      -- the chemistry of the surface presented upward, which is the thing
         the CDR3 loops have to complement

Writes data/processed/struct_features.csv keyed by (hla, peptide).
"""
import json, sys, glob, os
import numpy as np

sys.path.insert(0, "/data/work/dream/src")
from features import ATCHLEY

PRED = "/data/work/dream/data/structures/out/boltz_results_yaml/predictions"
OUT = "/data/work/dream/data/processed/struct_features.csv"
LMAX = 11

THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}
# Tien et al. 2013 theoretical max SASA
MAXSASA = {"A": 129, "R": 274, "N": 195, "D": 193, "C": 167, "Q": 225, "E": 223,
           "G": 104, "H": 224, "I": 197, "L": 201, "K": 236, "M": 224, "F": 240,
           "P": 159, "S": 155, "T": 172, "W": 285, "Y": 263, "V": 174}
KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
      "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
      "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}
CHG = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.5}
# element -> vdW radius
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "H": 1.20}


def parse_pdb(path):
    """-> list of (chain, resseq, aa1, atoms) with atoms = list of (name, elem, xyz, bfac)"""
    res = {}
    order = []
    with open(path) as fh:
        for ln in fh:
            if not ln.startswith(("ATOM  ", "HETATM")):
                continue
            name = ln[12:16].strip()
            elem = (ln[76:78].strip() or name[0]).upper()
            if elem == "H":
                continue
            rn = ln[17:20].strip()
            if rn not in THREE2ONE:
                continue
            ch = ln[21]
            seq = int(ln[22:26])
            key = (ch, seq)
            if key not in res:
                res[key] = (ch, seq, THREE2ONE[rn], [])
                order.append(key)
            xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            res[key][3].append((name, elem, xyz, float(ln[60:66])))
    return [res[k] for k in order]


def sphere_points(n=92):
    """golden-spiral points on the unit sphere"""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)


SPHERE = sphere_points(92)
PROBE = 1.4


def sasa_subset(coords, radii, idx):
    """Shrake-Rupley SASA for atoms `idx` in the presence of all atoms."""
    r = radii + PROBE
    out = np.zeros(len(idx))
    for k, a in enumerate(idx):
        pts = coords[a] + r[a] * SPHERE                     # (S,3)
        d = np.linalg.norm(coords[None, :, :] - pts[:, None, :], axis=2)  # (S,N)
        d[:, a] = 1e9
        acc = (d >= r[None, :]).all(axis=1)
        out[k] = 4 * np.pi * r[a] ** 2 * acc.mean()
    return out


def featurize_one(pdb, conf):
    res = parse_pdb(pdb)
    pep = [x for x in res if x[0] == "B"]
    mhc = [x for x in res if x[0] == "A"]
    if not pep or not mhc:
        return None
    coords = np.array([a[2] for x in res for a in x[3]], dtype=np.float64)
    radii = np.array([VDW.get(a[1], 1.7) for x in res for a in x[3]])
    # atom index ranges per residue, in the same flattened order
    spans, o = [], 0
    for x in res:
        spans.append((o, o + len(x[3])))
        o += len(x[3])
    pep_ri = [i for i, x in enumerate(res) if x[0] == "B"]
    mhc_ri = [i for i, x in enumerate(res) if x[0] == "A"]
    mhc_atoms = np.concatenate([np.arange(*spans[i]) for i in mhc_ri])
    mhc_owner = np.concatenate([np.full(spans[i][1] - spans[i][0], i) for i in mhc_ri])

    pep_atoms = np.concatenate([np.arange(*spans[i]) for i in pep_ri])
    sas = sasa_subset(coords, radii, pep_atoms)
    # fold atom SASA back to residues
    pos = 0
    relsasa, plddt = [], []
    for i in pep_ri:
        n = spans[i][1] - spans[i][0]
        aa = res[i][2]
        relsasa.append(sas[pos:pos + n].sum() / MAXSASA[aa])
        plddt.append(np.mean([a[3] for a in res[i][3]]))
        pos += n

    ca = np.array([[a[2] for a in x[3] if a[0] == "CA"][0] for x in pep])
    axis = ca[-1] - ca[0]
    axis = axis / (np.linalg.norm(axis) + 1e-9)
    rel = ca - ca[0]
    bulge = np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)

    pep_cen = coords[pep_atoms].mean(0)
    mhc_cen = coords[mhc_atoms].mean(0)
    up = pep_cen - mhc_cen
    up = up / (np.linalg.norm(up) + 1e-9)

    L = len(pep)
    F = {}
    seq = "".join(x[2] for x in pep)
    for k, (i, x) in enumerate(zip(pep_ri, pep)):
        sc = [a[2] for a in x[3] if a[0] not in ("N", "CA", "C", "O")]
        if sc:
            v = np.array(sc).mean(0) - ca[k]
            updot = float(v @ up / (np.linalg.norm(v) + 1e-9))
        else:
            updot = 0.0
        d = np.linalg.norm(coords[mhc_atoms] - coords[spans[i][0]:spans[i][1]][:, None, :], axis=2)
        near = d.min(axis=0) < 4.5
        ncont = int(near.sum())
        touched = sorted(set(mhc_owner[near].tolist()))
        if touched:
            aas = [res[t][2] for t in touched]
            rim_chg = float(np.mean([CHG.get(a, 0.0) for a in aas]))
            rim_hyd = float(np.mean([KD[a] for a in aas]))
        else:
            rim_chg = rim_hyd = 0.0
        F[f"s_plddt_{k}"] = plddt[k]
        F[f"s_relsasa_{k}"] = relsasa[k]
        F[f"s_bulge_{k}"] = float(bulge[k])
        F[f"s_updot_{k}"] = updot
        F[f"s_ncont_{k}"] = ncont
        F[f"s_rimchg_{k}"] = rim_chg
        F[f"s_rimhyd_{k}"] = rim_hyd
    for k in range(L, LMAX):
        for t in ("plddt", "relsasa", "bulge", "updot", "ncont", "rimchg", "rimhyd"):
            F[f"s_{t}_{k}"] = 0.0

    # the upward-facing surface, exposure-weighted
    w = np.array(relsasa)
    wsum = w.sum() + 1e-9
    at = np.array([ATCHLEY[a] for a in seq])
    for j in range(5):
        F[f"s_expatch_{j}"] = float((w * at[:, j]).sum() / wsum)
    F["s_exp_chg"] = float(sum(w[k] * CHG.get(seq[k], 0.0) for k in range(L)))
    F["s_exp_hyd"] = float(sum(w[k] * KD[seq[k]] for k in range(L)) / wsum)
    F["s_mean_relsasa"] = float(w.mean())
    F["s_buried_frac"] = float((np.array(relsasa) < 0.15).mean())
    F["s_max_bulge"] = float(bulge.max())
    F["s_mean_bulge"] = float(bulge.mean())
    F["s_len"] = L
    for k in ("confidence_score", "ptm", "iptm", "complex_plddt", "complex_iplddt"):
        F[f"s_{k}"] = float(conf.get(k, 0.0))
    return F


def main():
    import pandas as pd
    rows = []
    tags = sorted(os.listdir(PRED))
    for n, tag in enumerate(tags):
        pdb = f"{PRED}/{tag}/{tag}_model_0.pdb"
        cj = f"{PRED}/{tag}/confidence_{tag}_model_0.json"
        if not (os.path.exists(pdb) and os.path.exists(cj)):
            continue
        with open(cj) as fh:
            conf = json.load(fh)
        F = featurize_one(pdb, conf)
        if F is None:
            print(f"  skip {tag}")
            continue
        hla_tag, pep = tag.split("__")
        a, b, c = hla_tag.split("_")          # HLA-A_02_01
        F["hla"] = f"{a}*{b}:{c}"
        F["peptide"] = pep
        rows.append(F)
        if (n + 1) % 25 == 0:
            print(f"  {n+1}/{len(tags)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(f"[m11b] {len(df)} structures, {df.shape[1]-2} features -> {OUT}")


if __name__ == "__main__":
    main()
