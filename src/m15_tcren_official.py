"""
M15 -- the OFFICIAL TCRen potential (antigenomics/tcren, data/TCRen_potential.csv)
applied to our Boltz-2 TCR-pMHC complexes.

TCRen (Karnaukhov et al., Nat Comput Sci 2024) scores a modelled complex by
summing a residue-residue statistical potential over the TCR-peptide contacts:

    E = sum over contacting (tcr residue a, peptide residue b) of e(a, b)
    score = -E                       (favourable = low energy = high score)

Contacts are heavy-atom pairs within 5 A, which is the cutoff the repository's
own specification uses ("the existing 5 A contact cutoff", docs/INVENTORY_PATTERN_SPEC.md).

This differs from our M12 in two ways that matter:
  * the potential is theirs, fitted on their curated structure reference,
    not re-derived by us from 220 STCRDab structures;
  * the contacts come from an actual predicted 3-D complex rather than from a
    conserved relative-position contact map.
So M15 vs M12 separates "whose potential" from "where the contacts come from".

Variants:
  M15a_tcren_official_cdr3 : CDR3a + CDR3b residues against the peptide
  M15b_tcren_official_all  : every TCR residue against the peptide
Both are training-free; there is nothing to fit.
"""
import os, sys, glob, json
import numpy as np
import pandas as pd

sys.path.insert(0, "/data/work/dream/src")

ROOT = "/data/work/dream"
PRED = f"{ROOT}/data/structures/cplx/out/boltz_results_yaml/predictions"
IDX = f"{ROOT}/data/structures/cplx/index.csv"
POT = f"{ROOT}/external/tcren/data/TCRen_potential.csv"
RES = f"{ROOT}/results"
CUTOFF = 5.0

THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}


def load_potential():
    d = pd.read_csv(POT)
    e = {}
    for a, b, v in d[["residue.aa.from", "residue.aa.to", "TCRen"]].itertuples(index=False):
        e[(a, b)] = float(v)
    print(f"[m15] official TCRen potential: {len(e)} residue pairs, "
          f"range {min(e.values()):.3f}..{max(e.values()):.3f}")
    return e


def parse(path):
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
                res[key] = [THREE2ONE[rn], []]
                order.append(key)
            res[key][1].append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
    return [(k[0], res[k][0], np.asarray(res[k][1], dtype=np.float32)) for k in order]


def score_complex(resl, pot, row, cdr3_only):
    pep = [(i, r) for i, r in enumerate(resl) if r[0] == "P"]
    if not pep:
        return None
    tcr_idx = []
    for ch, lo, hi in (("A", int(row.a_cdr3_start), int(row.a_cdr3_end)),
                       ("B", int(row.b_cdr3_start), int(row.b_cdr3_end))):
        pos = [i for i, r in enumerate(resl) if r[0] == ch]
        tcr_idx += pos[lo:hi] if cdr3_only else pos
    E, n = 0.0, 0
    for ti in tcr_idx:
        ca = resl[ti][2]
        for pi, pr in pep:
            d = np.sqrt(((ca[:, None, :] - pr[2][None, :, :]) ** 2).sum(-1)).min()
            if d <= CUTOFF:
                v = pot.get((resl[ti][1], pr[1]))
                if v is None:
                    v = pot.get((pr[1], resl[ti][1]), 0.0)
                E += v
                n += 1
    return E, n


def main():
    from common import auc01
    from sklearn.metrics import roc_auc_score
    pot = load_potential()
    ix = pd.read_csv(IDX).set_index("complex_id")
    tags = sorted(os.listdir(PRED)) if os.path.isdir(PRED) else []
    print(f"[m15] {len(tags)} predicted complexes")

    recs = []
    for t, tag in enumerate(tags):
        if tag not in ix.index:
            continue
        row = ix.loc[tag]
        pdbs = sorted(glob.glob(f"{PRED}/{tag}/{tag}_model_*.pdb"))
        if not pdbs:
            continue
        per = {"cdr3": [], "all": []}
        ncon = []
        for p in pdbs:
            resl = parse(p)
            for key, flag in (("cdr3", True), ("all", False)):
                out = score_complex(resl, pot, row, flag)
                if out is not None:
                    per[key].append(out[0])
                    if flag:
                        ncon.append(out[1])
        if not per["cdr3"]:
            continue
        recs.append(dict(complex_id=tag, peptide=row.peptide, hla=row.hla,
                         label=int(row.label), neg_type=row.neg_type, split=row.split,
                         e_cdr3=float(np.mean(per["cdr3"])),
                         e_all=float(np.mean(per["all"])),
                         n_contacts=float(np.mean(ncon)) if ncon else 0.0))
        if (t + 1) % 50 == 0:
            print(f"  {t+1}/{len(tags)}", flush=True)

    d = pd.DataFrame(recs)
    d.to_csv(f"{ROOT}/data/processed/tcren_official_scores.csv", index=False)
    print(f"[m15] scored {len(d)} complexes; mean CDR3-peptide contacts "
          f"{d.n_contacts.mean():.1f}")

    te = d[d.split == "test"].copy()
    if te.label.nunique() < 2:
        print("[m15] no usable test rows yet")
        return

    for name, col, notes in [
        ("M15a_tcren_official_cdr3", "e_cdr3",
         "Official TCRen potential summed over CDR3a/b-peptide contacts (5 A heavy atom) "
         "in Boltz-2 complexes; training-free."),
        ("M15b_tcren_official_all", "e_all",
         "Official TCRen potential summed over all TCR-peptide contacts in Boltz-2 "
         "complexes; training-free."),
    ]:
        s = -te[col].to_numpy()                      # score = -energy
        per = []
        for pep, g in te.assign(s=s).groupby("peptide"):
            if g.label.nunique() < 2:
                continue
            per.append((pep, roc_auc_score(g.label, g.s), auc01(g.label.to_numpy(), g.s.to_numpy()), len(g)))
        perd = pd.DataFrame(per, columns=["peptide", "auroc", "auc01", "n"])
        met = {"model": name, "notes": notes,
               "macro_auroc": float(perd.auroc.mean()) if len(perd) else float("nan"),
               "macro_auc01": float(perd.auc01.mean()) if len(perd) else float("nan"),
               "n_eval_peptides": int(len(perd)),
               "auroc_all": float(roc_auc_score(te.label, s))}
        for nt in ("within", "across"):
            m = (te.label == 1) | (te.neg_type == nt)
            sub = te[m]
            met[f"auroc_{nt}"] = (float(roc_auc_score(sub.label, -sub[col]))
                                  if sub.label.nunique() > 1 else float("nan"))
        met["shortcut_gap"] = met["auroc_across"] - met["auroc_within"]
        print(f"\n=== {name} ===")
        for k in ("macro_auroc", "macro_auc01", "auroc_all", "auroc_within",
                  "auroc_across", "shortcut_gap", "n_eval_peptides"):
            print(f"  {k:18s} {met[k]:.4f}" if isinstance(met[k], float) else f"  {k:18s} {met[k]}")
        json.dump(met, open(f"{RES}/{name}_metrics.json", "w"), indent=2)
        perd.to_csv(f"{RES}/{name}_per_peptide.csv", index=False)
        pd.DataFrame({"complex_id": te.complex_id, "peptide": te.peptide, "hla": te.hla,
                      "label": te.label, "neg_type": te.neg_type, "score": s}
                     ).to_csv(f"{RES}/{name}_predictions.csv.gz", index=False)


if __name__ == "__main__":
    main()
