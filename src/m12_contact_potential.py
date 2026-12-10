"""
M12  TCRen-style residue-residue contact potential. Training-free.

The idea (Karnaukhov et al., Nat Comput Sci 2024): TCRs dock onto pMHC in a
conserved diagonal orientation, so which CDR3 position touches which peptide
position is roughly the same from complex to complex. If you know, from solved
structures, which amino-acid pairs like to touch each other across that
interface, you can score a new (CDR3, peptide) pair without ever training on
epitope labels -- which is exactly what an unseen peptide needs.

Two stages:
  1. From 222 experimental TCR-pMHC class I structures (STCRDab), count which
     (TCR residue, peptide residue) pairs come within 5 A, and turn the counts
     into a log-odds potential e(a,b) = -log[ f(a,b) / (f(a) f(b)) ].
     Also record WHERE contacts happen: a relative-position contact map between
     normalised CDR3 position and normalised peptide position.
  2. Score a pair by convolving the potential with that map. No labels are used
     at any point, so there is nothing to overfit to the training epitopes.

Reported alongside a variant that uses CDR3beta only, since beta carries most
of the peptide contacts.
"""
import sys, os, glob, json, math, re, time
sys.path.insert(0, "/data/work/dream/src")
import numpy as np
import pandas as pd
from common import load_data, evaluate, RESULTS

STC = "/data/work/dream/data/raw/stcrdab"
AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
       "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
       "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
       "TYR": "Y", "VAL": "V"}
AA = "ACDEFGHIKLMNPQRSTVWY"
AIDX = {a: i for i, a in enumerate(AA)}
CUTOFF = 5.0          # heavy-atom contact distance, Angstrom
NBINS_T, NBINS_P = 8, 9   # relative-position bins for CDR3 and peptide


def read_chains(path, wanted):
    """{chain: [(resseq, aa1, np.array of heavy-atom coords)]} for the wanted chains."""
    out = {c: {} for c in wanted}
    with open(path) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            ch = line[21]
            if ch not in out:
                continue
            if line[76:78].strip() == "H" or line[12:16].strip().startswith("H"):
                continue
            resn = line[17:20].strip()
            aa = AA3.get(resn)
            if aa is None:
                continue
            key = (line[22:27].strip())          # resseq + icode
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            out[ch].setdefault(key, [aa, []])[1].append(xyz)
    res = {}
    for ch, d in out.items():
        items = sorted(d.items(), key=lambda kv: (int("".join(c for c in kv[0] if c.isdigit() or c == "-") or 0), kv[0]))
        res[ch] = [(k, v[0], np.array(v[1], dtype=np.float32)) for k, v in items]
    return res


CDR3_RE = re.compile(r"C(.{5,25}?)[FW]G.G")


def cdr3_span(chain_res):
    """Locate CDR3 by its conserved flanks.

    STCRDab serves the original PDB numbering, not IMGT, so residue numbers are
    not usable. The junction is bounded by the conserved Cys of framework 3 and
    the FGxG / WGxG motif of framework 4, which is how CDR3 is defined in the
    first place, and that works whatever the file's numbering.
    """
    seq = "".join(aa for _, aa, _ in chain_res)
    hits = list(CDR3_RE.finditer(seq))
    if not hits:
        return []
    m = max(hits, key=lambda h: h.start())      # the junction is the last such loop
    return [(i, chain_res[i][1], chain_res[i][2])
            for i in range(m.start(1), m.end(1))]


def build_potential():
    """Returns (energy 20x20, contact map NBINS_T x NBINS_P, stats)."""
    meta = pd.read_csv(f"{STC}/class1_tcr.csv")
    pair_counts = np.zeros((20, 20), dtype=np.float64)
    posmap = np.zeros((NBINS_T, NBINS_P), dtype=np.float64)
    posmap_chain = {"a": np.zeros((NBINS_T, NBINS_P)), "b": np.zeros((NBINS_T, NBINS_P))}
    used, skipped = 0, 0

    for r in meta.itertuples(index=False):
        path = f"{STC}/pdb/{r.pdb}.pdb"
        if not os.path.exists(path) or os.path.getsize(path) < 5000:
            skipped += 1
            continue
        chains = [c for c in [r.Achain, r.Bchain, r.antigen_chain] if isinstance(c, str)]
        if len(chains) < 3:
            skipped += 1
            continue
        try:
            res = read_chains(path, set(chains))
        except Exception:
            skipped += 1
            continue
        pep = res.get(r.antigen_chain, [])
        if not (7 <= len(pep) <= 15):
            skipped += 1
            continue
        cdr = {"a": cdr3_span(res.get(r.Achain, [])),
               "b": cdr3_span(res.get(r.Bchain, []))}
        if len(cdr["a"]) + len(cdr["b"]) < 6:
            skipped += 1
            continue
        used += 1
        npep = len(pep)
        # alpha and beta sit on opposite halves of the peptide, so each chain
        # gets its own position map; merging them smears the geometry away
        for ch, loop in cdr.items():
            nt = len(loop)
            if nt == 0:
                continue
            for i, (_, a_t, xyz_t) in enumerate(loop):
                for j, (_, a_p, xyz_p) in enumerate(pep):
                    d = np.sqrt(((xyz_t[:, None, :] - xyz_p[None, :, :]) ** 2).sum(-1)).min()
                    if d <= CUTOFF:
                        pair_counts[AIDX[a_t], AIDX[a_p]] += 1
                        bt = min(NBINS_T - 1, int(i / nt * NBINS_T))
                        bp = min(NBINS_P - 1, int(j / npep * NBINS_P))
                        posmap_chain[ch][bt, bp] += 1
                        posmap[bt, bp] += 1

    tot = pair_counts.sum()
    fa = pair_counts.sum(1) / tot
    fb = pair_counts.sum(0) / tot
    fab = pair_counts / tot
    expected = np.outer(fa, fb)
    with np.errstate(divide="ignore", invalid="ignore"):
        energy = -np.log((fab + 1e-6) / (expected + 1e-6))
    posmap = posmap / posmap.sum()
    for k in posmap_chain:
        t = posmap_chain[k].sum()
        posmap_chain[k] = posmap_chain[k] / t if t > 0 else posmap_chain[k]
    return energy, posmap, posmap_chain, dict(structures_used=used, skipped=skipped,
                                              contacts=int(tot))


def score_one(tcr, pep, energy, pm):
    """Convolve the potential with one chain's contact map."""
    nt, npep = len(tcr), len(pep)
    if nt == 0 or npep == 0:
        return 0.0
    tb = [min(NBINS_T - 1, int(i / nt * NBINS_T)) for i in range(nt)]
    pb = [min(NBINS_P - 1, int(j / npep * NBINS_P)) for j in range(npep)]
    tc = [AIDX.get(c, -1) for c in tcr]
    pc = [AIDX.get(c, -1) for c in pep]
    s = 0.0
    for i, ti in enumerate(tc):
        if ti < 0:
            continue
        for j, pj in enumerate(pc):
            if pj < 0:
                continue
            w = pm[tb[i], pb[j]]
            if w > 0:
                s += w * energy[ti, pj]
    return -s / math.sqrt(nt * npep)


def score_pairs(df, energy, posmap, posmap_chain, mode="beta"):
    """mode: 'beta' = CDR3b only; 'paired' = CDR3b and CDR3a, each with its own map."""
    cache = {}
    out = np.zeros(len(df), dtype=np.float64)
    pep_arr = df.peptide.to_numpy()
    a_arr = df.cdr3a.fillna("").to_numpy()
    b_arr = df.cdr3b.to_numpy()
    for k in range(len(df)):
        key = (a_arr[k], b_arr[k], pep_arr[k], mode)
        v = cache.get(key)
        if v is None:
            pep = pep_arr[k]
            v = score_one(b_arr[k], pep, energy, posmap_chain["b"])
            if mode == "paired":
                v = 0.65 * v + 0.35 * score_one(a_arr[k], pep, energy, posmap_chain["a"])
            cache[key] = v
        out[k] = v
    return out


def main():
    t0 = time.time()
    cache = f"{RESULTS}/m12_potential.npz"
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        energy, posmap = z["energy"], z["posmap"]
        posmap_chain = {"a": z["pm_a"], "b": z["pm_b"]}
        stats = json.loads(str(z["stats"]))
    else:
        energy, posmap, posmap_chain, stats = build_potential()
        np.savez(cache, energy=energy, posmap=posmap, pm_a=posmap_chain["a"],
                 pm_b=posmap_chain["b"], stats=json.dumps(stats))
    print(f"[m12] potential from {stats['structures_used']} structures, "
          f"{stats['contacts']} contacts, {stats['skipped']} skipped ({time.time()-t0:.0f}s)", flush=True)

    flat = [(energy[i, j], AA[i], AA[j]) for i in range(20) for j in range(20)]
    flat.sort()
    print("  most favourable pairs:", [f"{a}-{b}:{e:+.2f}" for e, a, b in flat[:8]])
    print("  least favourable     :", [f"{a}-{b}:{e:+.2f}" for e, a, b in flat[-8:]])
    print("  beta contact map (CDR3 bin x peptide bin), row sums:",
          np.round(posmap_chain["b"].sum(1), 3).tolist())
    print("  peptide positions touched most (beta):",
          np.round(posmap_chain["b"].sum(0), 3).tolist())

    tr, te = load_data()
    base = (f"TCRen-style residue contact potential built from {stats['structures_used']} "
            f"experimental TCR-pMHC class I structures (STCRDab), {CUTOFF} A heavy-atom "
            f"cutoff, {stats['contacts']} contacts. No training and no epitope labels are "
            f"used at any point. ")
    for mode, name, extra in [
        ("beta", "M12_contact_potential", "CDR3b only, beta's own position map."),
        ("paired", "M12b_contact_potential_paired",
         "CDR3b and CDR3a, each convolved with its own chain's position map, 0.65/0.35."),
    ]:
        s = score_pairs(te, energy, posmap, posmap_chain, mode=mode)
        evaluate(te, s, name, base + extra + f" {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
