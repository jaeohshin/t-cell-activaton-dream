"""
M13 stage 1 -- build FULL TCRab-pMHC complex inputs for the enFoldX recipe.

enFoldX (Levine et al.) is the only publicly available method that outperformed
every IMMREP25 submission on unseen peptides. Its recipe:

    AF3 fold of [TCRa, TCRb, MHC, peptide] -> ensemble of S*K structures
    -> 106 confidence/contact features per structure
    -> mean+std over the ensemble (212 features)
    -> L2-regularised logistic regression

We reproduce the recipe with Boltz-2 in place of AF3 (AF3 needs ~1 TB of
databases and licensed weights). Two deliberate deviations, both documented:

  1. enFoldX folds FULL-LENGTH chains (leader + V + J + C for the TCR, and the
     whole HLA including transmembrane) = ~955 residues. On one 4090 that is
     not affordable for ~800 complexes. We fold the VARIABLE DOMAINS only
     (Va, Vb) plus the HLA alpha1/alpha2 groove (mature 1-182) = ~412 residues,
     13 s/structure. The removed domains do not contact the peptide; this is the
     same reduction TCRdock and TCRmodel2 make.
  2. AF3 emits contact_probs; Boltz-2 does not. We derive a soft contact from
     the predicted coordinates instead (see m13b). The enFoldX paper reports
     that alternative contact definitions did not change their performance.

Full-length TCR chains are reconstructed from V/J gene calls + observed CDR3
with stitchr/thimble (the tool enFoldX itself recommends), then trimmed to the
V domain by locating the germline leader and constant translations.

Writes data/structures/cplx/yaml/<id>.yaml and data/structures/cplx/index.csv
"""
import os, re, sys, glob, subprocess
import numpy as np
import pandas as pd

sys.path.insert(0, "/data/work/dream/src")

ROOT = "/data/work/dream"
OUT = f"{ROOT}/data/structures/cplx"
GERM = "/data/work/chemeleon-admet/env/lib/python3.11/site-packages/Data/HUMAN"
PYBIN = "/data/work/chemeleon-admet/env/bin"
MSA_DIR = f"{ROOT}/data/structures/msa"
L_MHC = 182

# --- subsample sizes (sized to ~4.5 h of folding at 21 s / 5-sample complex)
TEST_POS, TEST_WIT, TEST_ACR = 10, 7, 7     # per test peptide (14 peptides)
TR_PEPTIDES = 36
TR_POS, TR_WIT, TR_ACR = 5, 4, 3            # per train peptide
SEED = 0

CODON = {}
_B = "TCAG"
_AA = ("FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")
for i, b1 in enumerate(_B):
    for j, b2 in enumerate(_B):
        for k, b3 in enumerate(_B):
            CODON[b1 + b2 + b3] = _AA[i * 16 + j * 4 + k]


def translate(nt):
    nt = nt.upper().replace("\n", "")
    return "".join(CODON.get(nt[i:i + 3], "X") for i in range(0, len(nt) - 2, 3))


def load_germline():
    """allele -> {region: aa}"""
    out = {}
    for locus in ("TRA", "TRB"):
        name = None
        buf = []
        for ln in open(f"{GERM}/{locus}.fasta"):
            if ln.startswith(">"):
                if name:
                    out.setdefault(name[0], {})[name[1]] = translate("".join(buf))
                f = ln[1:].split("|")
                name = (f[1], f[4])
                buf = []
            else:
                buf.append(ln.strip())
        if name:
            out.setdefault(name[0], {})[name[1]] = translate("".join(buf))
    return out


def trim_v_domain(chain_aa, v_allele, c_allele, germ):
    """strip the signal peptide and the constant domain -> variable domain only"""
    lead = germ.get(v_allele, {}).get("L-PART1+L-PART2", "")
    s = chain_aa
    if lead:
        lead = lead.rstrip("*")
        if s.startswith(lead):
            s = s[len(lead):]
        else:                                    # allele mismatch: anchor on V-REGION
            v = germ.get(v_allele, {}).get("V-REGION", "")
            if v:
                i = s.find(v[:12])
                if i > 0:
                    s = s[i:]
    # constant domain: anchor on the conserved C-region N-terminus.
    # (translating the germline EX1+..+EX4 entry is not frame-safe, so use motifs)
    # the junction residue varies (N/Y/D...), so anchor one residue in
    for motif in ("IQNPDPAVYQ", "DLKNVFPPEV", "DLNKVFPPEV", "DLRNVTPPKV",
                  "IQNPEPAVYQ"):
        i = s.find(motif)
        if i > 40:
            return s[:i]
    return s


def subsample(df_tr, df_te, rng):
    rows = []

    def take(sub, n):
        if n <= 0 or len(sub) == 0:
            return sub.iloc[[]]
        return sub.sample(min(n, len(sub)), random_state=rng)

    for pep, g in df_te.groupby("peptide"):
        pos = take(g[g.label == 1], TEST_POS)
        wit = take(g[(g.label == 0) & (g.neg_type == "within")], TEST_WIT)
        acr = take(g[(g.label == 0) & (g.neg_type == "across")], TEST_ACR)
        rows += [pos, wit, acr]
    # train peptides: prefer the ones with most positives so sampling is stable
    order = (df_tr[df_tr.label == 1].peptide.value_counts().index.tolist())[:TR_PEPTIDES]
    for pep in order:
        g = df_tr[df_tr.peptide == pep]
        rows += [take(g[g.label == 1], TR_POS),
                 take(g[(g.label == 0) & (g.neg_type == "within")], TR_WIT),
                 take(g[(g.label == 0) & (g.neg_type == "across")], TR_ACR)]
    out = pd.concat(rows, ignore_index=True)
    return out.drop_duplicates(subset=["clone_id", "peptide", "hla", "label"]).reset_index(drop=True)


def mhc_groove():
    seqs, name = {}, None
    for ln in open(f"{ROOT}/data/raw/hla_prot.fasta"):
        if ln.startswith(">"):
            name = ln.split()[1]
            seqs.setdefault(name, "")
        else:
            seqs[name] += ln.strip()
    out = {}
    for allele, s in seqs.items():
        i = s.find("GSHSMRYF")
        if i < 0:
            continue
        key = ":".join(allele.split(":")[:2])
        if key not in out and len(s) >= i + L_MHC:
            out[key] = s[i:i + L_MHC]
    return out


def run_thimble(tcrs, workdir):
    cols = ["TCR_name", "TRAV", "TRAJ", "TRA_CDR3", "TRBV", "TRBJ", "TRB_CDR3",
            "TRAC", "TRBC", "TRA_leader", "TRB_leader", "Linker", "Link_order",
            "TRA_5_prime_seq", "TRA_3_prime_seq", "TRB_5_prime_seq", "TRB_3_prime_seq"]
    t = tcrs.copy()
    for c in cols:
        if c not in t.columns:
            t[c] = ""
    inp = f"{workdir}/thimble_in.tsv"
    outp = f"{workdir}/thimble_out.tsv"
    t[cols].to_csv(inp, sep="\t", index=False)
    env = dict(os.environ, PATH=f"{PYBIN}:{os.environ['PATH']}")
    r = subprocess.run([f"{PYBIN}/thimble", "-i", inp, "-o", outp, "-r", "ab", "-s", "HUMAN"],
                       capture_output=True, text=True, env=env, cwd=workdir)
    print("[thimble]", r.stdout.strip()[-400:] or r.stderr.strip()[-400:])
    cand = outp if os.path.exists(outp) else (outp + ".tsv" if os.path.exists(outp + ".tsv") else None)
    if cand is None:
        raise SystemExit("thimble produced no output")
    return pd.read_csv(cand, sep="\t")


def main():
    from common import load_data
    os.makedirs(f"{OUT}/yaml", exist_ok=True)
    tr, te = load_data()
    rng = SEED
    sub = subsample(tr, te, rng)
    sub["split"] = np.where(sub.index < 0, "", sub["split"])
    print(f"[m13a] sampled {len(sub)} complexes "
          f"(test {(sub.split=='test').sum()}, train {(sub.split=='train').sum()})")
    print(sub.groupby(['split', 'label']).size())

    # ---- unique TCRs -> thimble
    tcr_cols = ["va", "ja", "cdr3a", "vb", "jb", "cdr3b"]
    uq = sub[tcr_cols].drop_duplicates().reset_index(drop=True)
    uq["TCR_name"] = [f"T{i:05d}" for i in range(len(uq))]
    th_in = uq.rename(columns={"va": "TRAV", "ja": "TRAJ", "cdr3a": "TRA_CDR3",
                               "vb": "TRBV", "jb": "TRBJ", "cdr3b": "TRB_CDR3"})
    print(f"[m13a] {len(uq)} unique TCRs -> thimble")
    th = run_thimble(th_in, OUT)
    th = th.set_index("TCR_name")

    germ = load_germline()
    groove = mhc_groove()

    uq = uq.set_index("TCR_name")
    vdom = {}
    nfail = 0
    for name, row in uq.iterrows():
        if name not in th.index:
            nfail += 1
            continue
        r = th.loc[name]
        if not isinstance(r.get("TRA_aa", None), str) or not isinstance(r.get("TRB_aa", None), str):
            nfail += 1
            continue
        a = trim_v_domain(r["TRA_aa"], row["va"], str(r.get("TRAC", "TRAC*01")), germ)
        b = trim_v_domain(r["TRB_aa"], row["vb"], str(r.get("TRBC", "TRBC1*01")), germ)
        ok = (60 < len(a) < 160 and 60 < len(b) < 170
              and row["cdr3a"] in a and row["cdr3b"] in b)
        if not ok:
            nfail += 1
            continue
        vdom[name] = (a, b)
    print(f"[m13a] V domains built for {len(vdom)} TCRs ({nfail} failed)")
    if vdom:
        la = [len(v[0]) for v in vdom.values()]
        lb = [len(v[1]) for v in vdom.values()]
        print(f"         Va len {min(la)}-{max(la)} median {int(np.median(la))} | "
              f"Vb len {min(lb)}-{max(lb)} median {int(np.median(lb))}")

    key2name = {tuple(r[c] for c in tcr_cols): n for n, r in uq.iterrows()}

    msa_for = {}
    for f in glob.glob(f"{MSA_DIR}/*.a3m"):
        tag = os.path.basename(f).split("__")[0]
        msa_for.setdefault(tag, f)

    idx = []
    for i, r in sub.iterrows():
        nm = key2name.get(tuple(r[c] for c in tcr_cols))
        if nm not in vdom:
            continue
        a, b = vdom[nm]
        hkey = ":".join(r.hla.replace("HLA-", "").split(":")[:2])
        m = groove.get(hkey)
        if m is None:
            continue
        tag = r.hla.replace("*", "_").replace(":", "_")
        mp = msa_for.get(tag, "empty")
        cid = f"C{i:05d}"
        y = ["version: 1", "sequences:",
             f"  - protein:\n      id: A\n      sequence: {a}\n      msa: empty",
             f"  - protein:\n      id: B\n      sequence: {b}\n      msa: empty",
             f"  - protein:\n      id: M\n      sequence: {m}\n      msa: {mp}",
             f"  - protein:\n      id: P\n      sequence: {r.peptide}\n      msa: empty"]
        open(f"{OUT}/yaml/{cid}.yaml", "w").write("\n".join(y) + "\n")
        idx.append(dict(complex_id=cid, clone_id=r.clone_id, peptide=r.peptide, hla=r.hla,
                        label=int(r.label), neg_type=r.neg_type, split=r.split,
                        cdr3a=r.cdr3a, cdr3b=r.cdr3b, va=r.va, vb=r.vb,
                        a_seq=a, b_seq=b, mhc_seq=m,
                        a_cdr3_start=a.find(r.cdr3a), a_cdr3_end=a.find(r.cdr3a) + len(r.cdr3a),
                        b_cdr3_start=b.find(r.cdr3b), b_cdr3_end=b.find(r.cdr3b) + len(r.cdr3b),
                        n_res=len(a) + len(b) + len(m) + len(r.peptide)))
    ix = pd.DataFrame(idx)
    ix.to_csv(f"{OUT}/index.csv", index=False)
    print(f"[m13a] wrote {len(ix)} YAMLs -> {OUT}/yaml")
    if len(ix):
        print(ix.groupby(['split', 'label']).size())
    else:
        raise SystemExit("no complexes built")
    print(f"[m13a] residues: median {int(ix.n_res.median())} max {ix.n_res.max()}")
    print(f"[m13a] est. folding time @21s/complex: {len(ix)*21/3600:.2f} h")


if __name__ == "__main__":
    main()
