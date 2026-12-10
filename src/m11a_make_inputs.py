"""
M11, stage 1: build Boltz-2 inputs for every unique peptide-HLA pair.

What is modelled: the HLA class I alpha1/alpha2 superdomain (mature residues
1-182) plus the peptide. That is the whole binding groove and the entire
surface a TCR reads. alpha3 and beta2m sit underneath and are left out, which
halves the compute and costs nothing for our purpose.

The MSA is built here, offline, from the 11,328 IPD-IMGT/HLA class I protein
sequences already downloaded -- no external MSA server, so nothing leaves this
machine. Class I alleles of one gene are near-identical in length over
alpha1/alpha2, so a gapless alignment of mature residues 1-182 is a faithful
and very deep MSA, far better than anything a generic search would return.
The peptide gets msa: empty; a 9-mer has no meaningful homologs.
"""
import sys, os, re
sys.path.insert(0, "/data/work/dream/src")
import pandas as pd
from common import build_hla_pseudo, PROC

OUT = "/data/work/dream/data/structures"
FASTA = "/data/work/dream/data/raw/hla_prot.fasta"
L = 182          # alpha1 + alpha2
MAX_MSA = 2000


def mature_seqs():
    """allele -> mature alpha1/alpha2 sequence, from the IMGT fasta."""
    seqs, name, buf = {}, None, []

    def flush():
        if name and buf:
            s = "".join(buf)
            i = s.find("GSHSMRYF")
            if i < 0:
                i = s.find("SHSMRYF") - 1
            if i >= 0 and len(s) - i >= L:
                seqs.setdefault(name, s[i:i + L])

    with open(FASTA) as f:
        for line in f:
            if line.startswith(">"):
                flush()
                parts = line[1:].split()
                allele = parts[1] if len(parts) > 1 else parts[0]
                m = re.match(r"([ABC])\*(\d+):(\d+)", allele)
                name = f"HLA-{m.group(1)}*{m.group(2)}:{m.group(3)}" if m else None
                buf = []
            else:
                buf.append(line.strip())
    flush()
    return seqs


def main():
    os.makedirs(f"{OUT}/yaml", exist_ok=True)
    os.makedirs(f"{OUT}/msa", exist_ok=True)

    D = pd.read_csv(f"{PROC}/tap_benchmark.csv", usecols=["peptide", "hla", "split"])
    pairs = D.drop_duplicates(["peptide", "hla"])[["peptide", "hla", "split"]]
    seqs = mature_seqs()
    print(f"[m11a] {len(seqs)} alleles with an alpha1/alpha2 sequence")

    # one MSA per gene (A/B/C): every allele of that gene, gapless
    msa_path = {}
    for gene in "ABC":
        pool = [s for a, s in seqs.items() if a[4] == gene and len(s) == L]
        pool = list(dict.fromkeys(pool))[:MAX_MSA]
        p = f"{OUT}/msa/HLA-{gene}.a3m"
        msa_path[gene] = p
        print(f"   gene {gene}: {len(pool)} distinct alpha1/alpha2 sequences -> {p}")
        # written per query below (query must be the first record)
        msa_path[gene] = pool

    missing, written = [], 0
    for r in pairs.itertuples(index=False):
        gene = r.hla[4]
        q = seqs.get(r.hla)
        if q is None or len(q) != L:
            missing.append(r.hla)
            continue
        tag = f"{r.hla.replace('*','_').replace(':','_')}__{r.peptide}"
        a3m = f"{OUT}/msa/{tag}.a3m"
        if not os.path.exists(a3m):
            with open(a3m, "w") as f:
                f.write(f">query\n{q}\n")
                for i, s in enumerate(msa_path[gene]):
                    if s != q:
                        f.write(f">hla_{i}\n{s}\n")
        with open(f"{OUT}/yaml/{tag}.yaml", "w") as f:
            f.write("version: 1\nsequences:\n")
            f.write(f"  - protein:\n      id: A\n      sequence: {q}\n      msa: {a3m}\n")
            f.write(f"  - protein:\n      id: B\n      sequence: {r.peptide}\n      msa: empty\n")
        written += 1

    print(f"[m11a] wrote {written} yaml inputs; {len(set(missing))} alleles missing: {sorted(set(missing))}")
    pairs.to_csv(f"{OUT}/pairs.csv", index=False)


if __name__ == "__main__":
    main()
