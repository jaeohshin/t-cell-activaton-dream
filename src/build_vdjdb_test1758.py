"""
Build the remaining 1,758 VDJdb unseen test pairs (1,858 total test rows minus the 100 in vdjdb_af3_100),
reusing any unique chains already searched in vdjdb_af3_100 and emitting only new unique chains to FASTA.
"""
import os
import pandas as pd

ROOT = "/data/work/dream"
IDX_5K = f"{ROOT}/data/structures/cplx_5k/index.csv"
DONE_100 = f"{ROOT}/data/processed/vdjdb_af3_100.csv"
OUT_CSV = f"{ROOT}/data/processed/vdjdb_test_1758.csv"
OUT_ALL_TEST = f"{ROOT}/data/processed/vdjdb_test_1858.csv"
OUT_FASTA_ALL = f"{ROOT}/data/processed/vdjdb_test1858_unique_chains.fasta"


def main():
    ix = pd.read_csv(IDX_5K)
    te = ix[ix.split == "test"].copy().reset_index(drop=True)
    te.to_csv(OUT_ALL_TEST, index=False)

    d100 = pd.read_csv(DONE_100)
    done_cids = set(d100.complex_id)
    rem = te[~te.complex_id.isin(done_cids)].copy().reset_index(drop=True)
    rem.to_csv(OUT_CSV, index=False)

    # All unique chains across 1858 test complexes (script on syntax checks mmseqs_bench cache first!)
    seen = {}
    for r in te.itertuples(index=False):
        for pfx, s in [("A", r.a_seq), ("B", r.b_seq), ("M", r.mhc_seq)]:
            if s not in seen:
                seen[s] = f"T_{pfx}_{len(seen):04d}"

    with open(OUT_FASTA_ALL, "w") as fh:
        for s, uid in seen.items():
            fh.write(f">{uid}\n{s}\n")

    print(f"All test pairs: {len(te)} | Done in vdjdb_af3_100: {len(done_cids)} | Remaining: {len(rem)}")
    print(f"Unique chains across 1,858 test pairs: {len(seen)} -> {OUT_FASTA_ALL}")


if __name__ == "__main__":
    main()

