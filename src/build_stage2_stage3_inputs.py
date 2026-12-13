"""
Prepare clean input CSVs and unique-chain FASTAs for:
  - Stage 2: VDJdb train split (3,139 clean pairs; 3 rows with '*' stop codons excluded)
  - Stage 3: IMMREP25 1,000-pair pilot (1,000 clean pairs)
"""
import os
import pandas as pd

ROOT = "/data/work/dream"
IDX_5K = f"{ROOT}/data/structures/cplx_5k/index.csv"
TR_CSV = f"{ROOT}/data/processed/vdjdb_train_3139.csv"
TR_FA = f"{ROOT}/data/processed/vdjdb_train3139_unique_chains.fasta"

IM_CSV = f"{ROOT}/data/immrep25/immrep25_pilot1k.csv"
IM_FA = f"{ROOT}/data/immrep25/immrep25_pilot1k_unique_chains.fasta"


def write_unique_fasta(rows, cols_prefixes, fasta_path, prefix_tag):
    seen = {}
    for r in rows:
        for pfx, col in cols_prefixes:
            s = getattr(r, col)
            if s not in seen:
                seen[s] = f"{prefix_tag}_{pfx}_{len(seen):04d}"
    with open(fasta_path, "w") as fh:
        for s, uid in seen.items():
            fh.write(f">{uid}\n{s}\n")
    return len(seen)


def main():
    ix = pd.read_csv(IDX_5K)
    tr = ix[ix.split == "train"].copy()
    bad_mask = (
        tr.a_seq.str.contains(r"\*", na=False)
        | tr.b_seq.str.contains(r"\*", na=False)
        | tr.mhc_seq.str.contains(r"\*", na=False)
        | tr.peptide.str.contains(r"\*", na=False)
    )
    tr_clean = tr[~bad_mask].copy().reset_index(drop=True)
    os.makedirs(os.path.dirname(TR_CSV), exist_ok=True)
    tr_clean.to_csv(TR_CSV, index=False)
    n_tr_u = write_unique_fasta(
        tr_clean.itertuples(index=False),
        [("A", "a_seq"), ("B", "b_seq"), ("M", "mhc_seq")],
        TR_FA,
        "TR",
    )
    print(f"Stage 2 VDJdb Train clean: {len(tr_clean)} pairs (excluded {int(bad_mask.sum())} '*'), {n_tr_u} unique chains -> {TR_FA}")

    im = pd.read_csv(IM_CSV)
    bad_im = (
        im.tcra_trimmed.str.contains(r"\*", na=False)
        | im.tcrb_trimmed.str.contains(r"\*", na=False)
        | im.hla_trimmed.str.contains(r"\*", na=False)
        | im.peptide.str.contains(r"\*", na=False)
    )
    assert int(bad_im.sum()) == 0, "Unexpected stop codon in immrep25_pilot1k"
    n_im_u = write_unique_fasta(
        im.itertuples(index=False),
        [("A", "tcra_trimmed"), ("B", "tcrb_trimmed"), ("M", "hla_trimmed")],
        IM_FA,
        "IM",
    )
    print(f"Stage 3 IMMREP25 pilot1k: {len(im)} pairs, {n_im_u} unique chains -> {IM_FA}")


if __name__ == "__main__":
    main()

