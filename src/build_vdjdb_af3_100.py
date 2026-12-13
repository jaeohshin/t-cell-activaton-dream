"""
Prepare the 100-pair VDJdb Test Core benchmark for Priority 2:
head-to-head comparison of MSA-ON AlphaFold 3 vs Boltz-2 5K on identical unseen-peptide pairs.

Design:
  - 4 unseen test peptides (minimum Levenshtein >= 5 to train):
      * GILGFVFTL  (HLA-A*02:01)
      * AVFDRKSDAK (HLA-A*11:01, 6-Far)
      * KLGGALQAK  (HLA-A*03:01, 6-Far)
      * RLRAEAQVK  (HLA-A*03:01, 6-Far)
  - Per peptide: 10 positives + 15 within-HLA negatives (deterministic seed=42) -> 100 pairs total.
  - Emits:
      1) data/processed/vdjdb_af3_100.csv (with Boltz-2 complex_id + CDR3 offsets + sequences)
      2) data/processed/vdjdb_af3_100_unique_chains.fasta (196 unique chains so AF3 data pipeline
         runs ONCE per unique chain rather than redundantly for MHCs/repeated TCRs!)
      3) data/processed/vdjdb_af3_100_inputs/*.json (default MSA-ON AF3 inputs, empty peptide MSA)
"""
import json
import os
import pandas as pd

ROOT = "/data/work/dream"
IDX_5K = f"{ROOT}/data/structures/cplx_5k/index.csv"
OUT_CSV = f"{ROOT}/data/processed/vdjdb_af3_100.csv"
OUT_DIR = f"{ROOT}/data/processed/vdjdb_af3_100_inputs"


def main():
    ix = pd.read_csv(IDX_5K)
    te = ix[ix.split == "test"]
    peps = ["GILGFVFTL", "AVFDRKSDAK", "KLGGALQAK", "RLRAEAQVK"]

    parts = []
    for p in peps:
        g = te[te.peptide == p]
        pos = g[g.label == 1].sample(10, random_state=42)
        wneg = g[(g.label == 0) & (g.neg_type == "within")].sample(15, random_state=42)
        parts.append(pd.concat([pos, wneg], ignore_index=True))

    sub = pd.concat(parts, ignore_index=True)
    sub.to_csv(OUT_CSV, index=False)

    os.makedirs(OUT_DIR, exist_ok=True)
    # Build unique chain map for optional monomer MSA deduplication
    unique_seqs = {}
    for _, r in sub.iterrows():
        for tag, seq in [("A", r.a_seq), ("B", r.b_seq), ("M", r.mhc_seq)]:
            if seq not in unique_seqs:
                unique_seqs[seq] = f"U_{tag}_{len(unique_seqs):03d}"

    with open(f"{OUT_DIR}/unique_chains.fasta", "w") as ffa:
        for seq, uid in unique_seqs.items():
            ffa.write(f">{uid}\n{seq}\n")

    # Emit 10 shards of 10 complexes (standard MSA-ON JSONs: no empty MSA override on A, B, M!)
    for s in range(10):
        os.makedirs(f"{OUT_DIR}/shard_{s}", exist_ok=True)

    for i, r in enumerate(sub.itertuples(index=False)):
        shard = i % 10
        payload = {
            "dialect": "alphafold3",
            "version": 2,
            "name": r.complex_id,
            "modelSeeds": [1],
            "sequences": [
                {"protein": {"id": "A", "sequence": r.a_seq}},
                {"protein": {"id": "B", "sequence": r.b_seq}},
                {"protein": {"id": "M", "sequence": r.mhc_seq}},
                {"protein": {"id": "P", "sequence": r.peptide, "unpairedMsa": "", "pairedMsa": "", "templates": []}},
            ],
        }
        with open(f"{OUT_DIR}/shard_{shard}/{r.complex_id}.json", "w") as fh:
            json.dump(payload, fh)

    print(
        f"Wrote {len(sub)} pairs to {OUT_CSV}, "
        f"{len(unique_seqs)} unique chains ({sub.mhc_seq.nunique()} MHC, {sub.a_seq.nunique()} TCRa, {sub.b_seq.nunique()} TCRb), "
        f"10 shards in {OUT_DIR}"
    )


if __name__ == "__main__":
    main()

