"""
Build the stratified 1,000-complex IMMREP25 AF3 pilot dataset and portable 8-shard JSON bundle.

Selection:
  - 2 HLA-A*02:01 peptides + 2 HLA-B*40:01 peptides (4 peptides total, deterministic sort/sample)
  - Per peptide: ALL 50 positives + 200 within-HLA negatives (seed=42) = 250 complexes/peptide -> 1,000 total.

Also writes directly to /gpfs/jaeohshin/work/dream/immrep25_af3/pilot1k (when run on syntax/synced)
or local data/immrep25/pilot1k/ for rsync to shared /gpfs.
"""
import json
import os
import pandas as pd

ROOT = "/data/work/dream"
RAW_TSV = f"{ROOT}/data/immrep25/raw/immrep2025_for_release.tsv"
OUT_CSV = f"{ROOT}/data/immrep25/immrep25_pilot1k.csv"
OUT_JSON_DIR = f"{ROOT}/data/immrep25/pilot1k_af3_inputs"

N_SHARDS = 8


def main():
    df = pd.read_csv(RAW_TSV, sep="\t")
    df["orig_idx"] = df.index

    # Pick 2 A*02:01 and 2 B*40:01 peptides deterministically
    a02_peps = sorted(df.loc[df.hla == "A*02:01", "peptide"].unique())[:2]
    b40_peps = sorted(df.loc[df.hla == "B*40:01", "peptide"].unique())[:2]
    chosen_peps = a02_peps + b40_peps

    parts = []
    for pep in chosen_peps:
        g = df[df.peptide == pep]
        pos = g[g.label == 1]
        neg = g[g.label == 0].sample(200, random_state=42)
        parts.append(pd.concat([pos, neg], ignore_index=True))

    pilot = pd.concat(parts, ignore_index=True)
    pilot["pair_id"] = [f"IM25_{i:04d}" for i in range(len(pilot))]

    # Record 0-based CDR3 slice coordinates inside tcra_trimmed and tcrb_trimmed for downstream NMA/M12/TAPAS
    a_starts, a_ends, b_starts, b_ends = [], [], [], []
    for r in pilot.itertuples(index=False):
        ia = r.tcra_trimmed.find(r.tcra_cdr3)
        ib = r.tcrb_trimmed.find(r.tcrb_cdr3)
        if ia < 0:
            # fallback: trimmed CDR3 without terminal C/F if needed
            ia = r.tcra_trimmed.find(r.tcra_cdr3[1:-1]) - 1
        if ib < 0:
            ib = r.tcrb_trimmed.find(r.tcrb_cdr3[1:-1]) - 1
        a_starts.append(int(ia))
        a_ends.append(int(ia + len(r.tcra_cdr3)))
        b_starts.append(int(ib))
        b_ends.append(int(ib + len(r.tcrb_cdr3)))

    pilot["a_cdr3_start"] = a_starts
    pilot["a_cdr3_end"] = a_ends
    pilot["b_cdr3_start"] = b_starts
    pilot["b_cdr3_end"] = b_ends
    assert (pilot["a_cdr3_start"] >= 0).all(), "Failed to locate CDR3a in tcra_trimmed"
    assert (pilot["b_cdr3_start"] >= 0).all(), "Failed to locate CDR3b in tcrb_trimmed"

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    pilot.to_csv(OUT_CSV, index=False)

    # Build 8 shards of AF3 JSON inputs (unpairedMsa="", pairedMsa="" -> uses official 6s PDB templates!)
    for s in range(N_SHARDS):
        os.makedirs(f"{OUT_JSON_DIR}/shard_{s}", exist_ok=True)

    for i, r in enumerate(pilot.itertuples(index=False)):
        shard = i % N_SHARDS
        payload = {
            "dialect": "alphafold3",
            "version": 2,
            "name": r.pair_id,
            "modelSeeds": [1],
            "sequences": [
                {"protein": {"id": "A", "sequence": r.tcra_trimmed, "unpairedMsa": "", "pairedMsa": ""}},
                {"protein": {"id": "B", "sequence": r.tcrb_trimmed, "unpairedMsa": "", "pairedMsa": ""}},
                {"protein": {"id": "M", "sequence": r.hla_trimmed, "unpairedMsa": "", "pairedMsa": ""}},
                {"protein": {"id": "P", "sequence": r.peptide, "unpairedMsa": "", "pairedMsa": "", "templates": []}},
            ],
        }
        with open(f"{OUT_JSON_DIR}/shard_{shard}/{r.pair_id.lower()}.json", "w") as fh:
            json.dump(payload, fh)

    print(f"Built {len(pilot)} AF3 JSONs across {N_SHARDS} shards in {OUT_JSON_DIR}")
    print("Peptides:", pilot.groupby(["hla", "peptide", "label"]).size().to_string())


if __name__ == "__main__":
    main()

