"""
Stitch per-monomer AF3 _data.json outputs (unpairedMsa, pairedMsa, templates) into
100 complex _data.json inputs for GPU-only AF3 inference (--norun_data_pipeline).
"""
import json
import os
import pandas as pd

WDIR = "/gpfs/jaeohshin/work/dream/vdjdb_af3_100"
CSV_IN = f"{WDIR}/vdjdb_af3_100.csv"
MONO_OUT = f"{WDIR}/monomer_out"
STITCH_DIR = f"{WDIR}/stitched_shards"
N_SHARDS = 10


def main():
    df = pd.read_csv(CSV_IN)

    # Load monomer JSONs keyed by exact protein sequence
    seq_cache = {}
    for name in sorted(os.listdir(MONO_OUT)):
        dj = f"{MONO_OUT}/{name}/{name}_data.json"
        if not os.path.exists(dj):
            continue
        with open(dj) as fh:
            data = json.load(fh)
        p = data["sequences"][0]["protein"]
        seq_cache[p["sequence"]] = {
            "unpairedMsa": p.get("unpairedMsa", ""),
            "pairedMsa": p.get("pairedMsa", ""),
            "templates": p.get("templates", []),
        }
    print(f"Loaded {len(seq_cache)} unique monomer AF3 data records")

    for s in range(N_SHARDS):
        os.makedirs(f"{STITCH_DIR}/shard_{s}", exist_ok=True)

    missing = 0
    for i, r in enumerate(df.itertuples(index=False)):
        if r.a_seq not in seq_cache or r.b_seq not in seq_cache or r.mhc_seq not in seq_cache:
            missing += 1
            continue
        shard = i % N_SHARDS
        seqs = []
        for cid, s_str in [("A", r.a_seq), ("B", r.b_seq), ("M", r.mhc_seq)]:
            rec = seq_cache[s_str]
            seqs.append({
                "protein": {
                    "id": cid,
                    "sequence": s_str,
                    "modifications": [],
                    "unpairedMsa": rec["unpairedMsa"],
                    "pairedMsa": rec["pairedMsa"],
                    "templates": rec["templates"],
                }
            })
        seqs.append({
            "protein": {
                "id": "P",
                "sequence": r.peptide,
                "modifications": [],
                "unpairedMsa": "",
                "pairedMsa": "",
                "templates": [],
            }
        })
        payload = {
            "dialect": "alphafold3",
            "version": 4,
            "name": r.complex_id,
            "modelSeeds": [1],
            "sequences": seqs,
            "bondedAtomPairs": None,
            "userCCD": None,
        }
        with open(f"{STITCH_DIR}/shard_{shard}/{r.complex_id}_data.json", "w") as fh:
            json.dump(payload, fh)

    print(f"Stitched {len(df) - missing}/{len(df)} complex _data.json inputs (missing={missing})")


if __name__ == "__main__":
    main()

