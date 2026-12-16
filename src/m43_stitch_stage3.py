"""Stage 3 AF3 / Protenix-v2 queue builder. Runs ON SYNTAX, where the a3m live.

Reads stage3_7900.csv and the stage 1 MSAs (a3m_out/<chain_id>.a3m, 2,006 files,
all verified non-empty) and writes two work queues:

  queue/af3/chunk_NNNN/<pair_id>.json   25 per chunk, 316 chunks
  queue/pt2/chunk_NNNN.json             50 entries per chunk, 158 chunks

AF3 embeds the MSA text in each json (~520 KB per row, ~4.1 GB total); Protenix
takes a path, so its MSAs are written once per unique sequence and shared. The
cleaned a3m rewrites the first record to the exact query sequence, because the
MMseqs2 output header is the database id, not our chain.

Run with: ~/miniforge3/envs/boltz/bin/python m43_stitch_stage3.py
(the system python has no pandas)
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

W = "/gpfs/jaeohshin/work/dream/immrep25_full10k"
S = f"{W}/stage3"
CHUNK_AF3, CHUNK_PT2 = 25, 50


def a3m_text(cid, seq):
    p = f"{W}/a3m_out/{cid}.a3m"
    if not os.path.exists(p):
        return None, f"{seq}: no a3m for chain {cid}"
    raw = open(p, "rb").read().replace(b"\x00", b"").decode("utf-8", errors="ignore")
    lines = [l for l in raw.splitlines() if l.strip() and not l.startswith("#")]
    if lines and lines[0].startswith(">"):
        lines[0] = ">query"
    else:
        lines = [">query", seq] + lines
    if len(lines) >= 2:
        lines[1] = seq
    return "\n".join(lines) + "\n", None


def main():
    for d in ("queue/af3", "queue/pt2", "claims/af3", "claims/pt2",
              "a3m", "af3_out", "pt2_out", "logs", "jc"):
        os.makedirs(f"{S}/{d}", exist_ok=True)

    df = pd.read_csv(f"{S}/stage3_7900.csv")
    print(f"rows: {len(df)}")

    cache, problems = {}, []
    buckets, nchunk_af3 = [], 0

    for i, r in enumerate(df.itertuples(index=False)):
        af, pt = [], []
        for cid, seq, chain in (("A", r.tcra_trimmed, r.chain_a),
                                ("B", r.tcrb_trimmed, r.chain_b),
                                ("M", r.hla_trimmed, r.chain_m)):
            if seq not in cache:
                txt, err = a3m_text(chain, seq)
                if err:
                    problems.append(err)
                    txt = f">query\n{seq}\n"
                h = hashlib.md5(seq.encode()).hexdigest()[:12]
                ap = f"{S}/a3m/{h}.a3m"
                Path(ap).write_text(txt)
                cache[seq] = (txt, ap)
            txt, ap = cache[seq]
            af.append({"protein": {"id": cid, "sequence": seq, "modifications": [],
                                   "unpairedMsa": txt, "pairedMsa": "", "templates": []}})
            pt.append({"proteinChain": {"sequence": seq, "count": 1, "id": [cid],
                                        "unpairedMsaPath": ap}})
        ph = hashlib.md5(r.peptide.encode()).hexdigest()[:12]
        pap = f"{S}/a3m/pep_{ph}.a3m"
        if not os.path.exists(pap):
            Path(pap).write_text(f">query\n{r.peptide}\n")
        af.append({"protein": {"id": "P", "sequence": r.peptide, "modifications": [],
                               "unpairedMsa": "", "pairedMsa": "", "templates": []}})
        pt.append({"proteinChain": {"sequence": r.peptide, "count": 1, "id": ["P"],
                                    "unpairedMsaPath": pap}})

        c = f"{S}/queue/af3/chunk_{i // CHUNK_AF3:04d}"
        if i % CHUNK_AF3 == 0:
            os.makedirs(c, exist_ok=True)
            nchunk_af3 += 1
        json.dump({"dialect": "alphafold3", "version": 4, "name": r.pair_id,
                   "modelSeeds": [1], "sequences": af,
                   "bondedAtomPairs": None, "userCCD": None},
                  open(f"{c}/{r.pair_id}.json", "w"))

        if i % CHUNK_PT2 == 0:
            buckets.append([])
        buckets[-1].append({"name": r.pair_id, "modelSeeds": [1], "sequences": pt})

        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(df)}", flush=True)

    for s, sub in enumerate(buckets):
        Path(f"{S}/queue/pt2/chunk_{s:04d}.json").write_text(json.dumps(sub))

    print()
    print(f"af3 chunks : {nchunk_af3}  (expect {-(-len(df) // CHUNK_AF3)})")
    print(f"pt2 chunks : {len(buckets)}  (expect {-(-len(df) // CHUNK_PT2)})")
    print(f"unique a3m : {len(cache)} chain + peptides")
    n_json = sum(len(os.listdir(f"{S}/queue/af3/{c}")) for c in os.listdir(f"{S}/queue/af3"))
    n_pt2 = sum(len(json.load(open(f"{S}/queue/pt2/{c}")))
                for c in os.listdir(f"{S}/queue/pt2"))
    print(f"af3 json   : {n_json}")
    print(f"pt2 entries: {n_pt2}")
    if problems:
        print(f"\nMISSING a3m: {len(problems)}")
        for p in problems[:10]:
            print("  ", p)
        sys.exit(1)
    if n_json != len(df) or n_pt2 != len(df):
        print("\nSTAGE3_STITCH_FAIL: count mismatch")
        sys.exit(1)
    print("\nSTAGE3_STITCH_OK")


if __name__ == "__main__":
    main()
