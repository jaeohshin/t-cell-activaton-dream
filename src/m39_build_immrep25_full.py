"""Stage 1 input builder for the IMMREP25 full-cohort run (docs/08).

Reads the released 10,000-row table and writes:
  data/immrep25/immrep25_full10k.csv              cohort + sealed/consumed/gate labels
  data/immrep25/immrep25_full10k_unique_chains.fasta   all unique chains, stable ids

Chain ids are assigned deterministically (type, then sequence sorted), so the
same input always yields the same fasta. Folds nothing; no labels are inspected
beyond carrying the released column through.
"""
import json
import os

import pandas as pd

ROOT = "/data/work/dream"
RAW = f"{ROOT}/data/immrep25/raw/immrep2025_for_release.tsv"
PILOT = f"{ROOT}/data/immrep25/immrep25_pilot1k.csv"
OUT_CSV = f"{ROOT}/data/immrep25/immrep25_full10k.csv"
OUT_FA = f"{ROOT}/data/immrep25/immrep25_full10k_unique_chains.fasta"
OUT_MAP = f"{ROOT}/data/immrep25/immrep25_full10k_chain_map.json"

# docs/08 §8.3 — the two peptides the contest used for its public leaderboard.
PUBLIC_PEPTIDES = ["ILMHATYFL", "MTDYDYLEV"]


def key(d):
    return (
        d.tcra_cdr3.astype(str)
        + "|"
        + d.tcrb_cdr3.astype(str)
        + "|"
        + d.peptide.astype(str)
        + "|"
        + d.hla.astype(str)
    )


def main():
    im = pd.read_csv(RAW, sep="\t")
    pi = pd.read_csv(PILOT)

    im["pair_key"] = key(im)
    pilot_keys = set(key(pi))
    consumed_peptides = sorted(pi.peptide.unique())

    # Deterministic ids: sorted by the released row content, not file order.
    im = im.sort_values(["hla", "peptide", "tcra_cdr3", "tcrb_cdr3"]).reset_index(drop=True)
    im["pair_id"] = [f"IMF_{i:05d}" for i in range(len(im))]

    # Chains the pilot already has an MSA for; the rest are new this round.
    pilot_chains = (
        set(pi.tcra_trimmed) | set(pi.tcrb_trimmed) | set(pi.peptide) | set(pi.hla_trimmed)
    )
    im["has_new_chain"] = ~(
        im.tcra_trimmed.isin(pilot_chains)
        & im.tcrb_trimmed.isin(pilot_chains)
        & im.peptide.isin(pilot_chains)
    )

    im["peptide_group"] = [
        "consumed" if p in consumed_peptides else "sealed" for p in im.peptide
    ]
    im["already_folded"] = im.pair_key.isin(pilot_keys)
    im["is_public_peptide"] = im.peptide.isin(PUBLIC_PEPTIDES)
    # Gate set: sealed for us AND inside the contest's private 18.
    im["gate_set"] = (im.peptide_group == "sealed") & (~im.is_public_peptide)
    im["to_fold"] = ~im.already_folded

    # ---- stable chain ids -------------------------------------------------
    chains, rows = {}, []
    for kind, col in (
        ("A", "tcra_trimmed"),
        ("B", "tcrb_trimmed"),
        ("P", "peptide"),
        ("M", "hla_trimmed"),
    ):
        for i, seq in enumerate(sorted(im[col].astype(str).unique())):
            cid = f"IM_{kind}_{i:04d}"
            chains[seq] = cid
            rows.append({"chain_id": cid, "kind": kind, "seq": seq, "len": len(seq)})

    for col, newcol in (
        ("tcra_trimmed", "chain_a"),
        ("tcrb_trimmed", "chain_b"),
        ("peptide", "chain_p"),
        ("hla_trimmed", "chain_m"),
    ):
        im[newcol] = im[col].astype(str).map(chains)

    im.drop(columns=["pair_key"]).to_csv(OUT_CSV, index=False)

    with open(OUT_FA, "w") as fh:
        for r in sorted(rows, key=lambda x: x["chain_id"]):
            fh.write(f">{r['chain_id']}\n{r['seq']}\n")
    json.dump(
        {r["chain_id"]: {"kind": r["kind"], "len": r["len"]} for r in rows},
        open(OUT_MAP, "w"),
        indent=1,
    )

    g = im[im.gate_set]
    print(f"wrote {OUT_CSV}  rows={len(im)}")
    print(f"wrote {OUT_FA}   chains={len(rows)}")
    print()
    print("peptide_group x to_fold:")
    print(pd.crosstab(im.peptide_group, im.to_fold).to_string())
    print()
    print(f"gate set (sealed AND private): {g.peptide.nunique()} peptides, {len(g)} rows")
    print(f"  peptides: {sorted(g.peptide.unique())}")
    print(f"sealed peptides total : {im[im.peptide_group=='sealed'].peptide.nunique()}")
    print(f"rows to fold          : {int(im.to_fold.sum())}")
    print(f"  of which sealed     : {int((im.to_fold & (im.peptide_group=='sealed')).sum())}")
    print(f"  of which consumed   : {int((im.to_fold & (im.peptide_group=='consumed')).sum())}")
    print("chains by kind        :", {k: sum(1 for r in rows if r["kind"] == k) for k in "ABPM"})


if __name__ == "__main__":
    main()
