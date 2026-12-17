"""
Stage 5 prep -- put the 7,900 sealed IMMREP25 rows into NetTCR-2.2's input format.

The honest baseline (docs/08 section 8.5) is NetTCR-2.2 trained on our VDJdb
split only. That checkpoint already exists at
data/processed/nettcr_official/checkpoint/ours_pan.keras, trained with the
authors' unmodified train_nettcr_2_2_pan.py on an epitope-disjoint split. The
M38 audit shows zero peptide overlap between VDJdb and IMMREP25
(shared_peptides_with_train = []), so that checkpoint has never seen any
peptide in this cohort and no retraining is needed -- only inference.

Loop conventions are NetTCR's, not Adaptive's:
  - A1/A2/B1/B2 come from NetTCR's own file, keyed on the 15 aa of FR1
    immediately preceding CDR1 (same method as m14a_nettcr_data.py:32).
  - A3/B3 are CDR3 with the conserved leading C and trailing F/W stripped.
IMMREP25 also ships its own cdr1/cdr2 columns; we do not trust them blind, we
compare them against the lookup and report the agreement rate, because a silent
convention mismatch would make the baseline look worse than it is and would
thereby flatter the structure route.

No label is read or written: this file feeds a prediction, scored in stage 6.
"""
import sys
import pandas as pd

ROOT = "/data/work/dream"
NET = f"{ROOT}/external/NetTCR-2.2"
FULLLEN = f"{NET}/data/nettcr_2_2_full_dataset_full_len_tcr.csv"
META = f"{ROOT}/data/immrep25/stage3/stage4_meta.csv"
RAW = f"{ROOT}/data/immrep25/stage3/stage3_7900.csv"
OUT = f"{ROOT}/data/immrep25/stage3/stage5_nettcr_input.csv"

K = 15
LIMITS = dict(A1=7, A2=8, A3=22, B1=6, B2=7, B3=23, peptide=12)


def build_lookup():
    d = pd.read_csv(FULLLEN)
    look = {"TRA": {}, "TRB": {}}
    for chain, c1, c2 in (("TRA_aa", "A1", "A2"), ("TRB_aa", "B1", "B2")):
        sub = d[[chain, f"{c1}_start", c1, c2]].dropna().drop_duplicates()
        for seq, s, cdr1, cdr2 in sub.itertuples(index=False):
            s = int(s)
            if s < K:
                continue
            look[chain[:3]].setdefault(seq[s - K:s], (cdr1, cdr2))
    return look


def resolve(seq, table):
    """Find the FR1 tail of this chain in NetTCR's table, return (CDR1, CDR2)."""
    for key, val in table.items():
        if key in seq:
            return val
    return (None, None)


def main():
    raw = pd.read_csv(RAW, usecols=[
        "pair_id", "peptide", "hla", "tcra_trimmed", "tcrb_trimmed",
        "tcra_cdr1", "tcra_cdr2", "tcra_cdr3", "tcrb_cdr1", "tcrb_cdr2", "tcrb_cdr3"])
    assert len(raw) == 7900 and raw.pair_id.is_unique

    look = build_lookup()
    print(f"[m47] lookup keys: TRA {len(look['TRA'])}, TRB {len(look['TRB'])}")

    ua = {s: resolve(s, look["TRA"]) for s in raw.tcra_trimmed.unique()}
    ub = {s: resolve(s, look["TRB"]) for s in raw.tcrb_trimmed.unique()}
    print(f"[m47] unique chains: alpha {len(ua)}, beta {len(ub)}")

    d = pd.DataFrame({"pair_id": raw.pair_id, "peptide": raw.peptide, "allele": raw.hla})
    d["A1"] = [ua[s][0] for s in raw.tcra_trimmed]
    d["A2"] = [ua[s][1] for s in raw.tcra_trimmed]
    d["B1"] = [ub[s][0] for s in raw.tcrb_trimmed]
    d["B2"] = [ub[s][1] for s in raw.tcrb_trimmed]
    d["A3"] = raw.tcra_cdr3.str.replace(r"^C", "", regex=True).str.replace(r"[FW]$", "", regex=True)
    d["B3"] = raw.tcrb_cdr3.str.replace(r"^C", "", regex=True).str.replace(r"[FW]$", "", regex=True)

    unres = d[["A1", "B1"]].isna().any(axis=1).sum()
    print(f"[m47] FR1 tail not found for {unres} / {len(d)} rows")

    # Does Adaptive's own annotation agree with NetTCR's convention?
    ok = d.A1.notna()
    for shipped, derived in (("tcra_cdr1", "A1"), ("tcra_cdr2", "A2"),
                             ("tcrb_cdr1", "B1"), ("tcrb_cdr2", "B2")):
        agree = (raw.loc[ok, shipped].values == d.loc[ok, derived].values).mean()
        print(f"[m47] {shipped:11s} vs NetTCR {derived}: {agree:6.1%} agree")

    over = {c: int((d[c].str.len() > L).sum()) for c, L in LIMITS.items() if c in d}
    print(f"[m47] rows over NetTCR's padding limits: {over}")

    if "label" in d.columns:
        sys.exit("[m47] refusing to write a file containing a label")
    d.to_csv(OUT, index=False)
    print(f"[m47] {len(d)} rows, {d.shape[1]} cols -> {OUT}")


if __name__ == "__main__":
    main()
