"""Stage 2 probe builder (docs/08 §8.8).

Selects 100 sealed rows, balanced 50 / 50 across the two HLAs and spread over
the sealed peptides, preferring rows whose TCR chains are new this round, then
writes the Boltz-2 HLA-only YAMLs for the local 4090 and a probe CSV that the
syntax side stitches into AF3 / Protenix-v2 shards.

This is a mechanical check. It writes no labels and computes no AUROC: the rows
come from sealed peptides, so scoring them here would break the seal.
"""
import os
import shutil

import pandas as pd

ROOT = "/data/work/dream"
FULL = f"{ROOT}/data/immrep25/immrep25_full10k.csv"
PILOT = f"{ROOT}/data/immrep25/immrep25_pilot1k.csv"
OUT = f"{ROOT}/data/immrep25/probe100"
A02 = f"{ROOT}/data/structures/cplx_5k/msa/HLA-A_02_01.a3m"
B40 = f"{ROOT}/data/immrep25/boltz_pilot1k/msa/HLA-B_40_01.a3m"

N_PER_HLA = 50
SEED = 0


def main():
    df = pd.read_csv(FULL)
    pi = pd.read_csv(PILOT)
    pilot_tcr = set(pi.tcra_trimmed) | set(pi.tcrb_trimmed)

    sealed = df[(df.peptide_group == "sealed") & df.to_fold].copy()
    sealed["tcr"] = sealed.tcra_trimmed + "|" + sealed.tcrb_trimmed
    sealed["new_tcr"] = ~(
        sealed.tcra_trimmed.isin(pilot_tcr) & sealed.tcrb_trimmed.isin(pilot_tcr)
    )

    # The probe exists to prove the MSA and input path works for chains we have
    # not folded before, so it must touch as many DISTINCT TCR chains as rows:
    # each TCR appears once, cycling through that HLA's sealed peptides.
    picks = []
    for hla, g in sealed.groupby("hla"):
        peps = sorted(g.peptide.unique())
        tcrs = sorted(g.tcr.unique())
        rng = pd.Series(tcrs).sample(frac=1.0, random_state=SEED).tolist()
        taken = []
        for i, t in enumerate(rng):
            if len(taken) >= N_PER_HLA:
                break
            want = peps[i % len(peps)]
            row = g[(g.tcr == t) & (g.peptide == want)]
            if len(row):
                taken.append(row.iloc[0])
        picks.extend(taken)
    probe = pd.DataFrame(picks).reset_index(drop=True)
    assert len(probe) == 2 * N_PER_HLA, len(probe)
    assert probe.pair_id.is_unique
    assert probe.tcr.is_unique, "probe must cover distinct TCRs"
    probe = probe.drop(columns=["tcr"])

    os.makedirs(f"{OUT}/yaml", exist_ok=True)
    os.makedirs(f"{OUT}/msa", exist_ok=True)
    shutil.copy2(A02, f"{OUT}/msa/HLA-A_02_01.a3m")
    shutil.copy2(B40, f"{OUT}/msa/HLA-B_40_01.a3m")

    probe.to_csv(f"{OUT}/probe100.csv", index=False)

    for r in probe.itertuples(index=False):
        rel = {
            "A*02:01": "msa/HLA-A_02_01.a3m",
            "B*40:01": "msa/HLA-B_40_01.a3m",
        }.get(r.hla, "empty")
        y = [
            "version: 1",
            "sequences:",
            f"  - protein:\n      id: A\n      sequence: {r.tcra_trimmed}\n      msa: empty",
            f"  - protein:\n      id: B\n      sequence: {r.tcrb_trimmed}\n      msa: empty",
            f"  - protein:\n      id: M\n      sequence: {r.hla_trimmed}\n      msa: {rel}",
            f"  - protein:\n      id: P\n      sequence: {r.peptide}\n      msa: empty",
        ]
        open(f"{OUT}/yaml/{r.pair_id}.yaml", "w").write("\n".join(y) + "\n")

    print(f"wrote {OUT}/probe100.csv  rows={len(probe)}")
    print(f"wrote {OUT}/yaml  ({len(probe)} Boltz-2 YAMLs)")
    print()
    print("HLA balance :", probe.hla.value_counts().to_dict())
    print("peptides    :", probe.peptide.nunique())
    print("new TCR rows:", int(probe.new_tcr.sum()), "/", len(probe))
    print("per peptide :", probe.peptide.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
