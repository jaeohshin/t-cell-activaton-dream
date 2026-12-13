"""
Build Boltz-2 HLA-only YAML inputs for the 1,000 IMMREP25 pilot complexes
so our local RTX 4090 can run Boltz-2 HLA-only in parallel with syntax AF3/PT2.
Uses HLA-A_02_01.a3m from cplx_5k/msa and HLA-B_40_01.a3m pulled from im1k_mm.
"""
import argparse
import os
import shutil
import pandas as pd

ROOT = "/data/work/dream"
IM_CSV = f"{ROOT}/data/immrep25/immrep25_pilot1k.csv"
OUT_DIR = f"{ROOT}/data/immrep25/boltz_pilot1k"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a02-a3m", default=f"{ROOT}/data/structures/cplx_5k/msa/HLA-A_02_01.a3m")
    ap.add_argument("--b40-a3m", default=f"{OUT_DIR}/msa/HLA-B_40_01.a3m")
    args = ap.parse_args()

    os.makedirs(f"{OUT_DIR}/msa", exist_ok=True)
    os.makedirs(f"{OUT_DIR}/yaml", exist_ok=True)
    if os.path.abspath(args.a02_a3m) != os.path.abspath(f"{OUT_DIR}/msa/HLA-A_02_01.a3m"):
        shutil.copy2(args.a02_a3m, f"{OUT_DIR}/msa/HLA-A_02_01.a3m")
    assert os.path.exists(args.b40_a3m), f"Missing B40 a3m at {args.b40_a3m}"

    df = pd.read_csv(IM_CSV)
    for r in df.itertuples(index=False):
        if r.hla == "A*02:01":
            rel_msa = "msa/HLA-A_02_01.a3m"
        elif r.hla == "B*40:01":
            rel_msa = "msa/HLA-B_40_01.a3m"
        else:
            rel_msa = "empty"
        y = [
            "version: 1",
            "sequences:",
            f"  - protein:\n      id: A\n      sequence: {r.tcra_trimmed}\n      msa: empty",
            f"  - protein:\n      id: B\n      sequence: {r.tcrb_trimmed}\n      msa: empty",
            f"  - protein:\n      id: M\n      sequence: {r.hla_trimmed}\n      msa: {rel_msa}",
            f"  - protein:\n      id: P\n      sequence: {r.peptide}\n      msa: empty",
        ]
        with open(f"{OUT_DIR}/yaml/{r.pair_id}.yaml", "w") as fh:
            fh.write("\n".join(y) + "\n")
    print(f"Wrote {len(df)} Boltz-2 HLA-only YAMLs to {OUT_DIR}/yaml")


if __name__ == "__main__":
    main()

