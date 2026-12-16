"""Stage 3 input builder (docs/08 §8.8): the 7,900 sealed rows not touched by the probe.

Writes a work queue rather than fixed per-worker shards. Stage 2 measured a 1.22x
spread between the fastest and slowest GPU we are given (A40 45.5 s/complex vs
A10 55.6 s/complex) and a 1.09x spread for Protenix (H100 18.6 min vs A100 20.2
min per 50 rows). With fixed shards the run ends when the SLOWEST worker ends, so
that spread is paid in full; with a queue a fast worker simply claims more chunks
and every worker finishes at the same time. The claim is an atomic mkdir, which
POSIX guarantees on GPFS, so two workers can never take the same chunk.

Chunk sizes differ per engine because each engine pays a fixed start-up cost per
invocation (AF3 JAX compilation, Protenix checkpoint load, Boltz model load) that
must be amortised, while smaller chunks balance the queue more finely.

This writes no labels and computes no AUROC: the rows come from sealed peptides.
"""
import json
import os
import shutil

import pandas as pd

ROOT = "/data/work/dream"
FULL = f"{ROOT}/data/immrep25/immrep25_full10k.csv"
PROBE = f"{ROOT}/data/immrep25/probe100/probe100.csv"
OUT = f"{ROOT}/data/immrep25/stage3"
A02 = f"{ROOT}/data/structures/cplx_5k/msa/HLA-A_02_01.a3m"
B40 = f"{ROOT}/data/immrep25/boltz_pilot1k/msa/HLA-B_40_01.a3m"

CHUNK = {"af3": 25, "pt2": 50, "boltz": 100}
SHUFFLE_SEED = 20261216


def main():
    df = pd.read_csv(FULL)
    probe = pd.read_csv(PROBE)
    s3 = df[(df.peptide_group == "sealed") & df.to_fold].copy()
    s3 = s3[~s3.pair_id.isin(set(probe.pair_id))].reset_index(drop=True)
    assert len(s3) == 7900, len(s3)
    assert s3.pair_id.is_unique

    # Shuffle once, deterministically, BEFORE chunking. The csv arrives sorted by
    # hla/peptide/tcr, so consecutive chunks would otherwise hold one peptide each
    # and whichever machine drained the queue early would own whole peptides.
    # Boltz-2 run on the same input with the same seed agrees between the local
    # 4090 and a syntax H100 to within 0.006 on ipTM, with the sign varying by
    # complex (cross-check job 497762: IMF_01494 +0.0026, IMF_06229 -0.0057), so
    # the residual is GPU-architecture float noise and not a code difference --
    # the package is byte-identical on both sides. Shuffling makes which machine
    # folded a row independent of its peptide and its label, so that noise cannot
    # line up with anything we score.
    s3 = s3.sample(frac=1.0, random_state=SHUFFLE_SEED).reset_index(drop=True)

    for e in CHUNK:
        os.makedirs(f"{OUT}/queue/{e}", exist_ok=True)
        os.makedirs(f"{OUT}/claims/{e}", exist_ok=True)
    os.makedirs(f"{OUT}/msa", exist_ok=True)
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    shutil.copy2(A02, f"{OUT}/msa/HLA-A_02_01.a3m")
    shutil.copy2(B40, f"{OUT}/msa/HLA-B_40_01.a3m")
    s3.to_csv(f"{OUT}/stage3_7900.csv", index=False)

    # Boltz-2 YAMLs, chunked. Paths are relative to OUT because the runner cds there.
    n = CHUNK["boltz"]
    for i, r in enumerate(s3.itertuples(index=False)):
        c = f"{OUT}/queue/boltz/chunk_{i // n:04d}"
        os.makedirs(c, exist_ok=True)
        rel = {"A*02:01": "msa/HLA-A_02_01.a3m",
               "B*40:01": "msa/HLA-B_40_01.a3m"}.get(r.hla, "empty")
        y = [
            "version: 1",
            "sequences:",
            f"  - protein:\n      id: A\n      sequence: {r.tcra_trimmed}\n      msa: empty",
            f"  - protein:\n      id: B\n      sequence: {r.tcrb_trimmed}\n      msa: empty",
            f"  - protein:\n      id: M\n      sequence: {r.hla_trimmed}\n      msa: {rel}",
            f"  - protein:\n      id: P\n      sequence: {r.peptide}\n      msa: empty",
        ]
        open(f"{c}/{r.pair_id}.yaml", "w").write("\n".join(y) + "\n")

    manifest = {
        "rows": len(s3),
        "chunk_sizes": CHUNK,
        "n_chunks": {e: -(-len(s3) // k) for e, k in CHUNK.items()},
        "hla": s3.hla.value_counts().to_dict(),
        "peptides": int(s3.peptide.nunique()),
        "unique_chains": {c: int(s3[c].nunique()) for c in ("chain_a", "chain_b", "chain_m")},
        "excluded_probe_rows": len(probe),
        "shuffle_seed": SHUFFLE_SEED,
    }
    json.dump(manifest, open(f"{OUT}/manifest.json", "w"), indent=2)
    print(json.dumps(manifest, indent=2))
    print()
    print(f"boltz queue: {len(os.listdir(f'{OUT}/queue/boltz'))} chunks at {OUT}/queue/boltz")
    print(f"csv        : {OUT}/stage3_7900.csv")
    print("AF3 / PT2 queues are built on syntax by src/m43_stitch_stage3.py")


if __name__ == "__main__":
    main()
