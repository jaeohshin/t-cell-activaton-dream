"""
Stage 5 -- the honest sequence baseline, scored on the 7,900 sealed rows.

Runs the NetTCR-2.2 checkpoint we trained ourselves with the authors'
unmodified train_nettcr_2_2_pan.py on our VDJdb split
(data/processed/nettcr_official/checkpoint/ours_pan.keras). The authors'
released weights are NOT used: docs/08 section 8.5 forbids them, because they
were fitted on data that may overlap this cohort.

This script PREDICTS ONLY. It does not compute AUROC and never reads a label.
The baseline is scored against the structure route in stage 6, at the single
unsealing (docs/08 section 8.3 rule 2). m14b_nettcr_predict.py calls evaluate()
at this point; that call is deliberately absent here.
"""
import os
import sys
import json

import numpy as np
import pandas as pd

ROOT = "/data/work/dream"
NET = f"{ROOT}/external/NetTCR-2.2"
sys.path.insert(0, f"{NET}/src")

CKPT = f"{ROOT}/data/processed/nettcr_official/checkpoint/ours_pan.keras"
IN = f"{ROOT}/data/immrep25/stage3/stage5_nettcr_input.csv"
OUT = f"{ROOT}/results/M48_stage5_nettcr_scores.csv"
JSN = f"{ROOT}/results/M48_stage5_nettcr_run.json"

MAXLEN = dict(pep=12, a1=7, a2=8, a3=22, b1=6, b2=7, b3=23)
COLS = dict(pep="peptide", a1="A1", a2="A2", a3="A3", b1="B1", b2="B2", b3="B3")


def main():
    import keras_utils
    import tensorflow as tf

    d = pd.read_csv(IN)
    if "label" in d.columns or "binder" in d.columns:
        sys.exit("[m48] input carries a label column -- seal violation, refusing to run")
    print(f"[m48] rows {len(d)}  peptides {d.peptide.nunique()}  alleles {d.allele.nunique()}")

    enc = keras_utils.blosum50_20aa
    x = {k: np.float32(keras_utils.enc_list_bl_max_len(d[c], enc, MAXLEN[k]) / 5)
         for k, c in COLS.items()}

    model = tf.keras.models.load_model(CKPT, compile=False)
    p = model.predict(x, batch_size=4096, verbose=2).reshape(-1)

    out = pd.DataFrame({"pair_id": d.pair_id, "peptide": d.peptide,
                        "allele": d.allele, "nettcr_score": p})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.to_csv(OUT, index=False)

    # Label-free sanity: a degenerate baseline (all one value) would be useless
    # as a comparator, and we must find that out now rather than in stage 6.
    per_pep = out.groupby("peptide").nettcr_score.agg(["mean", "std"])
    meta = {
        "rows": int(len(out)),
        "peptides": int(d.peptide.nunique()),
        "checkpoint": CKPT,
        "score_min": float(p.min()), "score_max": float(p.max()),
        "score_mean": float(p.mean()), "score_std": float(p.std()),
        "n_nan": int(np.isnan(p).sum()),
        "within_peptide_std_median": float(per_pep["std"].median()),
        "across_peptide_mean_std": float(per_pep["mean"].std()),
        "note": "predictions only; no label read, no AUROC computed (stage 6 scores this)",
    }
    with open(JSN, "w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"[m48] scores min {p.min():.4f} max {p.max():.4f} "
          f"mean {p.mean():.4f} sd {p.std():.4f} nan {meta['n_nan']}")
    print(f"[m48] within-peptide sd (median) {meta['within_peptide_std_median']:.4f}, "
          f"across-peptide sd {meta['across_peptide_mean_std']:.4f}")
    print(f"[m48] STAGE5_OK -> {OUT}")


if __name__ == "__main__":
    main()
