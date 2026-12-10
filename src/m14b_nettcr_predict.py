"""
M14 -- score the OFFICIAL NetTCR-2.2 model (trained by us with the authors'
unmodified train_nettcr_2_2_pan.py) on our unseen-peptide test set.

Encoding is taken verbatim from their training script: BLOSUM50 20aa,
divided by 5, zero-padded to their own per-loop maxima.
"""
import os, sys, json
import numpy as np
import pandas as pd

NT = "/data/work/dream/external/NetTCR-2.2"
sys.path.insert(0, f"{NT}/src")
sys.path.insert(0, "/data/work/dream/src")

CKPT = "/data/work/dream/data/processed/nettcr_official/checkpoint/ours_pan.keras"
TEST = f"{NT}/our_data/test_full.csv"
MAXLEN = dict(pep=12, a1=7, a2=8, a3=22, b1=6, b2=7, b3=23)


def main():
    import keras_utils
    import tensorflow as tf
    from common import evaluate

    enc = keras_utils.blosum50_20aa
    d = pd.read_csv(TEST)
    print(f"[m14b] test rows {len(d)}  peptides {d.peptide.nunique()}")

    cols = dict(pep="peptide", a1="A1", a2="A2", a3="A3", b1="B1", b2="B2", b3="B3")
    x = {k: np.float32(keras_utils.enc_list_bl_max_len(d[c], enc, MAXLEN[k]) / 5)
         for k, c in cols.items()}

    model = tf.keras.models.load_model(CKPT, compile=False)
    p = model.predict(x, batch_size=4096, verbose=2).reshape(-1)
    print(f"[m14b] scores: min {p.min():.4f} max {p.max():.4f} mean {p.mean():.4f}")

    # test_full.csv already carries the benchmark columns for exactly these rows
    te = d

    evaluate(te, p, "M14_nettcr_official",
             notes="Official NetTCR-2.2 code (authors' train_nettcr_2_2_pan.py, "
                   "multi-kernel Conv1D over 6 CDR loops + peptide, BLOSUM50/5 encoding, "
                   "inverse-log peptide sample weights) trained by us on our seen-peptide "
                   "train/val split (387,097 / 52,710 rows), all 25 epochs (early-stopping patience "
                   "6 never triggered; best val loss 0.0770 at epoch 21). Only the .h5->.keras "
                   "checkpoint format and a Keras-3 metric shape annotation were changed.",
             extra={"val_auroc_seen_peptides": 0.9953, "val_auc01_seen_peptides": 0.9789, "best_val_loss": 0.0770, "epochs_run": 25,
                    "test_rows_scored": int(len(d)), "test_rows_total": 133958,
                    "coverage": round(len(d) / 133958, 4)})


if __name__ == "__main__":
    main()
