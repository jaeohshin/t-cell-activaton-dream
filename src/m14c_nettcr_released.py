"""
M14r -- the AUTHORS' RELEASED NetTCR-2.2 pan model (20 TFLite checkpoints from
models/nettcr_2_2_pan, the 5x5 nested-CV ensemble shipped with the paper) scored
on our unseen-peptide test set.

Inference follows src/make_webserver_prediction.py verbatim: average the
sigmoid outputs of all 20 t.{t}.v.{v} models.

Why this run matters. Seven of our 14 test peptides appear in the authors'
training file (nettcr_2_2_full_dataset.csv) and seven do not. The released
model has therefore memorised half of our test set and has never seen the other
half, so splitting its score by that boundary measures, inside one published
SOTA model, how much of its reported performance is recall of training epitopes
rather than generalisation to new ones. Our own M14 run (same code, trained on
our epitope-disjoint split) is the no-leak control.
"""
import os, sys, json
import numpy as np
import pandas as pd

NT = "/data/work/dream/external/NetTCR-2.2"
sys.path.insert(0, f"{NT}/src")
sys.path.insert(0, "/data/work/dream/src")

CKPT = f"{NT}/models/nettcr_2_2_pan/checkpoint"
TEST = f"{NT}/our_data/test_full.csv"
AUTHOR_TRAIN = f"{NT}/data/nettcr_2_2_full_dataset.csv"
MAXLEN = dict(pep=12, a1=7, a2=8, a3=22, b1=6, b2=7, b3=23)
RES = "/data/work/dream/results"


def lev(a, b):
    """Levenshtein distance -- the metric the TAP challenge uses to keep test
    peptides >=4 edits away from anything published."""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def encode(d):
    import keras_utils
    enc = keras_utils.blosum50_20aa
    cols = dict(pep="peptide", a1="A1", a2="A2", a3="A3", b1="B1", b2="B2", b3="B3")
    return {k: np.float32(keras_utils.enc_list_bl_max_len(d[c], enc, MAXLEN[k]) / 5)
            for k, c in cols.items()}


def run_one(path, x, n):
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=path)
    ind, outd = it.get_input_details(), it.get_output_details()
    it.resize_tensor_input(outd[0]["index"], [n, outd[0]["shape"][1]])
    for i in range(len(ind)):
        it.resize_tensor_input(ind[i]["index"],
                               [n, ind[i]["shape"][1], ind[i]["shape"][2]])
    it.allocate_tensors()
    for i in range(len(ind)):
        key = ind[i]["name"].split(":")[0].split("_")[-1]
        it.set_tensor(ind[i]["index"], x[key])
    it.invoke()
    return it.get_tensor(outd[0]["index"]).reshape(-1)


def main():
    from common import evaluate, auc01
    from sklearn.metrics import roc_auc_score

    d = pd.read_csv(TEST)
    author_peps = set(pd.read_csv(AUTHOR_TRAIN).peptide.unique())
    seen = sorted(p for p in d.peptide.unique() if p in author_peps)
    unseen = sorted(p for p in d.peptide.unique() if p not in author_peps)
    print(f"[m14c] test rows {len(d)}; peptides in authors' train: {len(seen)} "
          f"{seen}\n        not in authors' train: {len(unseen)} {unseen}")

    x = encode(d)
    n = len(d)
    models = sorted(f for f in os.listdir(CKPT) if f.endswith(".tflite"))
    print(f"[m14c] averaging {len(models)} released checkpoints")

    acc = np.zeros(n, dtype=np.float64)
    for i, f in enumerate(models):
        acc += run_one(f"{CKPT}/{f}", x, n)
        print(f"  {i+1}/{len(models)} {f}", flush=True)
    p = acc / len(models)
    print(f"[m14c] scores min {p.min():.4f} max {p.max():.4f} mean {p.mean():.4f}")

    extra = {"n_checkpoints": len(models),
             "authors_train_peptides_in_our_test": len(seen),
             "our_test_peptides_total": int(d.peptide.nunique())}

    # Membership is the wrong axis here: the 7 "absent" peptides are all
    # single-substitution variants of NLVPMVATV, which IS in the authors' set.
    # The TAP challenge requires >=4 edits from anything published, so bucket by
    # the minimum Levenshtein distance to the authors' training peptides instead.
    dist = {p_: min(lev(p_, q) for q in author_peps) for p_ in d.peptide.unique()}
    for p_ in sorted(dist, key=lambda k: dist[k]):
        print(f"        {p_:12s} min_edit_to_authors_train = {dist[p_]}")
    extra["min_edit_distance_per_peptide"] = {k: int(v) for k, v in dist.items()}
    extra["max_min_edit_distance"] = int(max(dist.values()))

    dd = d.assign(score=p, dist=d.peptide.map(dist))
    buckets = [("d0", lambda v: v == 0), ("d1", lambda v: v == 1),
               ("d2plus", lambda v: v >= 2), ("d4plus_challenge", lambda v: v >= 4)]
    for tag, sel in buckets:
        peps = [k for k, v in dist.items() if sel(v)]
        sub = dd[dd.peptide.isin(peps)]
        per, per01 = [], []
        for _, g in sub.groupby("peptide"):
            if g.label.nunique() > 1 and g.label.sum() >= 5:
                per.append(roc_auc_score(g.label, g.score))
                per01.append(auc01(g.label.to_numpy(), g.score.to_numpy()))
        extra[f"macro_auroc_{tag}"] = float(np.nanmean(per)) if per else float("nan")
        extra[f"macro_auc01_{tag}"] = float(np.nanmean(per01)) if per01 else float("nan")
        extra[f"n_peptides_{tag}"] = len(per)
        s = (f"macro_auroc={extra[f'macro_auroc_{tag}']:.4f}  "
             f"macro_auc01={extra[f'macro_auc01_{tag}']:.4f}") if per else "no peptides"
        print(f"[m14c] edit {tag:17s} peptides={len(per):2d}  {s}")

    evaluate(d, p, "M14r_nettcr_released",
             notes="The authors' released NetTCR-2.2 pan model: all 20 shipped TFLite "
                   "checkpoints (5x5 nested CV) averaged, inference copied from their "
                   "make_webserver_prediction.py. The headline macro AUROC is NOT a "
                   f"generalisation number: of our {d.peptide.nunique()} test peptides, "
                   f"{extra['n_peptides_d0']} are identical to an authors'-train peptide and "
                   f"{extra['n_peptides_d1']} are single substitutions of NLVPMVATV, which is. "
                   "Only LTDEMIAQY (7 edits) meets the TAP challenge's >=4-edit requirement. "
                   "Read macro_auroc_d0 / _d1 / _d2plus, not macro_auroc.",
             extra=extra)


if __name__ == "__main__":
    main()
