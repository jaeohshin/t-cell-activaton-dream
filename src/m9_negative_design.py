"""
M9  Negative-design ablation.

Everything so far collapses on unseen peptides. Before concluding that the
models are at fault, this asks how much of the collapse is an artefact of how
the negatives were made. The same LightGBM is trained under four regimes and
scored on the identical unseen-peptide test set:

  all       1 within-HLA + 2 across-HLA negatives  (the default benchmark)
  within    hard negatives only -- same HLA, different peptide
  across    easy negatives only -- a peptide from another HLA
  balanced  all negatives, but sample-weighted so every training epitope
            contributes equally, which removes the "popular epitope" prior

If the unseen-peptide number moves a lot between regimes, the benchmark is
measuring label design. If it does not, the failure is in the models.
"""
import sys, time
sys.path.insert(0, "/data/work/dream/src")
import numpy as np
import pandas as pd
import lightgbm as lgb
from common import load_data, evaluate, seen_val_split, quick_metrics
from features import featurize


def run():
    tr, te = load_data()
    n_tr = len(tr)
    both = pd.concat([tr, te], ignore_index=True)
    X, names = featurize(both, use_tcr=True)
    Xtr, Xte = X[:n_tr], X[n_tr:]
    y = tr.label.to_numpy()
    fitm, valm = seen_val_split(tr)
    nt = tr.neg_type.to_numpy()

    regimes = {
        "all":      np.ones(len(tr), bool),
        "within":   (nt == "pos") | (nt == "within"),
        "across":   (nt == "pos") | (nt == "across"),
        "balanced": np.ones(len(tr), bool),
    }
    results = []
    for reg, keep in regimes.items():
        t0 = time.time()
        fm, vm = fitm & keep, valm & keep
        w = np.ones(len(tr), dtype=np.float32)
        if reg == "balanced":
            cnt = tr.peptide.map(tr[fitm].peptide.value_counts()).fillna(1).to_numpy()
            w = (1.0 / cnt).astype(np.float32)
            w *= len(w) / w.sum()
        ds_tr = lgb.Dataset(Xtr[fm], y[fm], weight=w[fm], feature_name=names)
        ds_va = lgb.Dataset(Xtr[vm], y[vm], weight=w[vm], reference=ds_tr)
        params = dict(objective="binary", metric="auc", learning_rate=0.05, num_leaves=127,
                      min_data_in_leaf=100, feature_fraction=0.6, bagging_fraction=0.8,
                      bagging_freq=1, verbosity=-1, num_threads=16, seed=0)
        b = lgb.train(params, ds_tr, num_boost_round=1200, valid_sets=[ds_va],
                      callbacks=[lgb.early_stopping(60, verbose=False)])
        seen = quick_metrics(tr[vm], b.predict(Xtr[vm], num_iteration=b.best_iteration))
        r = evaluate(te, b.predict(Xte, num_iteration=b.best_iteration),
                     f"M9_negdesign_{reg}",
                     f"LightGBM (same features as M2) trained with negative regime '{reg}'. "
                     f"{b.best_iteration} trees, {time.time()-t0:.0f}s", extra=seen)
        results.append(r)
    pd.DataFrame(results).to_csv("/data/work/dream/results/M9_negative_design_summary.csv", index=False)


if __name__ == "__main__":
    run()
