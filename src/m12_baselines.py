"""
M1  peptide+HLA only (TCR deliberately removed)  -- the shortcut control.
M2  k-mer / Atchley features + LightGBM           -- the sequence-ML baseline.

Both are reported twice:
  seen-peptide   : held-out TCR clones, epitopes the model trained on
  unseen-peptide : the test split, >=4 edits from every training epitope
The gap between the two is the thing this whole benchmark exists to measure.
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
    both = pd.concat([tr, te], ignore_index=True)   # featurize together: shared V/J codes
    fitm, valm = seen_val_split(tr)
    print(f"[split] fit={fitm.sum()} seen-val={valm.sum()} unseen-test={len(te)}")

    for name, use_tcr, notes in [
        ("M1_peptide_only", False,
         "LightGBM on peptide+HLA features only; TCR removed. Shortcut control."),
        ("M2_kmer_lgbm", True,
         "LightGBM on Atchley positional + 3-mer hash of CDR3a/b, peptide, HLA pseudoseq, V/J genes."),
    ]:
        t0 = time.time()
        X, names = featurize(both, use_tcr=use_tcr)
        Xtr, Xte = X[:n_tr], X[n_tr:]
        y = tr.label.to_numpy()

        ds_tr = lgb.Dataset(Xtr[fitm], y[fitm], feature_name=names)
        ds_va = lgb.Dataset(Xtr[valm], y[valm], reference=ds_tr)
        params = dict(objective="binary", metric="auc", learning_rate=0.05,
                      num_leaves=127, min_data_in_leaf=100, feature_fraction=0.6,
                      bagging_fraction=0.8, bagging_freq=1, verbosity=-1,
                      num_threads=16, seed=0)
        booster = lgb.train(params, ds_tr, num_boost_round=1200, valid_sets=[ds_va],
                            callbacks=[lgb.early_stopping(60, verbose=False),
                                       lgb.log_evaluation(200)])
        ni = booster.best_iteration
        seen = quick_metrics(tr[valm], booster.predict(Xtr[valm], num_iteration=ni))
        s = booster.predict(Xte, num_iteration=ni)
        evaluate(te, s, name,
                 notes + f" | {Xtr.shape[1]} features, {ni} trees, {time.time()-t0:.0f}s",
                 extra=seen)
        imp = sorted(zip(names, booster.feature_importance("gain")), key=lambda x: -x[1])[:12]
        print("  top features:", [f"{n}:{int(g)}" for n, g in imp])


if __name__ == "__main__":
    run()
