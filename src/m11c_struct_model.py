"""
M11 stage 2 -- does a PREDICTED structure help on unseen peptides?

A/B test against M2, which is the same LightGBM on the same sequence features.

  M11a_struct_plus : M2 features + Boltz structural features
  M11b_struct_only : CDR3/V-J features + structural features, with the raw
                     positional peptide encoding REMOVED. The peptide is
                     described only by the shape and chemistry of the surface
                     it presents. If structure carries transferable signal,
                     this is where it shows: a model that cannot memorise
                     peptide identity because it never sees the letters.
"""
import sys, time
sys.path.insert(0, "/data/work/dream/src")
import numpy as np
import pandas as pd
import lightgbm as lgb
from common import load_data, evaluate, seen_val_split, quick_metrics
from features import featurize

SF = "/data/work/dream/data/processed/struct_features.csv"


def run():
    tr, te = load_data()
    sf = pd.read_csv(SF)
    scols = [c for c in sf.columns if c.startswith("s_")]
    print(f"[m11c] struct table {len(sf)} rows x {len(scols)} features")

    n_tr = len(tr)
    both = pd.concat([tr, te], ignore_index=True)
    cov = both.merge(sf[["hla", "peptide"]], on=["hla", "peptide"], how="left", indicator=True)
    print(f"[m11c] coverage: {(cov._merge=='both').mean():.3f} of rows, "
          f"test {(cov._merge[n_tr:]=='both').mean():.3f}")
    S = both.merge(sf, on=["hla", "peptide"], how="left")[scols].to_numpy(np.float32)
    S = np.nan_to_num(S, nan=0.0)

    fitm, valm = seen_val_split(tr)
    y = tr.label.to_numpy()

    Xall, nall = featurize(both, use_tcr=True)
    # peptide-identity columns, as named by features.featurize
    pep_cols = [i for i, n in enumerate(nall) if n.startswith(("pep_", "pepk_"))]
    keep = [i for i in range(len(nall)) if i not in set(pep_cols)]
    print(f"[m11c] dropping {len(pep_cols)} peptide-identity features for struct_only")

    variants = [
        ("M11a_struct_plus", np.hstack([Xall, S]), nall + scols,
         "M2 features + Boltz-2 predicted pMHC structure features (SASA/bulge/updot/rim)."),
        ("M11b_struct_only", np.hstack([Xall[:, keep], S]), [nall[i] for i in keep] + scols,
         "CDR3/V-J + structure only; raw peptide sequence encoding removed."),
    ]

    for name, X, names, notes in variants:
        t0 = time.time()
        names = [n.replace(":", "_").replace("*", "_") for n in names]
        Xtr, Xte = X[:n_tr], X[n_tr:]
        ds_tr = lgb.Dataset(Xtr[fitm], y[fitm], feature_name=names)
        ds_va = lgb.Dataset(Xtr[valm], y[valm], reference=ds_tr)
        params = dict(objective="binary", metric="auc", learning_rate=0.05,
                      num_leaves=127, min_data_in_leaf=100, feature_fraction=0.6,
                      bagging_fraction=0.8, bagging_freq=1, verbosity=-1,
                      num_threads=16, seed=0)
        b = lgb.train(params, ds_tr, num_boost_round=1200, valid_sets=[ds_va],
                      callbacks=[lgb.early_stopping(60, verbose=False),
                                 lgb.log_evaluation(300)])
        ni = b.best_iteration
        seen = quick_metrics(tr[valm], b.predict(Xtr[valm], num_iteration=ni))
        s = b.predict(Xte, num_iteration=ni)
        evaluate(te, s, name, notes + f" | {Xtr.shape[1]} feats, {ni} trees, {time.time()-t0:.0f}s",
                 extra=seen)
        imp = sorted(zip(names, b.feature_importance("gain")), key=lambda x: -x[1])
        print("  top:", [f"{n}:{int(g)}" for n, g in imp[:12]])
        sg = sum(g for n, g in imp if n.startswith("s_"))
        print(f"  structural share of gain: {sg/max(sum(g for _,g in imp),1):.3f}")


if __name__ == "__main__":
    run()
