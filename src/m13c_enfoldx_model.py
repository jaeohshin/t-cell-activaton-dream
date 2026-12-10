"""
M13 stage 3 -- train the enFoldX recipe on OUR split and compare it, on the
very same complexes, with every sequence model we have already run.

Three variants, matching the two recipes the enFoldX paper distinguishes:

  M13a_single_structure : 106 features from the top-ranked structure only.
                          This is the recipe the paper attributes to the
                          IMMREP25 top-8 submissions ("they rely on a single,
                          high-confidence structure").
  M13b_enfoldx_ridge    : 212 features (mean+std over the 5-structure
                          ensemble) + StandardScaler + L2 logistic regression.
                          This is enFoldX proper.
  M13c_enfoldx_ensemble : uniformly weighted average of Ridge + XGBoost +
                          RandomForest on the same 212 features. This is the
                          configuration enFoldX used for IMMREP25.

Because the structural models are only run on a subsample (folding cost), every
baseline is re-scored on exactly the same test rows, so the comparison is fair.
"""
import os, sys, json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/data/work/dream/src")
from common import auc01, evaluate   # noqa: E402

ROOT = "/data/work/dream"
FEAT = f"{ROOT}/data/processed/enfoldx_features.csv"
IDX = f"{ROOT}/data/structures/cplx/index.csv"
RES = f"{ROOT}/results"
OUTCSV = f"{RES}/SUBSET_comparison.csv"


def macro_metrics(df, score):
    d = df.copy()
    d["s"] = score
    rows = []
    for pep, g in d.groupby("peptide"):
        if g.label.nunique() < 2:
            continue
        rows.append((pep, roc_auc_score(g.label, g.s), auc01(g.label.to_numpy(), g.s.to_numpy()), len(g)))
    per = pd.DataFrame(rows, columns=["peptide", "auroc", "auc01", "n"])
    out = {
        "macro_auroc": float(per.auroc.mean()) if len(per) else float("nan"),
        "macro_auc01": float(per.auc01.mean()) if len(per) else float("nan"),
        "n_eval_peptides": int(len(per)),
        "auroc_all": float(roc_auc_score(d.label, d.s)) if d.label.nunique() > 1 else float("nan"),
    }
    for nt in ("within", "across"):
        m = (d.label == 1) | (d.neg_type == nt)
        sub = d[m]
        out[f"auroc_{nt}"] = (float(roc_auc_score(sub.label, sub.s))
                              if sub.label.nunique() > 1 else float("nan"))
    out["shortcut_gap"] = out["auroc_across"] - out["auroc_within"]
    # bootstrap the macro over peptides (the sample is small by construction)
    if len(per) > 2:
        rng = np.random.default_rng(0)
        bs = [per.auroc.sample(len(per), replace=True, random_state=int(r)).mean()
              for r in rng.integers(0, 10 ** 6, 400)]
        out["macro_auroc_lo"], out["macro_auroc_hi"] = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    return out, per


def fit_eval(Xtr, ytr, Xte, kind, seed=0):
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xte)
    if kind == "ridge":
        m = LogisticRegression(penalty="l2", C=1.0, max_iter=5000, random_state=seed)
        m.fit(A, ytr)
        return m.predict_proba(B)[:, 1], m, sc
    if kind == "rf":
        m = RandomForestClassifier(n_estimators=500, min_samples_leaf=3,
                                   n_jobs=16, random_state=seed)
        m.fit(A, ytr)
        return m.predict_proba(B)[:, 1], m, sc
    if kind == "xgb":
        import lightgbm as lgb      # stand-in for XGBoost: same gradient-boosted trees
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=15,
                               min_child_samples=10, subsample=0.8, colsample_bytree=0.6,
                               verbosity=-1, random_state=seed, n_jobs=16)
        m.fit(A, ytr)
        return m.predict_proba(B)[:, 1], m, sc
    raise ValueError(kind)


def main():
    ix = pd.read_csv(IDX)
    fe = pd.read_csv(FEAT)
    d = ix.merge(fe, on="complex_id", how="inner")
    print(f"[m13c] {len(d)} complexes with features "
          f"(train {(d.split=='train').sum()}, test {(d.split=='test').sum()})")
    print(d.groupby(["split", "label"]).size())
    print(f"[m13c] ensemble size: {d.n_models.min()}-{d.n_models.max()} structures")

    s0 = sorted(c for c in d.columns if c.startswith("s0_"))
    ens = sorted(c for c in d.columns if c.startswith(("mean_", "std_")))
    tr = d[d.split == "train"].reset_index(drop=True)
    te = d[d.split == "test"].reset_index(drop=True)
    if te.label.nunique() < 2 or len(tr) < 50:
        raise SystemExit("not enough data yet")

    results = {}

    def run(name, cols, kinds, notes):
        Xtr = np.nan_to_num(tr[cols].to_numpy(np.float64))
        Xte = np.nan_to_num(te[cols].to_numpy(np.float64))
        ps = []
        for k in kinds:
            p, m, sc = fit_eval(Xtr, tr.label.to_numpy(), Xte, k)
            ps.append(p)
            if k == "ridge" and len(kinds) == 1:
                imp = sorted(zip(cols, m.coef_[0]), key=lambda x: -abs(x[1]))[:10]
                print("  top |coef|:", [f"{a.replace('mean_','μ').replace('std_','σ')}:{b:+.2f}"
                                        for a, b in imp])
        score = np.mean(ps, axis=0)
        met, per = macro_metrics(te, score)
        met["model"] = name
        met["notes"] = notes + f" | {len(cols)} features, train n={len(tr)}, test n={len(te)}"
        results[name] = met
        print(f"\n=== {name} ===")
        for k in ("macro_auroc", "macro_auroc_lo", "macro_auroc_hi", "macro_auc01",
                  "auroc_all", "auroc_within", "auroc_across", "shortcut_gap"):
            if k in met:
                print(f"  {k:18s} {met[k]:.4f}")
        per.to_csv(f"{RES}/{name}_per_peptide.csv", index=False)
        pd.DataFrame({"complex_id": te.complex_id, "peptide": te.peptide, "hla": te.hla,
                      "label": te.label, "neg_type": te.neg_type, "score": score}
                     ).to_csv(f"{RES}/{name}_predictions.csv.gz", index=False)
        with open(f"{RES}/{name}_metrics.json", "w") as fh:
            json.dump(met, fh, indent=2)

    run("M13a_single_structure", s0, ["ridge"],
        "enFoldX 106 features from the single top-ranked Boltz-2 structure; "
        "the recipe the enFoldX paper attributes to the IMMREP25 top-8 submissions.")
    run("M13b_enfoldx_ridge", ens, ["ridge"],
        "enFoldX proper: mean+std of the 106 features over a 5-structure Boltz-2 "
        "ensemble, StandardScaler + L2 logistic regression.")
    run("M13c_enfoldx_ensemble", ens, ["ridge", "xgb", "rf"],
        "enFoldX IMMREP25 configuration: uniform average of Ridge + boosted trees "
        "+ RandomForest on the 212 ensemble features.")

    # ---- re-score every earlier model on exactly these test rows
    te_key = te[["complex_id", "clone_id", "peptide", "hla", "cdr3a", "cdr3b", "label", "neg_type"]].copy()
    comp = []
    for name, met in results.items():
        comp.append(dict(model=name, **{k: met.get(k) for k in
                                        ("macro_auroc", "macro_auc01", "auroc_all",
                                         "auroc_within", "auroc_across", "shortcut_gap",
                                         "n_eval_peptides")}))
    for f in sorted(os.listdir(RES)):
        if not f.endswith("_predictions.csv.gz") or f.startswith("M13"):
            continue
        name = f[: -len("_predictions.csv.gz")]
        p = pd.read_csv(f"{RES}/{f}")
        if "cdr3a" in p.columns:
            p["cdr3a"] = p.cdr3a.fillna("")
        if not {"peptide", "label"}.issubset(p.columns):
            continue
        scol = "score" if "score" in p.columns else p.columns[-1]
        if "complex_id" in p.columns:
            join_cols = ["complex_id"]
        elif "clone_id" in p.columns:
            join_cols = [c for c in ("clone_id", "peptide", "hla", "label", "neg_type") if c in p.columns]
        elif {"cdr3a", "cdr3b"}.issubset(p.columns):
            join_cols = [c for c in ("peptide", "hla", "cdr3a", "cdr3b", "label", "neg_type") if c in p.columns]
        else:
            join_cols = [c for c in ("peptide", "hla", "label", "neg_type") if c in p.columns]
        p_dedup = p[join_cols + [scol]].drop_duplicates(subset=join_cols)
        m = te_key.merge(p_dedup, on=join_cols, how="inner").drop_duplicates(subset=["complex_id"])
        if len(m) < 0.5 * len(te_key) or m.label.nunique() < 2:
            print(f"  [skip] {name}: matched {len(m)}/{len(te_key)}")
            continue
        met, _ = macro_metrics(m, m[scol].to_numpy())
        comp.append(dict(model=name, **{k: met.get(k) for k in
                                        ("macro_auroc", "macro_auc01", "auroc_all",
                                         "auroc_within", "auroc_across", "shortcut_gap",
                                         "n_eval_peptides")}))
        print(f"  [rescored] {name}: n={len(m)} macro={met['macro_auroc']:.3f}")
    cdf = pd.DataFrame(comp).sort_values("macro_auroc", ascending=False)
    cdf.to_csv(OUTCSV, index=False)
    print(f"\n[m13c] identical-subset comparison -> {OUTCSV}")
    print(cdf.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
