"""
M17c -- Clean A/B ablation on the exact 739 complexes (train=424, test=315)
comparing:
  - M13c baseline (212 enFoldX features)
  - Task 1A: 3D M12 STCRDab contact potential (mean+std across 5 Boltz-2 models)
  - Task 1B: mmCSM-PPI style Bound-vs-Unbound ANM dynamics (Delta MSF, lambda1..5)
  - Combined & compact DoF-controlled physical models.

Also evaluates training-free 3D M12 scores and checks fixed tie-safe macro AUC0.1.
Writes results/M17_ablation_summary.csv.
"""
import json
import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/data/work/dream/src")
from common import auc01  # noqa: E402

ROOT = "/data/work/dream"
IDX = f"{ROOT}/data/structures/cplx/index.csv"
FE_ENF = f"{ROOT}/data/processed/enfoldx_features.csv"
FE_M12 = f"{ROOT}/data/processed/m12_3d_features.csv"
FE_NMA = f"{ROOT}/data/processed/nma_features.csv"
RES = f"{ROOT}/results"


def macro_metrics(df, score):
    d = df.copy()
    d["s"] = np.asarray(score, dtype=float)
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
        sub = d[(d.label == 1) | (d.neg_type == nt)]
        out[f"auroc_{nt}"] = (
            float(roc_auc_score(sub.label, sub.s)) if sub.label.nunique() > 1 else float("nan")
        )
    out["shortcut_gap"] = out["auroc_across"] - out["auroc_within"]
    if len(per) > 2:
        rng = np.random.default_rng(0)
        bs = [
            per.auroc.sample(len(per), replace=True, random_state=int(r)).mean()
            for r in rng.integers(0, 10 ** 6, 400)
        ]
        out["macro_auroc_lo"] = float(np.percentile(bs, 2.5))
        out["macro_auroc_hi"] = float(np.percentile(bs, 97.5))
    return out, per


def fit_eval(Xtr, ytr, Xte, kind, seed=0, C=1.0):
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xte)
    if kind == "ridge":
        m = LogisticRegression(l1_ratio=0, C=C, max_iter=5000, random_state=seed)
        m.fit(A, ytr)
        return m.predict_proba(B)[:, 1], m
    if kind == "rf":
        m = RandomForestClassifier(n_estimators=500, min_samples_leaf=3, n_jobs=16, random_state=seed)
        m.fit(A, ytr)
        return m.predict_proba(B)[:, 1], m
    if kind == "xgb":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=15,
            min_child_samples=10, subsample=0.8, colsample_bytree=0.6,
            verbosity=-1, random_state=seed, n_jobs=16,
        )
        m.fit(A, ytr)
        return m.predict_proba(B)[:, 1], m
    raise ValueError(kind)


def main():
    ix = pd.read_csv(IDX)
    fe_enf = pd.read_csv(FE_ENF)
    fe_m12 = pd.read_csv(FE_M12)
    fe_nma = pd.read_csv(FE_NMA)

    d = (
        ix.merge(fe_enf, on="complex_id", how="inner")
        .merge(fe_m12, on="complex_id", how="inner")
        .merge(fe_nma, on="complex_id", how="inner")
    )
    tr = d[d.split == "train"].reset_index(drop=True)
    te = d[d.split == "test"].reset_index(drop=True)
    print(f"[m17c] merged dataset: total={len(d)} (train={len(tr)}, test={len(te)})", flush=True)

    enf_cols = sorted(c for c in fe_enf.columns if c.startswith(("mean_", "std_")))
    m12_cols = sorted(c for c in fe_m12.columns if c.startswith(("mean_", "std_")))
    nma_cols = sorted(
        c for c in fe_nma.columns
        if c.startswith(("mean_", "std_")) and "has_5A_contact" not in c
    )

    compact_bases_enf = [
        "iptm", "chain_pair_iptm_A_P", "chain_pair_iptm_B_P",
        "avg_pae_interaction_cdr3a_P", "avg_pae_interaction_cdr3b_P",
        "avg_contact_probs_cdr3a_P", "avg_contact_probs_cdr3b_P", "avg_plddt_P",
    ]
    compact_bases_m12 = [
        "m12_3d_cdr3_paired_sum", "m12_3d_cdr3_mean", "m12_3d_cdr3_norm",
        "m12_3d_cdr3_posw", "m12_3d_cdr3_min", "m12_3d_ncont_cdr3b",
    ]
    compact_bases_nma = [
        "nma_lam1", "nma_dlam1", "nma_bound_msf_iface",
        "nma_dmsf_iface_mean", "nma_rel_dmsf_iface_mean", "nma_shear_normal_ratio",
    ]
    compact_cols = []
    for b in compact_bases_enf + compact_bases_m12 + compact_bases_nma:
        compact_cols.extend([f"mean_{b}", f"std_{b}"])
    compact_cols = [c for c in compact_cols if c in d.columns]

    summary = []

    # 1. Training-free 3D M12 checks
    for name, score in [
        ("M17_0a_m12_3d_zeroshot_norm", te["mean_m12_3d_cdr3_norm"].to_numpy()),
        ("M17_0b_m12_3d_zeroshot_posw", te["mean_m12_3d_cdr3_posw"].to_numpy()),
        ("M17_0c_m12_3d_zeroshot_paired", -te["mean_m12_3d_cdr3_paired_sum"].to_numpy()),
    ]:
        met, _ = macro_metrics(te, score)
        met["model"] = name
        met["n_features"] = 0
        met["kinds"] = "training-free"
        summary.append(met)

    # 2. Supervised A/B ablations
    experiments = [
        ("M13c_baseline", enf_cols, ["ridge", "xgb", "rf"], 1.0),
        ("M13b_baseline_ridge", enf_cols, ["ridge"], 1.0),
        ("M17a0_m12_3d_only_ens", m12_cols, ["ridge", "xgb", "rf"], 1.0),
        ("M17a0_m12_3d_only_ridge", m12_cols, ["ridge"], 1.0),
        ("M17a_enfoldx_plus_m12_3d_ens", enf_cols + m12_cols, ["ridge", "xgb", "rf"], 1.0),
        ("M17a_enfoldx_plus_m12_3d_ridge", enf_cols + m12_cols, ["ridge"], 1.0),
        ("M17b0_nma_only_ens", nma_cols, ["ridge", "xgb", "rf"], 1.0),
        ("M17b0_nma_only_ridge", nma_cols, ["ridge"], 1.0),
        ("M17b_enfoldx_plus_nma_ens", enf_cols + nma_cols, ["ridge", "xgb", "rf"], 1.0),
        ("M17b_enfoldx_plus_nma_ridge", enf_cols + nma_cols, ["ridge"], 1.0),
        ("M17c_all_ens", enf_cols + m12_cols + nma_cols, ["ridge", "xgb", "rf"], 1.0),
        ("M17c_all_ridge", enf_cols + m12_cols + nma_cols, ["ridge"], 1.0),
        ("M17d_compact_physics_ens", compact_cols, ["ridge", "xgb", "rf"], 0.5),
        ("M17d_compact_physics_ridge", compact_cols, ["ridge"], 0.5),
    ]

    for name, cols, kinds, C in experiments:
        Xtr = np.nan_to_num(tr[cols].to_numpy(np.float64))
        Xte = np.nan_to_num(te[cols].to_numpy(np.float64))
        ytr = tr.label.to_numpy()
        ps = []
        ridge_model = None
        for k in kinds:
            p, m = fit_eval(Xtr, ytr, Xte, k, seed=0, C=C)
            ps.append(p)
            if k == "ridge":
                ridge_model = m
        score = np.mean(ps, axis=0)
        met, per = macro_metrics(te, score)
        met["model"] = name
        met["n_features"] = len(cols)
        met["kinds"] = "+".join(kinds)
        summary.append(met)

        if name in ("M17a_enfoldx_plus_m12_3d_ens", "M17b_enfoldx_plus_nma_ens",
                    "M17c_all_ens", "M17d_compact_physics_ens", "M17d_compact_physics_ridge"):
            per.to_csv(f"{RES}/{name}_per_peptide.csv", index=False)
            pd.DataFrame({
                "complex_id": te.complex_id, "peptide": te.peptide, "hla": te.hla,
                "label": te.label, "neg_type": te.neg_type, "score": score,
            }).to_csv(f"{RES}/{name}_predictions.csv.gz", index=False)
            with open(f"{RES}/{name}_metrics.json", "w") as fh:
                json.dump(met, fh, indent=2)

        if name in ("M17c_all_ridge", "M17d_compact_physics_ridge") and ridge_model is not None:
            imp = sorted(zip(cols, ridge_model.coef_[0]), key=lambda x: -abs(x[1]))[:12]
            print(f"\n[{name}] top |coef|:", [f"{a}:{b:+.3f}" for a, b in imp])

    sdf = pd.DataFrame(summary)[
        ["model", "n_features", "kinds", "macro_auroc", "macro_auroc_lo", "macro_auroc_hi",
         "macro_auc01", "auroc_all", "auroc_within", "auroc_across", "shortcut_gap"]
    ]
    sdf.to_csv(f"{RES}/M17_ablation_summary.csv", index=False)
    print("\n=== M17 A/B ABLATION SUMMARY (sorted by macro_auc01) ===")
    print(sdf.sort_values("macro_auc01", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== M17 A/B ABLATION SUMMARY (sorted by auroc_within) ===")
    print(sdf.sort_values("auroc_within", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()

