"""
M29 -- Evaluate Roadmap Improvements #1 (M27 Continuous Physics Energy) and
#2 (M28 Shear-Force Catch-Bond Pulling) on the 5,000-complex cohort against
the Stage 1 baseline (Ext_Clean_NoGlobalConf_rank, 103d).

Evaluates strictly under all M21/M23 axes:
  - 5-fold unseen-cluster CV
  - 14-Peptide, 8-Cluster, 6-Far, within-HLA, shortcut_gap
  - Length-residualized diagnostics (residLen)
  - Controlled within-HLA logistic regression (controlling peptide + TRAV + TRBV + CDR3 lengths)
  - Univariate within-HLA AUROCs for new physics & shear features

Writes:
  - results/M29_roadmap12_summary.csv
  - results/M29_roadmap12_per_peptide.csv
  - results/M29_roadmap12_audit.json
"""
import json
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/data/work/dream/src")
from common import RESULTS  # noqa: E402
from m23_stage1_eval import (  # noqa: E402
    FAR_PEPS,
    IDX_5K, FE_EXT,
    evaluate_all_axes, fit_ens, fit_toppush_linear, macro_metrics,
    residualize_within_peptide,
)

FE_M27 = "/data/work/dream/data/processed/physics_energy_5k.csv"
FE_M28 = "/data/work/dream/data/processed/shear_catchbond_5k.csv"


def main():
    t0 = time.time()
    ix = pd.read_csv(IDX_5K)
    fe_ext = pd.read_csv(FE_EXT)
    fe_m27 = pd.read_csv(FE_M27)
    fe_m28 = pd.read_csv(FE_M28)

    d = (
        ix.merge(fe_ext, on="complex_id", how="inner")
        .merge(fe_m27, on="complex_id", how="inner")
        .merge(fe_m28, on="complex_id", how="inner")
    )
    tr = d[d.split == "train"].reset_index(drop=True)
    te = d[d.split == "test"].reset_index(drop=True)
    pep2cl = te.drop_duplicates("peptide").set_index("peptide")["pep_cluster"].to_dict()

    ext_cols = sorted(c for c in fe_ext.columns if c != "complex_id")
    ext_clean = [c for c in ext_cols if not any(k in c for k in ("conf_score", "complex_iplddt", "complex_ipde", "complex_pde"))]
    m27_cols = sorted(c for c in fe_m27.columns if c != "complex_id")
    m28_cols = sorted(c for c in fe_m28.columns if c != "complex_id")

    print(f"[m29] merged n={len(d)} (tr={len(tr)}, te={len(te)}) | ext_clean={len(ext_clean)}, m27={len(m27_cols)}, m28={len(m28_cols)}", flush=True)

    specs = [
        ("Base_ExtClean_103d_ens", ext_clean, "ens"),
        ("Base_ExtClean_103d_rank", ext_clean, "rank_ens"),
        ("R1_PhysEnergy_Only_ens", m27_cols, "ens"),
        ("R1_PhysEnergy_Only_rank", m27_cols, "rank_ens"),
        ("R1_ExtClean_plus_PhysEnergy_ens", sorted(ext_clean + m27_cols), "ens"),
        ("R1_ExtClean_plus_PhysEnergy_rank", sorted(ext_clean + m27_cols), "rank_ens"),
        ("R2_ShearCatchBond_Only_ens", m28_cols, "ens"),
        ("R2_ShearCatchBond_Only_rank", m28_cols, "rank_ens"),
        ("R2_ExtClean_plus_Shear_ens", sorted(ext_clean + m28_cols), "ens"),
        ("R2_ExtClean_plus_Shear_rank", sorted(ext_clean + m28_cols), "rank_ens"),
        ("R12_PhysEnergy_plus_Shear_rank", sorted(m27_cols + m28_cols), "rank_ens"),
        ("R12_ExtClean_Phys_Shear_ens", sorted(ext_clean + m27_cols + m28_cols), "ens"),
        ("R12_ExtClean_Phys_Shear_rank", sorted(ext_clean + m27_cols + m28_cols), "rank_ens"),
    ]

    rows = []
    per_tables = {}
    test_preds = {}
    for name, cols, kind in specs:
        oof = np.zeros(len(tr))
        for fold in range(5):
            vm = (tr.cv_fold == fold).to_numpy()
            Xtr = np.nan_to_num(tr.loc[~vm, cols].to_numpy(np.float64))
            ytr = tr.loc[~vm, "label"].to_numpy()
            Xva = np.nan_to_num(tr.loc[vm, cols].to_numpy(np.float64))
            pr, ph, prf = fit_ens(Xtr, ytr, Xva, seed=0)
            if kind == "rank_ens":
                pa = fit_toppush_linear(Xtr, tr.loc[~vm].reset_index(drop=True), Xva, mode="asym_top", tau=2.5, l2=1.0, hard_neg_weight=2.0)
                pp = fit_toppush_linear(Xtr, tr.loc[~vm].reset_index(drop=True), Xva, mode="pairwise", l2=1.0, hard_neg_weight=2.0)
                oof[vm] = 0.2 * (pr + ph + prf + pa + pp)
            else:
                oof[vm] = (pr + ph + prf) / 3.0
        cv_m, _ = macro_metrics(tr, oof)

        Xtr = np.nan_to_num(tr[cols].to_numpy(np.float64))
        ytr = tr.label.to_numpy()
        Xte = np.nan_to_num(te[cols].to_numpy(np.float64))
        pr, ph, prf = fit_ens(Xtr, ytr, Xte, seed=0)
        if kind == "rank_ens":
            pa = fit_toppush_linear(Xtr, tr, Xte, mode="asym_top", tau=2.5, l2=1.0, hard_neg_weight=2.0)
            pp = fit_toppush_linear(Xtr, tr, Xte, mode="pairwise", l2=1.0, hard_neg_weight=2.0)
            sc = 0.2 * (pr + ph + prf + pa + pp)
        else:
            sc = (pr + ph + prf) / 3.0

        test_preds[name] = sc
        row, per = evaluate_all_axes(name, te, sc, pep2cl, extra={"cv_macro_auroc": cv_m["macro_auroc"], "cv_macro_auc01": cv_m["macro_auc01"], "n_features": len(cols)})
        rows.append(row)
        per_tables[name] = per

        if name in (
            "Base_ExtClean_103d_rank",
            "R1_ExtClean_plus_PhysEnergy_rank",
            "R2_ExtClean_plus_Shear_rank",
            "R12_ExtClean_Phys_Shear_rank",
        ):
            r_row, _ = evaluate_all_axes(f"{name}_residLen", te, residualize_within_peptide(te, sc), pep2cl, extra={"cv_macro_auroc": np.nan, "cv_macro_auc01": np.nan, "n_features": len(cols)})
            rows.append(r_row)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(f"{RESULTS}/M29_roadmap12_summary.csv", index=False)

    # Univariate top features within-HLA for M27 and M28 separately
    te_w = te[(te.label == 1) | (te.neg_type == "within")]

    def _top_uni(cols_sub):
        res = []
        for c in cols_sub:
            try:
                v = te_w[c].to_numpy()
                if np.std(v) < 1e-9:
                    continue
                a = roc_auc_score(te_w.label, v)
                res.append({"feature": c, "dir": "+" if a >= 0.5 else "-", "auroc_within": max(a, 1.0 - a)})
            except Exception:
                pass
        res.sort(key=lambda x: -x["auroc_within"])
        return res[:12]

    uni_m27 = _top_uni(m27_cols)
    uni_m28 = _top_uni(m28_cols)

    best_row = df_out[~df_out.model.str.endswith("residLen")].sort_values("macro_auroc_8cl", ascending=False).iloc[0]
    best_name = best_row["model"]
    best_sc = test_preds[best_name]

    # Per-peptide comparison vs Base_ExtClean_103d_rank
    per_out = per_tables["Base_ExtClean_103d_rank"][["peptide", "n", "auroc", "auc01"]].rename(
        columns={"auroc": "base103_auroc", "auc01": "base103_auc01"}
    ).merge(
        per_tables[best_name][["peptide", "auroc", "auc01"]].rename(
            columns={"auroc": f"{best_name}_auroc", "auc01": f"{best_name}_auc01"}
        ),
        on="peptide",
    )
    per_out["pep_cluster"] = per_out.peptide.map(pep2cl)
    per_out["is_far_non_a02"] = per_out.peptide.isin(FAR_PEPS)
    per_out.to_csv(f"{RESULTS}/M29_roadmap12_per_peptide.csv", index=False)

    # Controlled within-HLA regression check
    X_conf = pd.get_dummies(te_w[["peptide", "va", "vb"]], drop_first=True).astype(float)
    X_conf["la"] = te_w.cdr3a.fillna("").str.len().to_numpy()
    X_conf["lb"] = te_w.cdr3b.str.len().to_numpy()
    Xc = StandardScaler().fit_transform(X_conf.to_numpy())
    bw = best_sc[(te.label == 1) | (te.neg_type == "within")]
    lr_best = LogisticRegression(C=1.0, max_iter=1000).fit(np.hstack([Xc, StandardScaler().fit_transform(bw.reshape(-1, 1))]), te_w.label)

    with open(f"{RESULTS}/M29_roadmap12_audit.json", "w") as fh:
        json.dump({
            "best_model": best_name,
            "within_hla_coef_controlling_pep_V_len_best": float(lr_best.coef_[0, -1]),
            "spearman_best_vs_len_cdr3a_within": float(spearmanr(bw, te_w.cdr3a.fillna("").str.len())[0]),
            "top_m27_physics_features_within": uni_m27,
            "top_m28_shear_features_within": uni_m28,
        }, fh, indent=2)

    cols_show = ["model", "n_features", "cv_macro_auroc", "macro_auroc_14p", "macro_auc01_14p", "macro_auroc_8cl", "macro_auc01_8cl", "macro_auroc_6far", "macro_auc01_6far", "auroc_within", "shortcut_gap"]
    print("\n=== M29 ROADMAP #1 + #2 SUMMARY (sorted by macro_auroc_8cl) ===")
    print(df_out[cols_show].sort_values("macro_auroc_8cl", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nTop M27 physics features (within-HLA):")
    for u in uni_m27[:6]:
        print(f"  {u['dir']} {u['feature']}: {u['auroc_within']:.4f}")
    print("\nTop M28 shear catch-bond features (within-HLA):")
    for u in uni_m28[:6]:
        print(f"  {u['dir']} {u['feature']}: {u['auroc_within']:.4f}")
    print(f"\n[m29] done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

