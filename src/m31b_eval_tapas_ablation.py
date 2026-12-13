"""
M31b -- Leakage-free A/B ablation of TAPAS-inspired interface confidence (pDockQ2, avgipae),
confident 5A contacts (pLDDT >= 70 & PAE <= 10), and 3D docking geometry on top of
M30 (ExtClean_103d_withinOnly_rank) and M29b (TrainSel_114d_stdRank).

Zero test-time normalization; any feature selection is performed strictly inside train / CV fold.

Writes:
  - results/M31_tapas_ablation_summary.csv
  - results/M31_tapas_train_univariate.csv
  - results/M31_tapas_audit.json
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
    FE_EXT,
    IDX_5K,
    evaluate_all_axes,
    fit_ens,
    fit_toppush_linear,
    macro_metrics,
    residualize_within_peptide,
)
from m29b_compact_check import pick_top_k_within  # noqa: E402
from m30_roadmap3_diff_compact import fit_within_diff_linear, select_compact_within_features  # noqa: E402

FE_M27 = "/data/work/dream/data/processed/physics_energy_5k.csv"
FE_M28 = "/data/work/dream/data/processed/shear_catchbond_5k.csv"
FE_TAPAS = "/data/work/dream/data/processed/tapas_iface_features_5k.csv"


def fit_pred(tr_df, te_df, cols, mode):
    tr_w = tr_df[(tr_df.label == 1) | (tr_df.neg_type == "within")].reset_index(drop=True)
    Xtr_all = np.nan_to_num(tr_df[cols].to_numpy(np.float64))
    ytr_all = tr_df.label.to_numpy()
    Xtr_w = np.nan_to_num(tr_w[cols].to_numpy(np.float64))
    ytr_w = tr_w.label.to_numpy()
    Xte = np.nan_to_num(te_df[cols].to_numpy(np.float64))

    if mode == "within_only_rank":
        pr, ph, prf = fit_ens(Xtr_w, ytr_w, Xte, seed=0)
        pdiff = fit_within_diff_linear(Xtr_all, tr_df, Xte, l2=3.0, top_push_w=0.4)
        return 0.25 * pr + 0.25 * ph + 0.25 * prf + 0.25 * pdiff
    if mode == "std_rank":
        pr, ph, prf = fit_ens(Xtr_all, ytr_all, Xte, seed=0)
        pa = fit_toppush_linear(Xtr_all, tr_df, Xte, mode="asym_top", tau=2.5, l2=1.0, hard_neg_weight=2.0)
        pp = fit_toppush_linear(Xtr_all, tr_df, Xte, mode="pairwise", l2=1.0, hard_neg_weight=2.0)
        return 0.2 * (pr + ph + prf + pa + pp)
    raise ValueError(mode)


def main():
    t0 = time.time()
    ix = pd.read_csv(IDX_5K)
    fe_ext = pd.read_csv(FE_EXT)
    fe_m27 = pd.read_csv(FE_M27)
    fe_m28 = pd.read_csv(FE_M28)
    fe_tapas = pd.read_csv(FE_TAPAS)

    d = (
        ix.merge(fe_ext, on="complex_id", how="inner")
        .merge(fe_m27, on="complex_id", how="inner")
        .merge(fe_m28, on="complex_id", how="inner")
        .merge(fe_tapas, on="complex_id", how="inner")
    )
    tr = d[d.split == "train"].reset_index(drop=True)
    te = d[d.split == "test"].reset_index(drop=True)
    pep2cl = te.drop_duplicates("peptide").set_index("peptide")["pep_cluster"].to_dict()

    # 1. Strictly train-only univariate audit of TAPAS features
    tr_w = tr[(tr.label == 1) | (tr.neg_type == "within")].reset_index(drop=True)
    tr_len = (tr_w.cdr3a.fillna("").str.len() + tr_w.cdr3b.fillna("").str.len()).to_numpy()
    tapas_cols = sorted(c for c in fe_tapas.columns if c != "complex_id")

    peps_tr = []
    for _, g in tr_w.groupby("peptide"):
        if g.label.nunique() == 2 and len(g) >= 8:
            peps_tr.append((g.index.to_numpy(), g.label.to_numpy()))

    uni_rows = []
    for c in tapas_cols:
        v = np.nan_to_num(tr_w[c].to_numpy(np.float64))
        if np.std(v) < 1e-9:
            continue
        auc_pool = float(roc_auc_score(tr_w.label, v))
        pep_aucs = [roc_auc_score(y, v[idx]) for idx, y in peps_tr if np.std(v[idx]) > 1e-9]
        auc_macro = float(np.mean(pep_aucs)) if pep_aucs else np.nan
        sp_len = float(spearmanr(v, tr_len)[0])
        uni_rows.append({
            "feature": c,
            "train_within_pooled_auroc": auc_pool,
            "train_within_macro_auroc": auc_macro,
            "abs_macro_dev": abs(auc_macro - 0.5) if not np.isnan(auc_macro) else 0.0,
            "train_spearman_cdr3len": sp_len,
        })
    df_uni = pd.DataFrame(uni_rows).sort_values("abs_macro_dev", ascending=False)
    df_uni.to_csv(f"{RESULTS}/M31_tapas_train_univariate.csv", index=False)
    print("[m31b] Top 20 TAPAS features on TRAIN ONLY (within-HLA macro AUROC):")
    print(df_uni.head(20).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 2. Define feature sets cleanly
    ext_clean = sorted(
        c for c in fe_ext.columns
        if c != "complex_id" and not any(k in c for k in ("conf_score", "complex_iplddt", "complex_ipde", "complex_pde"))
    )
    m27_cols = sorted(c for c in fe_m27.columns if c != "complex_id")
    m28_std_cols = sorted(c for c in fe_m28.columns if c.startswith("std_"))

    tapas_conf4_best = [
        "tapas_best_avgipae_pmhc",
        "tapas_best_avgipae_tcr",
        "tapas_best_pdockq2_pmhc",
        "tapas_best_pdockq2_tcr",
    ]
    tapas_geom11_best = [
        "tapas_best_cdr3_all_pep_centroid_dist",
        "tapas_best_cdr3_all_pep_confident_residue_contacts_5a",
        "tapas_best_cdr3_all_pep_group1_contact_fraction_5a",
        "tapas_best_cdr3_all_pep_group2_contact_fraction_5a",
        "tapas_best_cdr3_all_pep_residue_contacts_5a",
        "tapas_best_cdr3a_pep_confident_residue_contacts_5a",
        "tapas_best_cdr3a_pep_residue_contacts_5a",
        "tapas_best_cdr3b_pep_confident_residue_contacts_5a",
        "tapas_best_cdr3b_pep_residue_contacts_5a",
        "tapas_best_tcr_over_peptide_angle_proxy",
        "tapas_best_tcr_pep_centroid_dist",
    ]
    tapas_15_best = sorted(tapas_conf4_best + tapas_geom11_best)

    # Pure geometry (no PAE/pLDDT/pDockQ2) vs all-TAPAS
    tapas_pure_geom_cols = sorted(
        c for c in tapas_cols
        if not any(k in c for k in ("avgipae", "ifplddt", "pdockq2", "confident"))
    )
    tapas_ens_no_max = sorted(c for c in tapas_cols if not c.startswith("tapas_max_"))

    def make_selector(base_mode, extra_pool=None, k_tapas=0):
        """Returns callable(train_df) -> list[str] with zero test leakage."""
        def _sel(df_fit):
            cols = []
            if base_mode == "ext103":
                cols.extend(ext_clean)
            elif base_mode == "m29b":
                cols.extend(ext_clean)
                cols.extend(pick_top_k_within(df_fit, m27_cols, 6))
                cols.extend(pick_top_k_within(df_fit, m28_std_cols, 5))
            if extra_pool is not None:
                if k_tapas > 0:
                    chosen, _ = select_compact_within_features(df_fit, extra_pool, k=k_tapas)
                    cols.extend(chosen)
                else:
                    cols.extend(extra_pool)
            return sorted(set(cols))
        return _sel

    specs = [
        # Baselines
        ("Base_M30_ExtClean103_withinOnly", make_selector("ext103"), "within_only_rank"),
        ("Base_M29b_114d_stdRank", make_selector("m29b"), "std_rank"),
        # TAPAS standalone
        ("TAPAS_Conf4_best_withinOnly", make_selector("none", tapas_conf4_best), "within_only_rank"),
        ("TAPAS_Geom11_best_withinOnly", make_selector("none", tapas_geom11_best), "within_only_rank"),
        ("TAPAS_15_best_withinOnly", make_selector("none", tapas_15_best), "within_only_rank"),
        ("TAPAS_15_best_stdRank", make_selector("none", tapas_15_best), "std_rank"),
        ("TAPAS_AllEns_Top20_withinOnly", make_selector("none", tapas_ens_no_max, k_tapas=20), "within_only_rank"),
        ("TAPAS_AllEns_stdRank", make_selector("none", tapas_ens_no_max), "std_rank"),
        # Additive on M30 (within_only_rank)
        ("M30_plus_TAPAS_Conf4_best", make_selector("ext103", tapas_conf4_best), "within_only_rank"),
        ("M30_plus_TAPAS_Geom11_best", make_selector("ext103", tapas_geom11_best), "within_only_rank"),
        ("M30_plus_TAPAS_15_best", make_selector("ext103", tapas_15_best), "within_only_rank"),
        ("M30_plus_TAPAS_PureGeom_Top10", make_selector("ext103", tapas_pure_geom_cols, k_tapas=10), "within_only_rank"),
        ("M30_plus_TAPAS_Ens_Top12_withinOnly", make_selector("ext103", tapas_ens_no_max, k_tapas=12), "within_only_rank"),
        ("M30_plus_TAPAS_Ens_Top12_stdRank", make_selector("ext103", tapas_ens_no_max, k_tapas=12), "std_rank"),
        # Additive on M29b (std_rank & within_only_rank)
        ("M29b_plus_TAPAS_15_best_stdRank", make_selector("m29b", tapas_15_best), "std_rank"),
        ("M29b_plus_TAPAS_15_best_withinOnly", make_selector("m29b", tapas_15_best), "within_only_rank"),
        ("M29b_plus_TAPAS_Ens_Top12_stdRank", make_selector("m29b", tapas_ens_no_max, k_tapas=12), "std_rank"),
        ("M29b_plus_TAPAS_Ens_Top12_withinOnly", make_selector("m29b", tapas_ens_no_max, k_tapas=12), "within_only_rank"),
    ]

    rows = []
    preds = {}
    selected_full = {}
    for name, sel_fn, mode in specs:
        oof = np.zeros(len(tr))
        for fold in range(5):
            vm = (tr.cv_fold == fold).to_numpy()
            tr_f = tr.loc[~vm].reset_index(drop=True)
            va_f = tr.loc[vm].reset_index(drop=True)
            cols_f = sel_fn(tr_f)
            oof[vm] = fit_pred(tr_f, va_f, cols_f, mode)
        cvm, _ = macro_metrics(tr, oof)

        cols_full = sel_fn(tr)
        selected_full[name] = cols_full
        sc = fit_pred(tr, te, cols_full, mode)
        preds[name] = sc
        row, _ = evaluate_all_axes(
            name, te, sc, pep2cl,
            extra={"cv_macro_auroc": cvm["macro_auroc"], "cv_macro_auc01": cvm["macro_auc01"], "n_features": len(cols_full)},
        )
        r_row, _ = evaluate_all_axes(
            f"{name}_residLen", te, residualize_within_peptide(te, sc), pep2cl,
            extra={"cv_macro_auroc": np.nan, "cv_macro_auc01": np.nan, "n_features": len(cols_full)},
        )
        rows.extend([row, r_row])

    df_out = pd.DataFrame(rows)
    df_out.to_csv(f"{RESULTS}/M31_tapas_ablation_summary.csv", index=False)

    # Controlled within-HLA logistic regression audit
    te_w = te[(te.label == 1) | (te.neg_type == "within")]
    X_conf = pd.get_dummies(te_w[["peptide", "va", "vb"]], drop_first=True).astype(float)
    X_conf["la"] = te_w.cdr3a.fillna("").str.len().to_numpy()
    X_conf["lb"] = te_w.cdr3b.str.len().to_numpy()
    Xc = StandardScaler().fit_transform(X_conf.to_numpy())

    ctrl = {}
    for name in preds:
        bw = preds[name][(te.label == 1) | (te.neg_type == "within")]
        lr = LogisticRegression(C=1.0, max_iter=1000).fit(
            np.hstack([Xc, StandardScaler().fit_transform(bw.reshape(-1, 1))]),
            te_w.label,
        )
        ctrl[name] = {
            "coef_controlling_pep_V_len": float(lr.coef_[0, -1]),
            "spearman_vs_len_cdr3a": float(spearmanr(bw, te_w.cdr3a.fillna("").str.len())[0]),
        }

    audit = {
        "train_top12_tapas_ens": select_compact_within_features(tr, tapas_ens_no_max, k=12)[0],
        "train_top20_tapas_ens": select_compact_within_features(tr, tapas_ens_no_max, k=20)[0],
        "train_top10_tapas_pure_geom": select_compact_within_features(tr, tapas_pure_geom_cols, k=10)[0],
        "controlled_coefs": ctrl,
    }
    with open(f"{RESULTS}/M31_tapas_audit.json", "w") as fh:
        json.dump(audit, fh, indent=2)

    cols_show = [
        "model", "n_features", "cv_macro_auroc",
        "macro_auroc_14p", "macro_auc01_14p",
        "macro_auroc_8cl", "macro_auc01_8cl",
        "macro_auroc_6far", "macro_auc01_6far",
        "auroc_within", "shortcut_gap",
    ]
    non_res = df_out[~df_out.model.str.endswith("_residLen")]
    print("\n=== M31 TAPAS ABLATION SUMMARY (non-residLen, sorted by macro_auroc_8cl) ===")
    print(non_res[cols_show].sort_values("macro_auroc_8cl", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== M31 TAPAS ABLATION _residLen (sorted by macro_auroc_8cl) ===")
    res = df_out[df_out.model.str.endswith("_residLen")]
    print(res[cols_show].sort_values("macro_auroc_8cl", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== CONTROLLED WITHIN-HLA COEF (pep + Va + Vb + CDR3a/b_len) ===")
    for name in non_res.sort_values("macro_auroc_8cl", ascending=False)["model"]:
        c = ctrl[name]
        print(f"  {name:38s}: coef={c['coef_controlling_pep_V_len']:+.4f}, sp_lenA={c['spearman_vs_len_cdr3a']:+.3f}")

    print(f"\n[m31b] done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

