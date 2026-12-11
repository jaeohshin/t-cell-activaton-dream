"""
M24b -- Stage 2 Evaluation:
  Evaluate unbound pMHC (M+P) normalization & bound-vs-unbound induced-fit
  features (data/processed/pmhc_delta_features_5k.csv) combined with Stage 1
  Extra3D and M21 scaffold-removed interface features.

Writes:
  - results/M24_stage2_summary.csv
  - results/M24_stage2_audit.json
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
from m12_contact_potential import score_pairs as m12_score_pairs  # noqa: E402
from m23_stage1_eval import (  # noqa: E402
    IDX_5K, FE_ENF, FE_M12, FE_NMA, FE_EXT, M12_POT,
    evaluate_all_axes, fit_ens, fit_toppush_linear, macro_metrics,
    residualize_within_peptide, select_m21_interface,
)

FE_PMHC = "/data/work/dream/data/processed/pmhc_delta_features_5k.csv"


def main():
    t0 = time.time()
    ix = pd.read_csv(IDX_5K)
    fe_enf = pd.read_csv(FE_ENF)
    fe_m12 = pd.read_csv(FE_M12)
    fe_nma = pd.read_csv(FE_NMA)
    fe_ext = pd.read_csv(FE_EXT)
    fe_pm = pd.read_csv(FE_PMHC)

    d = (
        ix.merge(fe_enf, on="complex_id", how="inner")
        .merge(fe_m12, on="complex_id", how="inner")
        .merge(fe_nma, on="complex_id", how="inner")
        .merge(fe_ext, on="complex_id", how="inner")
        .merge(fe_pm, on="complex_id", how="inner")
    )
    z = np.load(M12_POT, allow_pickle=True)
    m12b_sc = m12_score_pairs(d, z["energy"], z["posmap"], {"a": z["pm_a"], "b": z["pm_b"]}, mode="paired")

    # Compute bound - unbound delta features (removing peptide-intrinsic Boltz bias)
    extra_cols_df = pd.DataFrame({
        "m12b_seq_score": m12b_sc,
        "delta_plddt_P_mean": d["mean_avg_plddt_P"] - d["unb_plddt_P_mean"],
        "delta_pae_MP_mean": d["mean_avg_pae_interaction_M_P"] - d["unb_pae_MP_mean"],
        "delta_iptm_MP": d["mean_chain_pair_iptm_M_P"] - d["unb_iptm_mean"],
        "delta_pep_rmsd_vs_unb": d["rmsd3d_mhc_P_mean"] - d["unb_pep_rmsd_5seed"],
        "ratio_pep_rmsd_bound_unb": d["rmsd3d_mhc_P_mean"] / np.maximum(d["unb_pep_rmsd_5seed"], 0.1),
        "ratio_plddt_P_bound_unb": d["mean_avg_plddt_P"] / np.maximum(d["unb_plddt_P_mean"], 1.0),
    }, index=d.index)
    d = pd.concat([d, extra_cols_df], axis=1)

    tr = d[d.split == "train"].reset_index(drop=True)
    te = d[d.split == "test"].reset_index(drop=True)
    pep2cl = te.drop_duplicates("peptide").set_index("peptide")["pep_cluster"].to_dict()

    ext_cols = sorted(c for c in fe_ext.columns if c != "complex_id")
    ext_clean = [c for c in ext_cols if not any(k in c for k in ("conf_score", "complex_iplddt", "complex_ipde", "complex_pde"))]
    pmhc_delta_cols = [
        "induced_fit_pep_rmsd_mean", "induced_fit_pep_rmsd_std",
        "induced_fit_pep_rmsd_min_ensemble", "induced_fit_pep_mid_rmsd",
        "delta_plddt_P_mean", "delta_pae_MP_mean", "delta_iptm_MP",
        "delta_pep_rmsd_vs_unb", "ratio_pep_rmsd_bound_unb", "ratio_plddt_P_bound_unb",
    ]
    pmhc_all_cols = pmhc_delta_cols + [
        "unb_plddt_P_mean", "unb_pae_MP_mean", "unb_pde_MP_mean", "unb_iptm_mean", "unb_pep_rmsd_5seed"
    ]
    iface_108 = select_m21_interface(fe_enf, fe_m12, fe_nma)
    # Replace raw plddt_P / pae_P with bound-unbound delta in debiased 108
    iface_debiased = [c for c in iface_108 if ("plddt_P" not in c and "pae_P" not in c)] + pmhc_delta_cols

    specs = [
        ("M24_pMHC_Delta_Only_ens", pmhc_delta_cols, "ens"),
        ("M24_pMHC_All_Only_ens", pmhc_all_cols, "ens"),
        ("M24_ExtClean_plus_pMHC_delta_ens", sorted(ext_clean + pmhc_delta_cols), "ens"),
        ("M24_ExtFull_plus_pMHC_delta_ens", sorted(ext_cols + pmhc_delta_cols), "ens"),
        ("M24_ExtFull_plus_pMHC_all_ens", sorted(ext_cols + pmhc_all_cols), "ens"),
        ("M24_ExtFull_plus_pMHC_delta_rank", sorted(ext_cols + pmhc_delta_cols), "rank_ens"),
        ("M24_ExtFull_M12b_plus_pMHC_delta_rank", sorted(ext_cols + pmhc_delta_cols + ["m12b_seq_score"]), "rank_ens"),
        ("M24_DebiasedIface_plus_ExtFull_ens", sorted(iface_debiased + ext_cols), "ens"),
        ("M24_DebiasedIface_plus_ExtFull_rank", sorted(iface_debiased + ext_cols), "rank_ens"),
    ]

    rows = []
    best_sc, best_name, best_8cl = None, None, -1.0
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

        row, _ = evaluate_all_axes(name, te, sc, pep2cl, extra={"cv_macro_auroc": cv_m["macro_auroc"], "cv_macro_auc01": cv_m["macro_auc01"], "n_features": len(cols)})
        rows.append(row)
        if row["macro_auroc_8cl"] > best_8cl:
            best_8cl = row["macro_auroc_8cl"]
            best_name = name
            best_sc = sc
        if name in ("M24_ExtFull_plus_pMHC_delta_ens", "M24_ExtFull_plus_pMHC_delta_rank", "M24_DebiasedIface_plus_ExtFull_rank"):
            r_row, _ = evaluate_all_axes(f"{name}_residLen", te, residualize_within_peptide(te, sc), pep2cl, extra={"cv_macro_auroc": np.nan, "cv_macro_auc01": np.nan, "n_features": len(cols)})
            rows.append(r_row)

    # Univariate check for new pMHC delta features within-HLA
    te_w = te[(te.label == 1) | (te.neg_type == "within")]
    uni = []
    for c in pmhc_delta_cols:
        auc_w = roc_auc_score(te_w.label, te_w[c])
        uni.append({"feature": c, "dir": "+" if auc_w >= 0.5 else "-", "auroc_within": max(auc_w, 1.0 - auc_w)})
    uni.sort(key=lambda x: -x["auroc_within"])

    X_conf = pd.get_dummies(te_w[["peptide", "va", "vb"]], drop_first=True).astype(float)
    X_conf["la"] = te_w.cdr3a.fillna("").str.len().to_numpy()
    X_conf["lb"] = te_w.cdr3b.str.len().to_numpy()
    Xc = StandardScaler().fit_transform(X_conf.to_numpy())
    bw = best_sc[(te.label == 1) | (te.neg_type == "within")]
    lr_best = LogisticRegression(C=1.0, max_iter=1000).fit(np.hstack([Xc, StandardScaler().fit_transform(bw.reshape(-1, 1))]), te_w.label)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(f"{RESULTS}/M24_stage2_summary.csv", index=False)
    with open(f"{RESULTS}/M24_stage2_audit.json", "w") as fh:
        json.dump({
            "best_model": best_name,
            "within_hla_coef_controlling_pep_V_len_best": float(lr_best.coef_[0, -1]),
            "spearman_best_vs_len_cdr3a_within": float(spearmanr(bw, te_w.cdr3a.fillna("").str.len())[0]),
            "univariate_pmhc_deltas_within": uni,
        }, fh, indent=2)

    cols_show = ["model", "cv_macro_auroc", "macro_auroc_14p", "macro_auc01_14p", "macro_auroc_8cl", "macro_auc01_8cl", "macro_auroc_6far", "macro_auc01_6far", "auroc_within", "shortcut_gap"]
    print("\n=== M24 STAGE 2 SUMMARY (sorted by macro_auroc_8cl) ===")
    print(df_out[cols_show].sort_values("macro_auroc_8cl", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nUnivariate pMHC delta features (within-HLA):")
    for u in uni[:6]:
        print(f"  {u['dir']} {u['feature']}: {u['auroc_within']:.4f}")
    print(f"\n[m24b] done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

