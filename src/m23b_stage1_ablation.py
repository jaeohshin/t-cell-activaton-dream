"""
M23b -- Detailed ablation & length-residualized audit of M22 Extra3D feature groups:
  - Pure 3D RMSD (5-seed MHC/Pep-aligned structural spread)
  - Pure PDE (unused Boltz-2 distance error at CDR3/TCR-P)
  - Biophysical SASA & chemical contacts (BSA, H-bonds, salt bridges, hydrophobic, aromatic)
  - Asymmetric pair_chains_iptm (P->A, P->B)
  - Global confidence (conf_score, complex_iplddt, complex_ipde, complex_pde)
  - Combined clean Extra3D (without global scaffold confidence) vs Full Extra3D + residLen
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/data/work/dream/src")
from common import RESULTS  # noqa: E402
from m23_stage1_eval import (  # noqa: E402
    IDX_5K, FE_ENF, FE_M12, FE_NMA, FE_EXT, M12_POT,
    evaluate_all_axes, fit_ens, fit_toppush_linear, macro_metrics,
    residualize_within_peptide, select_m21_interface,
)
from m12_contact_potential import score_pairs as m12_score_pairs  # noqa: E402


def main():
    ix = pd.read_csv(IDX_5K)
    fe_enf = pd.read_csv(FE_ENF)
    fe_m12 = pd.read_csv(FE_M12)
    fe_nma = pd.read_csv(FE_NMA)
    fe_ext = pd.read_csv(FE_EXT)
    d = (
        ix.merge(fe_enf, on="complex_id", how="inner")
        .merge(fe_m12, on="complex_id", how="inner")
        .merge(fe_nma, on="complex_id", how="inner")
        .merge(fe_ext, on="complex_id", how="inner")
    )
    z = np.load(M12_POT, allow_pickle=True)
    d["m12b_seq_score"] = m12_score_pairs(d, z["energy"], z["posmap"], {"a": z["pm_a"], "b": z["pm_b"]}, mode="paired")
    tr = d[d.split == "train"].reset_index(drop=True)
    te = d[d.split == "test"].reset_index(drop=True)
    pep2cl = te.drop_duplicates("peptide").set_index("peptide")["pep_cluster"].to_dict()

    ext_cols = sorted(c for c in fe_ext.columns if c != "complex_id")
    g_rmsd = [c for c in ext_cols if c.startswith("rmsd3d_")]
    g_pde = [c for c in ext_cols if "_pde_" in c]
    g_bio = [c for c in ext_cols if any(k in c for k in ("bsa_", "hbonds_", "saltbridges_", "hydrophobic_", "aromatic_", "ncont", "mindist_"))]
    g_pci = [c for c in ext_cols if "_pci_" in c]
    g_glob = [c for c in ext_cols if any(k in c for k in ("conf_score", "complex_iplddt", "complex_ipde", "complex_pde"))]
    g_clean_ext = sorted(g_rmsd + g_pde + g_bio + g_pci)  # strictly no global complex_pde/conf_score
    iface_108 = select_m21_interface(fe_enf, fe_m12, fe_nma)
    # Remove noisy/high-cardinality plddt_P / pae_P / NMA? Test clean subset + core 108
    g_iface_core = [c for c in iface_108 if any(k in c for k in ("iptm", "cdr3a_P", "cdr3b_P", "m12_3d_", "dmsf_", "shear_normal"))]

    groups = [
        ("Ext_RMSD3D_only", g_rmsd, "ens"),
        ("Ext_PDE_only", g_pde, "ens"),
        ("Ext_Biophys_SASA_only", g_bio, "ens"),
        ("Ext_Asym_ipTM_only", g_pci, "ens"),
        ("Ext_GlobalConf_only", g_glob, "ens"),
        ("Ext_Clean_NoGlobalConf", g_clean_ext, "ens"),
        ("Ext_Clean_NoGlobalConf_rank", g_clean_ext, "rank_ens"),
        ("Ext_Full_111d_ens", ext_cols, "ens"),
        ("Ext_Full_111d_rank", ext_cols, "rank_ens"),
        ("CoreIface_plus_ExtClean_ens", sorted(g_iface_core + g_clean_ext), "ens"),
        ("CoreIface_plus_ExtFull_ens", sorted(g_iface_core + ext_cols), "ens"),
    ]

    rows = []
    for name, cols, kind in groups:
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

        row, _ = evaluate_all_axes(name, te, sc, pep2cl, extra={"cv_macro_auroc": cv_m["macro_auroc"], "n_features": len(cols)})
        rows.append(row)
        if name in ("Ext_Clean_NoGlobalConf", "Ext_Full_111d_ens", "CoreIface_plus_ExtFull_ens"):
            r_row, _ = evaluate_all_axes(f"{name}_residLen", te, residualize_within_peptide(te, sc), pep2cl, extra={"cv_macro_auroc": np.nan, "n_features": len(cols)})
            rows.append(r_row)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(f"{RESULTS}/M23b_stage1_ablation.csv", index=False)
    cols_show = ["model", "n_features", "cv_macro_auroc", "macro_auroc_14p", "macro_auc01_14p", "macro_auroc_8cl", "macro_auc01_8cl", "macro_auroc_6far", "macro_auc01_6far", "auroc_within", "shortcut_gap"]
    print(df_out[cols_show].sort_values("macro_auroc_8cl", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()

