"""
M35 (Stage 4 Final & Production 3-Engine Pipeline):
  Complete 4,996-complex VDJdb (Train=3,139, Test=1,857) + IMMREP25 (1,000) evaluation
  across ALL THREE co-folding engines:
    1. Boltz-2 HLA-only (M32b_PlusMD5 131d)
    2. Protenix-v2 + MMseqs2 (PT2_Inv8 ZeroShot & Heavy-L2 Ridge)
    3. AF3 + MMseqs2 (AF3_Inv8 ZeroShot, 4Conf_Hbond, Heavy-L2 Ridge)
    4. Cross-Engine Early-Fusion vs Late-Fusion (Train 5-Fold CV + Held-Out 1,857 Test + IMMREP25 Transfer)
  Writes:
    - results/M35_final_3engine_vdjdb_summary.csv
    - results/M35_final_3engine_per_peptide.csv
"""
import os
import sys
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("SKRUB_DATA_DIRECTORY", "/tmp/skrub_data")
os.environ.setdefault("XDG_DATA_HOME", "/tmp/xdg_data")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cfg")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNClassifier

sys.path.insert(0, "/data/work/dream/src")
from evaluate_immrep25_pilot1k_3engines import (  # noqa: E402
    AF3_MM_CSV as IM_AF3_CSV,
    BZ_EXT,
    BZ_M27,
    BZ_M28,
    BZ_NMA,
    BZ_TAP,
    META_CSV as IM_META,
    PT2_CSV as IM_PT2_CSV,
    score_and_record,
)
from evaluate_vdjdb_test1858_3engines import AF3_1858_CSV, PT2_1858_CSV, record_eval  # noqa: E402
from m23_stage1_eval import FAR_PEPS, FE_EXT, FE_NMA, IDX_5K, auc01, evaluate_all_axes, fit_ens  # noqa: E402
from m29b_compact_check import pick_top_k_within  # noqa: E402
from m30_roadmap3_diff_compact import fit_within_diff_linear, select_compact_within_features  # noqa: E402
from m32_tabpfn_md_nonlinear import (  # noqa: E402
    DEVICE,
    FE_M27,
    FE_M28,
    FE_TAPAS,
    engineer_md_asymmetry_features,
    mcclish,
    rank_norm,
)
from m33_multiengine_joint import AF3_TR_CSV, PT2_TR_CSV, engineer_pt2_and_cross_features, select_engine_cols  # noqa: E402

ROOT = "/data/work/dream"

PT2_INV8_COLS = [
    "pt2_mean_iptm_tcrpmhc",
    "pt2_best_pae_mean_tcrpep",
    "pt2_max_gpde_tcrpmhc",
    "pt2_std_gpde_tcrpep",
    "pt2_std_cdr3_pep_min_dist",
    "pt2_min_crossing_angle",
    "pt2_max_beta_alpha_pep_asym",
    "pt2_mean_tcr_pmhc_hbonds_35a",
]

AF3_INV8_COLS = [
    "af3_mean_iptm_tcrpmhc_mean",
    "af3_mean_pae_min_tcrpep",
    "af3_mean_pdockq2_pmhc",
    "af3_mean_avgipae_pep",
    "af3_min_pep_plddt",
    "af3_min_cdr3_all_pep_confident_residue_contacts_5a",
    "af3_std_tcr_pep_centroid_dist",
    "af3_mean_tcr_pmhc_hbonds_35a",
]


def pt2_inv8_zs(df):
    return (
        rank_norm(np.nan_to_num(df["pt2_mean_iptm_tcrpmhc"].to_numpy(float)))
        + rank_norm(-np.nan_to_num(df["pt2_best_pae_mean_tcrpep"].to_numpy(float), nan=30.0))
        + rank_norm(-np.nan_to_num(df["pt2_max_gpde_tcrpmhc"].to_numpy(float), nan=10.0))
        + rank_norm(-np.nan_to_num(df["pt2_std_gpde_tcrpep"].to_numpy(float), nan=5.0))
        + rank_norm(-np.nan_to_num(df["pt2_std_cdr3_pep_min_dist"].to_numpy(float), nan=5.0))
        + rank_norm(np.nan_to_num(df["pt2_min_crossing_angle"].to_numpy(float)))
        + rank_norm(-np.nan_to_num(df["pt2_max_beta_alpha_pep_asym"].to_numpy(float)))
        + rank_norm(np.nan_to_num(df["pt2_mean_tcr_pmhc_hbonds_35a"].to_numpy(float)))
    ) / 8.0


def af3_inv8_zs(df):
    return (
        rank_norm(np.nan_to_num(df["af3_mean_iptm_tcrpmhc_mean"].to_numpy(float)))
        + rank_norm(-np.nan_to_num(df["af3_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
        + rank_norm(np.nan_to_num(df["af3_mean_pdockq2_pmhc"].to_numpy(float)))
        + rank_norm(np.nan_to_num(df["af3_mean_avgipae_pep"].to_numpy(float)))
        + rank_norm(np.nan_to_num(df["af3_min_pep_plddt"].to_numpy(float)))
        + rank_norm(np.nan_to_num(df["af3_min_cdr3_all_pep_confident_residue_contacts_5a"].to_numpy(float)))
        + rank_norm(-np.nan_to_num(df["af3_std_tcr_pep_centroid_dist"].to_numpy(float), nan=10.0))
        + rank_norm(np.nan_to_num(df["af3_mean_tcr_pmhc_hbonds_35a"].to_numpy(float)))
    ) / 8.0


def af3_4conf_hb_zs(df):
    return 0.25 * (
        rank_norm(np.nan_to_num(df["af3_mean_iptm_tcrpmhc_mean"].to_numpy(float)))
        + rank_norm(-np.nan_to_num(df["af3_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
        + rank_norm(np.nan_to_num(df["af3_mean_pdockq2_pmhc"].to_numpy(float)))
        + rank_norm(np.nan_to_num(df["af3_mean_tcr_pmhc_hbonds_35a"].to_numpy(float)))
    )


def pt2_4conf_hb_zs(df):
    return 0.25 * (
        rank_norm(np.nan_to_num(df["pt2_mean_iptm_tcrpmhc"].to_numpy(float)))
        + rank_norm(-np.nan_to_num(df["pt2_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
        + rank_norm(-np.nan_to_num(df["pt2_mean_gpde_tcrpmhc"].to_numpy(float), nan=10.0))
        + rank_norm(np.nan_to_num(df["pt2_mean_tcr_pmhc_hbonds_35a"].to_numpy(float)))
    )


def fit_boltz_lin_and_tpf(tr, te, cols, tabpfn_clf=None):
    tr_w = tr[(tr.label == 1) | (tr.neg_type == "within")].reset_index(drop=True)
    Xall = np.nan_to_num(tr[cols].to_numpy(np.float64))
    Xw = np.nan_to_num(tr_w[cols].to_numpy(np.float64))
    Xte = np.nan_to_num(te[cols].to_numpy(np.float64))
    yw = tr_w.label.to_numpy(int)
    pr, ph, prf = fit_ens(Xw, yw, Xte, seed=0)
    p_diff = fit_within_diff_linear(Xall, tr, Xte, l2=3.0, top_push_w=0.4)
    p_lin = 0.25 * pr + 0.25 * ph + 0.25 * prf + 0.25 * p_diff
    p_tpf = None
    if tabpfn_clf is not None:
        sc = StandardScaler().fit(Xw)
        tabpfn_clf.fit(sc.transform(Xw), yw)
        p_tpf = tabpfn_clf.predict_proba(sc.transform(Xte))[:, 1]
    return p_lin, p_tpf


def impute_pair(tr_df, te_df, cols):
    med = np.nanmedian(tr_df[cols].to_numpy(np.float64), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr = tr_df[cols].to_numpy(np.float64)
    Xte = te_df[cols].to_numpy(np.float64)
    for j in range(Xtr.shape[1]):
        m1 = ~np.isfinite(Xtr[:, j])
        m2 = ~np.isfinite(Xte[:, j])
        if m1.any():
            Xtr[m1, j] = med[j]
        if m2.any():
            Xte[m2, j] = med[j]
    return Xtr, Xte


def main():
    ix = pd.read_csv(IDX_5K)
    fe_ext = pd.read_csv(FE_EXT)
    fe_m27 = pd.read_csv(FE_M27)
    fe_m28 = pd.read_csv(FE_M28)
    fe_nma = pd.read_csv(FE_NMA)
    fe_tapas = pd.read_csv(FE_TAPAS)

    d = (
        ix.merge(fe_ext, on="complex_id", how="inner")
        .merge(fe_m27, on="complex_id", how="inner")
        .merge(fe_m28, on="complex_id", how="inner")
        .merge(fe_nma, on="complex_id", how="inner")
        .merge(fe_tapas, on="complex_id", how="inner")
    )
    d, md_cols = engineer_md_asymmetry_features(d)
    pt2_all = pd.concat([pd.read_csv(PT2_TR_CSV), pd.read_csv(PT2_1858_CSV)], ignore_index=True).drop_duplicates("complex_id")
    af3_all = pd.concat([pd.read_csv(AF3_TR_CSV), pd.read_csv(AF3_1858_CSV)], ignore_index=True).drop_duplicates("complex_id")
    d = d.merge(pt2_all, on="complex_id", how="inner").merge(af3_all, on="complex_id", how="inner")
    d, x_cols = engineer_pt2_and_cross_features(d, has_pt2=True, has_af3=True)

    tr = d[d.split == "train"].reset_index(drop=True)
    te = d[d.split == "test"].reset_index(drop=True)
    pep2cl_tr = dict(zip(tr.peptide, tr.pep_cluster))
    pep2cl_te = dict(zip(te.peptide, te.pep_cluster))
    print(f"Loaded FULL 3-Engine 5K cohort: train={len(tr)}, test={len(te)}", flush=True)

    # Boltz M32b feature list strictly from Train
    m28_std_cols = sorted(c for c in fe_m28.columns if c.startswith("std_"))
    m27_cols = sorted(c for c in fe_m27.columns if c != "complex_id")
    ext_clean = sorted(
        c for c in fe_ext.columns
        if c != "complex_id" and not any(k in c for k in ("conf_score", "complex_iplddt", "complex_ipde", "complex_pde"))
    )
    tapas_ens_no_max = sorted(c for c in fe_tapas.columns if c != "complex_id" and not c.startswith("tapas_max_"))
    boltz_cols = list(ext_clean)
    boltz_cols.extend(pick_top_k_within(tr, m27_cols, 6))
    boltz_cols.extend(pick_top_k_within(tr, m28_std_cols, 5))
    chosen_tap, _ = select_compact_within_features(tr, tapas_ens_no_max, k=12)
    boltz_cols.extend(chosen_tap)
    tr_w = tr[(tr.label == 1) | (tr.neg_type == "within")].reset_index(drop=True)
    tr_len = (tr_w.cdr3a.fillna("").str.len() + tr_w.cdr3b.fillna("").str.len()).to_numpy()
    md_clean = [c for c in md_cols if abs(spearmanr(np.nan_to_num(tr_w[c]), tr_len)[0]) < 0.25]
    boltz_cols.extend(pick_top_k_within(tr, md_clean, 5))
    boltz_cols = sorted(set(boltz_cols))

    af3_raw_cols = [c for c in af3_all.columns if c != "complex_id"]
    pt2_raw_cols = [c for c in pt2_all.columns if c != "complex_id"]
    af3_sel = select_engine_cols(tr, af3_raw_cols, max_k=14, max_len_r=0.25)
    pt2_sel = select_engine_cols(tr, pt2_raw_cols, max_k=14, max_len_r=0.25)
    x_sel = select_engine_cols(tr, x_cols, max_k=8, max_len_r=0.25)
    joint_3eng_cols = sorted(set(boltz_cols + pt2_sel + af3_sel + x_sel))

    # 1. 5-Fold Unseen-Cluster CV on Train
    oof_bz = np.zeros(len(tr))
    oof_pt2_r = np.zeros(len(tr))
    oof_af3_r = np.zeros(len(tr))
    oof_joint_lin = np.zeros(len(tr))
    oof_joint_tpf = np.zeros(len(tr))
    ckpt = "/data/work/dream/env/tabpfn/ckpt/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt"
    tpf_cv = TabPFNClassifier(model_path=ckpt, device=DEVICE, n_estimators=1)

    for fold in sorted(tr.cv_fold.unique()):
        print(f"  [CV fold {fold}] fitting Boltz, PT2_R25, AF3_R25, EarlyJoint...", flush=True)
        vm = (tr.cv_fold == fold).to_numpy()
        ftr, fva = tr.loc[~vm].reset_index(drop=True), tr.loc[vm].reset_index(drop=True)
        oof_bz[vm], _ = fit_boltz_lin_and_tpf(ftr, fva, boltz_cols, None)
        Xp_tr, Xp_va = impute_pair(ftr, fva, PT2_INV8_COLS)
        oof_pt2_r[vm] = fit_within_diff_linear(Xp_tr, ftr, Xp_va, l2=25.0, top_push_w=0.4)
        Xa_tr, Xa_va = impute_pair(ftr, fva, AF3_INV8_COLS)
        oof_af3_r[vm] = fit_within_diff_linear(Xa_tr, ftr, Xa_va, l2=25.0, top_push_w=0.4)
        # Early joint
        Xj_tr, Xj_va = impute_pair(ftr, fva, joint_3eng_cols)
        ftr_w = ftr[(ftr.label == 1) | (ftr.neg_type == "within")].reset_index(drop=True)
        Xj_tr_w, _ = impute_pair(ftr_w, fva, joint_3eng_cols)
        fy_w = ftr_w.label.to_numpy(int)
        pr, ph, prf = fit_ens(Xj_tr_w, fy_w, Xj_va, seed=0)
        pdiff = fit_within_diff_linear(Xj_tr, ftr, Xj_va, l2=5.0, top_push_w=0.4)
        oof_joint_lin[vm] = 0.25 * pr + 0.25 * ph + 0.25 * prf + 0.25 * pdiff
        fsc = StandardScaler().fit(Xj_tr_w)
        tpf_cv.fit(fsc.transform(Xj_tr_w), fy_w)
        oof_joint_tpf[vm] = tpf_cv.predict_proba(fsc.transform(Xj_va))[:, 1]

    pt2_zs_tr = pt2_inv8_zs(tr)
    af3_zs_tr = af3_inv8_zs(tr)
    af3_4hb_tr = af3_4conf_hb_zs(tr)
    pt2_4hb_tr = pt2_4conf_hb_zs(tr)

    print("\n=== [1] Full 5-Fold Unseen-Cluster CV (n=3,139) ===", flush=True)
    cv_items = [
        ("Boltz2_M32b_OOF", oof_bz),
        ("PT2_Inv8_ZS_Train", pt2_zs_tr),
        ("PT2_Inv8_Ridge25_OOF", oof_pt2_r),
        ("AF3_Inv8_ZS_Train", af3_zs_tr),
        ("AF3_4ConfHb_ZS_Train", af3_4hb_tr),
        ("AF3_Inv8_Ridge25_OOF", oof_af3_r),
        ("EarlyJoint_3Engine_Lin_OOF", oof_joint_lin),
        ("EarlyJoint_3Engine_Blend_OOF", 0.5 * rank_norm(oof_joint_lin) + 0.5 * rank_norm(oof_joint_tpf)),
        ("LateFuse_BoltzOOF_AF3Hb_PT2Hb", (rank_norm(oof_bz) + rank_norm(af3_4hb_tr) + rank_norm(pt2_4hb_tr)) / 3.0),
        ("LateFuse_BoltzOOF_AF3Inv8_PT2Inv8", (rank_norm(oof_bz) + rank_norm(af3_zs_tr) + rank_norm(pt2_zs_tr)) / 3.0),
        ("LateFuse_BoltzOOF_AF3R25_PT2R25", (rank_norm(oof_bz) + rank_norm(oof_af3_r) + rank_norm(oof_pt2_r)) / 3.0),
    ]
    cv_map = {}
    for nm, sc in cv_items:
        r = evaluate_all_axes(nm, tr, sc, pep2cl_tr)[0]
        mc = mcclish(r["macro_auc01_8cl"])
        cv_map[nm] = (r["macro_auroc_8cl"], mc)
        print(f"  {nm:36s}: 8cl={r['macro_auroc_8cl']:.3f} | mc={mc:.3f} | within={r['auroc_within']:.3f} | gap={r['shortcut_gap']:.3f}", flush=True)

    # 2. Full Train -> Held-Out Unseen Test (n=1,857)
    tpf_full = TabPFNClassifier(model_path=ckpt, device=DEVICE, n_estimators=8)
    te_bz_lin, te_bz_tpf = fit_boltz_lin_and_tpf(tr, te, boltz_cols, tpf_full)
    Xp_tr, Xp_te = impute_pair(tr, te, PT2_INV8_COLS)
    te_pt2_r = fit_within_diff_linear(Xp_tr, tr, Xp_te, l2=25.0, top_push_w=0.4)
    Xa_tr, Xa_te = impute_pair(tr, te, AF3_INV8_COLS)
    te_af3_r = fit_within_diff_linear(Xa_tr, tr, Xa_te, l2=25.0, top_push_w=0.4)

    Xj_tr, Xj_te = impute_pair(tr, te, joint_3eng_cols)
    Xj_tr_w, _ = impute_pair(tr_w, te, joint_3eng_cols)
    yw = tr_w.label.to_numpy(int)
    pr, ph, prf = fit_ens(Xj_tr_w, yw, Xj_te, seed=0)
    pdiff = fit_within_diff_linear(Xj_tr, tr, Xj_te, l2=5.0, top_push_w=0.4)
    te_joint_lin = 0.25 * pr + 0.25 * ph + 0.25 * prf + 0.25 * pdiff
    scj = StandardScaler().fit(Xj_tr_w)
    tpf_full.fit(scj.transform(Xj_tr_w), yw)
    te_joint_tpf = tpf_full.predict_proba(scj.transform(Xj_te))[:, 1]
    te_joint_blend = 0.5 * rank_norm(te_joint_lin) + 0.5 * rank_norm(te_joint_tpf)

    r_bz = rank_norm(te_bz_lin)
    r_bz_b = 0.5 * rank_norm(te_bz_lin) + 0.5 * rank_norm(te_bz_tpf)
    r_p8 = rank_norm(pt2_inv8_zs(te))
    r_p4 = rank_norm(pt2_4conf_hb_zs(te))
    r_pr = rank_norm(te_pt2_r)
    r_a8 = rank_norm(af3_inv8_zs(te))
    r_a4 = rank_norm(af3_4conf_hb_zs(te))
    r_ar = rank_norm(te_af3_r)

    rows = []
    candidates = [
        ("Boltz2_M32b_Lin", r_bz),
        ("Boltz2_M32b_Blend50", r_bz_b),
        ("PT2_Inv8_ZeroShot", r_p8),
        ("PT2_Inv8_Ridge25", r_pr),
        ("AF3_4ConfHb_ZeroShot", r_a4),
        ("AF3_Inv8_ZeroShot", r_a8),
        ("AF3_Inv8_Ridge25", r_ar),
        ("EarlyJoint_3Engine_Lin", te_joint_lin),
        ("EarlyJoint_3Engine_Blend50", te_joint_blend),
        ("LateFuse_3Engine_BoltzLin_AF3Hb_PT2Hb", (r_bz + r_a4 + r_p4) / 3.0),
        ("LateFuse_3Engine_BoltzLin_AF3Inv8_PT2Inv8", (r_bz + r_a8 + r_p8) / 3.0),
        ("LateFuse_3Engine_BoltzLin_AF3R25_PT2R25", (r_bz + r_ar + r_pr) / 3.0),
        ("LateFuse_Hybrid_BoltzLin_EarlyJoint_PT2Hb_AF3Hb", 0.25 * r_bz + 0.25 * rank_norm(te_joint_blend) + 0.25 * r_a4 + 0.25 * r_p4),
    ]
    for nm, sc in candidates:
        record_eval(rows, nm, te, pep2cl_te, sc)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(f"{ROOT}/results/M35_final_3engine_vdjdb_summary.csv", index=False)
    cols_show = [
        "model", "macro_auroc_14p", "macro_auroc_8cl", "macro_auc01_8cl",
        "mc_auc01_8cl", "macro_auroc_6far", "mc_auc01_6far", "auroc_within", "shortcut_gap",
    ]
    print("\n=== [2] Full 3-Engine M35 Evaluation on Unseen Test (n=1,857) ===", flush=True)
    print(res_df[cols_show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Per-peptide table for best production stack vs Boltz2_M32b
    best_sc = (r_bz + r_a4 + r_p4) / 3.0
    hyb_sc = 0.25 * r_bz + 0.25 * rank_norm(te_joint_blend) + 0.25 * r_a4 + 0.25 * r_p4
    te["s_bz"] = r_bz
    te["s_3w"] = best_sc
    te["s_hyb"] = hyb_sc
    prows = []
    for pep, g in sorted(te.groupby("peptide")):
        y = g.label.to_numpy(int)
        prows.append({
            "peptide": pep, "hla": g.hla.iloc[0], "far": "*" if pep in FAR_PEPS else "",
            "boltz_m32b": roc_auc_score(y, g["s_bz"]),
            "latefuse_3way": roc_auc_score(y, g["s_3w"]),
            "hybrid_3way": roc_auc_score(y, g["s_hyb"]),
            "mc_auc01_3way": mcclish(auc01(y, g["s_3w"].to_numpy())),
        })
    pdf = pd.DataFrame(prows)
    pdf.to_csv(f"{ROOT}/results/M35_final_3engine_per_peptide.csv", index=False)

    # 3. Cross-cohort zero-shot transfer to IMMREP25 (n=1,000) using Train-fit Ridge25 + Boltz_Lin
    im_df = pd.read_csv(IM_META).reset_index(drop=True)
    im_bz_in = (
        im_df[["pair_id"]].rename(columns={"pair_id": "complex_id"})
        .merge(pd.read_csv(BZ_EXT), on="complex_id", how="left")
        .merge(pd.read_csv(BZ_M27), on="complex_id", how="left")
        .merge(pd.read_csv(BZ_M28), on="complex_id", how="left")
        .merge(pd.read_csv(BZ_NMA), on="complex_id", how="left")
        .merge(pd.read_csv(BZ_TAP), on="complex_id", how="left")
    )
    im_bz_in, _ = engineer_md_asymmetry_features(im_bz_in)
    im_pt2 = pd.read_csv(IM_PT2_CSV)
    id_p = "pair_id" if "pair_id" in im_pt2.columns else "complex_id"
    im_pt2 = im_df[["pair_id"]].merge(im_pt2, left_on="pair_id", right_on=id_p, how="left")
    im_af3 = pd.read_csv(IM_AF3_CSV)
    id_a = "pair_id" if "pair_id" in im_af3.columns else "complex_id"
    im_af3 = im_df[["pair_id"]].merge(im_af3, left_on="pair_id", right_on=id_a, how="left")

    im_bz_lin, _ = fit_boltz_lin_and_tpf(tr, im_bz_in, boltz_cols, None)
    _, Xp_im = impute_pair(tr, im_pt2, PT2_INV8_COLS)
    im_pt2_r = fit_within_diff_linear(Xp_tr, tr, Xp_im, l2=25.0, top_push_w=0.4)
    _, Xa_im = impute_pair(tr, im_af3, AF3_INV8_COLS)
    im_af3_r = fit_within_diff_linear(Xa_tr, tr, Xa_im, l2=25.0, top_push_w=0.4)

    im_rows = []
    score_and_record(im_rows, "VDJdbTransfer_PT2_Ridge25", im_df, im_pt2_r)
    score_and_record(im_rows, "VDJdbTransfer_AF3_Ridge25", im_df, im_af3_r)
    score_and_record(im_rows, "VDJdbTransfer_LateFuse_3Eng_Ridge25", im_df, (rank_norm(im_bz_lin) + rank_norm(im_pt2_r) + rank_norm(im_af3_r)) / 3.0)
    score_and_record(im_rows, "VDJdbTransfer_LateFuse_BoltzLin_PT2ZS_AF3ZS", im_df, (rank_norm(im_bz_lin) + rank_norm(pt2_inv8_zs(im_pt2)) + rank_norm(af3_inv8_zs(im_af3))) / 3.0)
    im_res = pd.DataFrame(im_rows)
    im_res.to_csv(f"{ROOT}/results/M35_immrep25_transfer.csv", index=False)
    print("\n=== [3] Cross-Cohort VDJdb Train (3,139) -> IMMREP25 (1,000) Transfer ===", flush=True)
    print(im_res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()

