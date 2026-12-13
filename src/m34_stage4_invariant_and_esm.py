"""
M34 (Stage 4A & 4B) -- Domain-Invariant Multi-Engine Consensus & Gated ESM-2 TCR16 Ablation:
  Tests:
    1. Boltz-2 M32b_PlusMD5 (LinearRank, strictly trained on 3,139 train)
    2. Boltz-2 M32b_PlusESM_TCR16 (LinearRank, strictly fit inside train / CV fold)
    3. Protenix-v2 Domain-Invariant 8d biophysical priors (Zero-Shot & L2-heavy WithinDiff Ridge):
         - pt2_mean_iptm_tcrpmhc (+), -pt2_best_pae_mean_tcrpep (-), -pt2_max_gpde_tcrpmhc (-),
           -pt2_std_gpde_tcrpep (-), -pt2_std_cdr3_pep_min_dist (-), pt2_min_crossing_angle (+),
           -pt2_max_beta_alpha_pep_asym (-), pt2_mean_tcr_pmhc_hbonds_35a (+)
    4. AF3+MMseqs2 ZeroShot_4Conf_Hbond
    5. Cross-Engine Fusion Operators (Arithmetic Rank, Geometric/Harmonic Veto Consensus, Agreement Bonus)
    6. Gated ESM-2 TCR16 ablation stacked with PT2 + AF3 (must improve/hold _residLen & 6-Far).
"""
import json
import os
import sys
import warnings

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("SKRUB_DATA_DIRECTORY", "/tmp/skrub_data")
os.environ.setdefault("XDG_DATA_HOME", "/tmp/xdg_data")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cfg")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

sys.path.insert(0, "/data/work/dream/src")
from evaluate_vdjdb_test1858_3engines import AF3_1858_CSV, PT2_1858_CSV, record_eval  # noqa: E402
from m23_stage1_eval import FE_EXT, FE_NMA, IDX_5K, evaluate_all_axes, fit_ens  # noqa: E402
from m29b_compact_check import pick_top_k_within  # noqa: E402
from m30_roadmap3_diff_compact import fit_within_diff_linear, select_compact_within_features  # noqa: E402
from m32_tabpfn_md_nonlinear import (  # noqa: E402
    FE_M27,
    FE_M28,
    FE_TAPAS,
    engineer_md_asymmetry_features,
    rank_norm,
)

ROOT = "/data/work/dream"
PT2_TR_CSV = f"{ROOT}/immrep25/results/vdjdb_pt2_train3139_features.csv"
EMB_DIR = f"{ROOT}/data/processed/emb_esm2_t33_650M_UR50D"


def compute_boltz_lin(tr, te, cols, add_esm_tcr16=False, emb_arr=None, emb_idx=None):
    tr_w = tr[(tr.label == 1) | (tr.neg_type == "within")].reset_index(drop=True)
    Xall = np.nan_to_num(tr[cols].to_numpy(np.float64))
    Xw = np.nan_to_num(tr_w[cols].to_numpy(np.float64))
    Xte = np.nan_to_num(te[cols].to_numpy(np.float64))
    yw = tr_w.label.to_numpy(int)

    if add_esm_tcr16:
        ex_all, ex_w, ex_te = [], [], []
        for col in ("cdr3a", "cdr3b"):
            e_all = emb_arr[tr[col].map(emb_idx).to_numpy(int)].astype(np.float64)
            e_w = emb_arr[tr_w[col].map(emb_idx).to_numpy(int)].astype(np.float64)
            e_te = emb_arr[te[col].map(emb_idx).to_numpy(int)].astype(np.float64)
            uniq = tr[col].drop_duplicates().map(emb_idx).to_numpy(int)
            pca = PCA(n_components=8, random_state=42).fit(emb_arr[uniq].astype(np.float64))
            ex_all.append(pca.transform(e_all))
            ex_w.append(pca.transform(e_w))
            ex_te.append(pca.transform(e_te))
        Xall = np.hstack([Xall] + ex_all)
        Xw = np.hstack([Xw] + ex_w)
        Xte = np.hstack([Xte] + ex_te)

    pr, ph, prf = fit_ens(Xw, yw, Xte, seed=0)
    p_diff = fit_within_diff_linear(Xall, tr, Xte, l2=3.0, top_push_w=0.4)
    return 0.25 * pr + 0.25 * ph + 0.25 * prf + 0.25 * p_diff


def compute_pt2_inv8_scores(df):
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
    d = d.merge(pt2_all, on="complex_id", how="inner")

    af3_te = pd.read_csv(AF3_1858_CSV)

    tr = d[d.split == "train"].reset_index(drop=True)
    te = d[d.split == "test"].reset_index(drop=True)
    te_af3 = te[["complex_id"]].merge(af3_te, on="complex_id", how="left")
    pep2cl = dict(zip(te.peptide, te.pep_cluster))

    # Boltz M32b feature selection strictly inside Train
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

    with open(f"{EMB_DIR}/index.json") as fh:
        emb_idx = json.load(fh)
    emb_arr = np.load(f"{EMB_DIR}/emb.npy", mmap_mode="r")

    # 1. Check CV on Train (3,139) for Boltz2 OOF + PT2_Inv8 + L2-Ridge PT2
    oof_bz = np.zeros(len(tr))
    oof_bz_esm = np.zeros(len(tr))
    oof_pt2_ridge = np.zeros(len(tr))
    pt2_inv8_cols = [
        "pt2_mean_iptm_tcrpmhc", "pt2_best_pae_mean_tcrpep", "pt2_max_gpde_tcrpmhc",
        "pt2_std_gpde_tcrpep", "pt2_std_cdr3_pep_min_dist", "pt2_min_crossing_angle",
        "pt2_max_beta_alpha_pep_asym", "pt2_mean_tcr_pmhc_hbonds_35a",
    ]
    for fold in sorted(tr.cv_fold.unique()):
        vm = (tr.cv_fold == fold).to_numpy()
        ftr, fva = tr.loc[~vm].reset_index(drop=True), tr.loc[vm].reset_index(drop=True)
        oof_bz[vm] = compute_boltz_lin(ftr, fva, boltz_cols, add_esm_tcr16=False)
        oof_bz_esm[vm] = compute_boltz_lin(ftr, fva, boltz_cols, add_esm_tcr16=True, emb_arr=emb_arr, emb_idx=emb_idx)
        Xtr_p = np.nan_to_num(ftr[pt2_inv8_cols].to_numpy(np.float64))
        Xva_p = np.nan_to_num(fva[pt2_inv8_cols].to_numpy(np.float64))
        oof_pt2_ridge[vm] = fit_within_diff_linear(Xtr_p, ftr, Xva_p, l2=25.0, top_push_w=0.4)

    pt2_inv8_tr = compute_pt2_inv8_scores(tr)
    pep2cl_tr = dict(zip(tr.peptide, tr.pep_cluster))
    print("=== Strictly Train 5-Fold Unseen-Cluster CV (n=3,139) ===")
    for nm, sc in [
        ("Boltz2_M32b_OOF", oof_bz),
        ("Boltz2_M32b_ESM16_OOF", oof_bz_esm),
        ("PT2_Inv8_ZeroShot_Train", pt2_inv8_tr),
        ("PT2_Inv8_HeavyL2_Ridge_OOF", oof_pt2_ridge),
        ("STACK_BoltzOOF_Plus_PT2_Inv8", 0.5 * rank_norm(oof_bz) + 0.5 * rank_norm(pt2_inv8_tr)),
        ("STACK_BoltzOOF_Plus_PT2_HeavyL2", 0.5 * rank_norm(oof_bz) + 0.5 * rank_norm(oof_pt2_ridge)),
        ("STACK_BoltzESM16_Plus_PT2_Inv8", 0.5 * rank_norm(oof_bz_esm) + 0.5 * rank_norm(pt2_inv8_tr)),
    ]:
        r = evaluate_all_axes(nm, tr, sc, pep2cl_tr)[0]
        print(f"  {nm:36s}: 8cl={r['macro_auroc_8cl']:.3f} | auc01={r['macro_auc01_8cl']:.3f} | within={r['auroc_within']:.3f} | gap={r['shortcut_gap']:.3f}", flush=True)

    # 2. Full Train -> Held-Out Unseen Test (n=1,857)
    te_bz = compute_boltz_lin(tr, te, boltz_cols, add_esm_tcr16=False)
    te_bz_esm = compute_boltz_lin(tr, te, boltz_cols, add_esm_tcr16=True, emb_arr=emb_arr, emb_idx=emb_idx)
    te_pt2_ridge = fit_within_diff_linear(
        np.nan_to_num(tr[pt2_inv8_cols].to_numpy(np.float64)),
        tr,
        np.nan_to_num(te[pt2_inv8_cols].to_numpy(np.float64)),
        l2=25.0,
        top_push_w=0.4,
    )
    te_pt2_inv8 = compute_pt2_inv8_scores(te)
    te_pt2_4conf_hb = 0.25 * (
        rank_norm(np.nan_to_num(te["pt2_mean_iptm_tcrpmhc"].to_numpy(float)))
        + rank_norm(-np.nan_to_num(te["pt2_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
        + rank_norm(-np.nan_to_num(te["pt2_mean_gpde_tcrpmhc"].to_numpy(float), nan=10.0))
        + rank_norm(np.nan_to_num(te["pt2_mean_tcr_pmhc_hbonds_35a"].to_numpy(float)))
    )
    te_af3_4conf_hb = 0.25 * (
        rank_norm(np.nan_to_num(te_af3["af3_mean_iptm_tcrpmhc_mean"].to_numpy(float)))
        + rank_norm(-np.nan_to_num(te_af3["af3_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
        + rank_norm(np.nan_to_num(te_af3["af3_mean_pdockq2_pmhc"].to_numpy(float)))
        + rank_norm(np.nan_to_num(te_af3["af3_mean_tcr_pmhc_hbonds_35a"].to_numpy(float)))
    )

    r_bz = rank_norm(te_bz)
    r_bz_esm = rank_norm(te_bz_esm)
    r_p8 = rank_norm(te_pt2_inv8)
    r_pr = rank_norm(te_pt2_ridge)
    r_p4 = rank_norm(te_pt2_4conf_hb)
    r_af = rank_norm(te_af3_4conf_hb)

    eps = 0.02
    harm_3 = 3.0 / (1.0 / (r_bz + eps) + 1.0 / (r_af + eps) + 1.0 / (r_p8 + eps))
    geom_3 = np.power((r_bz + eps) * (r_af + eps) * (r_p8 + eps), 1.0 / 3.0)
    veto_3 = 0.7 * ((r_bz + r_af + r_p8) / 3.0) + 0.3 * np.minimum(r_bz, np.minimum(r_af, r_p8))

    rows = []
    for nm, sc in [
        ("Boltz2_M32b_Lin", r_bz),
        ("Boltz2_M32b_ESM16_Lin", r_bz_esm),
        ("PT2_Inv8_ZeroShot", r_p8),
        ("PT2_Inv8_HeavyL2_Ridge", r_pr),
        ("STACK_2Way_Boltz_PT2_Inv8", 0.5 * r_bz + 0.5 * r_p8),
        ("STACK_2Way_Boltz_PT2_HeavyL2", 0.5 * r_bz + 0.5 * r_pr),
        ("STACK_3Way_Arith_Boltz_AF3_PT2Hb", (r_bz + r_af + r_p4) / 3.0),
        ("STACK_3Way_Arith_Boltz_AF3_PT2Inv8", (r_bz + r_af + r_p8) / 3.0),
        ("STACK_3Way_HarmonicVeto_Boltz_AF3_PT2Inv8", harm_3),
        ("STACK_3Way_Geom_Boltz_AF3_PT2Inv8", geom_3),
        ("STACK_3Way_ArithPlusMinVeto_PT2Inv8", veto_3),
        ("STACK_3Way_BoltzESM16_AF3_PT2Inv8", (r_bz_esm + r_af + r_p8) / 3.0),
    ]:
        record_eval(rows, nm, te, pep2cl, sc)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(f"{ROOT}/results/M34_stage4_invariant_and_esm.csv", index=False)
    cols_show = [
        "model", "macro_auroc_14p", "macro_auroc_8cl", "macro_auc01_8cl",
        "mc_auc01_8cl", "macro_auroc_6far", "mc_auc01_6far", "auroc_within", "shortcut_gap",
    ]
    print("\n=== M34 Stage 4 Held-Out Unseen Test (n=1,857) ===")
    print(res_df[cols_show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()

