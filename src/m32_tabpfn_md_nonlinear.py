"""
M32 -- Nonlinear Tabular & Biophysical Extension on 5K VDJdb Cohort (RTX 4090):
  1. Model-head comparison on clean M31 (126d):
       - M31 baseline linear/rank ensemble (exact reference)
       - TabPFN V2 (exact TAPAS classifier family, fit strictly on within-HLA train subset)
       - LightGBM / XGBoost / CatBoost (shallow regularized trees on within-HLA train)
       - PyTorch GPU Shallow Rank-MLP (nonlinear interaction with within-HLA difference TopPush loss)
       - Hybrid blends: M31_WithinDiff + TabPFN / GBDT / Rank-MLP
  2. Unused 5K Physics/Dynamics + 6BJ3-MD-inspired alpha/beta hinge asymmetry:
       - Merge nma_features_5k.csv (49d), full shear_catchbond_5k.csv (mean + std catch anisotropy),
         physics_energy_5k.csv, extra_3d_features_5k.csv, tapas_iface_features_5k.csv
       - Add alpha-peel vs beta-hinge asymmetry ratios observed in our 6BJ3 10 ns SMD
       - Audit whether train-only ESM-2 PCA helps or harms 6-Far / _residLen.

All feature selection, scaling, and PCA are performed strictly inside train / CV fold.
Writes:
  - results/M32_nonlinear_summary.csv
  - results/M32_md_feature_univariate.csv
"""
import os
import sys
import time
import warnings

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("SKRUB_DATA_DIRECTORY", "/tmp/skrub_data")
os.environ.setdefault("XDG_DATA_HOME", "/tmp/xdg_data")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cfg")
os.environ.setdefault("XDG_CACHE_HOME", "/data/work/dream/env/tabpfn/ckpt")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import rankdata, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
from xgboost import XGBClassifier

sys.path.insert(0, "/data/work/dream/src")
from common import RESULTS  # noqa: E402
from m23_stage1_eval import (  # noqa: E402
    FE_EXT,
    FE_NMA,
    IDX_5K,
    evaluate_all_axes,
    fit_ens,
    macro_metrics,
    residualize_within_peptide,
)
from m29b_compact_check import pick_top_k_within  # noqa: E402
from m30_roadmap3_diff_compact import fit_within_diff_linear, select_compact_within_features  # noqa: E402

FE_M27 = "/data/work/dream/data/processed/physics_energy_5k.csv"
FE_M28 = "/data/work/dream/data/processed/shear_catchbond_5k.csv"
FE_TAPAS = "/data/work/dream/data/processed/tapas_iface_features_5k.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def mcclish(raw):
    return 0.5 + (raw - 0.05) / 1.9


def engineer_md_asymmetry_features(d: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Create 6BJ3 MD-inspired alpha-peel vs beta-hinge asymmetry, V-C hinge stiffening,
    and catch-bond mechanical retention features from existing 5K tables.
    """
    added = {}
    added["md_c3b_minus_c3a_min_contacts_5a"] = (
        d["tapas_min_cdr3b_pep_residue_contacts_5a"] - d["tapas_min_cdr3a_pep_residue_contacts_5a"]
    )
    added["md_c3b_minus_c3a_mean_contacts_5a"] = (
        d["tapas_mean_cdr3b_pep_residue_contacts_5a"] - d["tapas_mean_cdr3a_pep_residue_contacts_5a"]
    )
    added["md_c3b_frac_of_c3_contacts"] = (
        d["tapas_mean_cdr3b_pep_residue_contacts_5a"]
        / (d["tapas_mean_cdr3_all_pep_residue_contacts_5a"] + 1.0)
    )
    added["md_c3a_minus_c3b_mindist"] = (
        d["tapas_mean_cdr3a_pep_min_dist"] - d["tapas_mean_cdr3b_pep_min_dist"]
    )
    added["md_ens_retention_contacts"] = (
        d["tapas_min_cdr3_all_pep_residue_contacts_5a"]
        / (d["tapas_max_cdr3_all_pep_residue_contacts_5a"] + 1.0)
    )
    added["md_angle_x_conf_contacts"] = (
        (d["tapas_min_tcr_over_peptide_angle_proxy"] / 180.0)
        * d["tapas_min_cdr3_all_pep_confident_residue_contacts_5a"]
    )
    added["md_angle_x_min_contacts"] = (
        (d["tapas_min_tcr_over_peptide_angle_proxy"] / 180.0)
        * d["tapas_min_cdr3_all_pep_residue_contacts_5a"]
    )
    added["md_catch_aniso_x_nma_stiff"] = (
        d["mean_catch_anisotropy_surv"] * (-d["mean_nma_rel_dmsf_iface_mean"])
    )
    added["md_hinge_to_peel_ratio"] = (
        d["mean_shear_f_rupt50_max"] / (np.abs(d["mean_fwd_peel_lift"]) + 0.1)
    )
    added["md_c3b_minus_c3a_conf_contacts_5a"] = (
        d["tapas_min_cdr3b_pep_confident_residue_contacts_5a"]
        - d["tapas_min_cdr3a_pep_confident_residue_contacts_5a"]
    )
    add_df = pd.DataFrame(added, index=d.index)
    return pd.concat([d, add_df], axis=1), sorted(added.keys())


def fit_rank_mlp_gpu(Xtr, tr_df, Xte, hidden=48, l2=1e-2, epochs=260, lr=3e-3, seed=0):
    """Shallow residual Rank-MLP trained strictly on within-HLA pos vs within-HLA neg pairs."""
    torch.manual_seed(seed)
    sc = StandardScaler().fit(Xtr)
    A = torch.tensor(sc.transform(Xtr), dtype=torch.float32, device=DEVICE)
    B = torch.tensor(sc.transform(Xte), dtype=torch.float32, device=DEVICE)

    y = tr_df.label.to_numpy()
    nt = tr_df.neg_type.to_numpy()
    groups = []
    for _, g in tr_df.groupby("peptide"):
        idx = g.index.to_numpy()
        p_idx = idx[y[idx] == 1]
        w_idx = idx[(y[idx] == 0) & (nt[idx] == "within")]
        if len(p_idx) and len(w_idx):
            groups.append((
                torch.tensor(p_idx, dtype=torch.long, device=DEVICE),
                torch.tensor(w_idx, dtype=torch.long, device=DEVICE),
            ))

    d_in = Xtr.shape[1]
    lin = nn.Linear(d_in, 1).to(DEVICE)
    mlp = nn.Sequential(
        nn.Linear(d_in, hidden),
        nn.SiLU(),
        nn.Dropout(0.35),
        nn.Linear(hidden, 1),
    ).to(DEVICE)
    # Initialize small residual MLP scale so linear + interaction complement each other
    with torch.no_grad():
        mlp[-1].weight.mul_(0.2)
    opt = torch.optim.AdamW(
        [{"params": lin.parameters(), "weight_decay": l2 * 4.0},
         {"params": mlp.parameters(), "weight_decay": l2 * 10.0}],
        lr=lr,
    )

    tau = 2.5
    for _ in range(epochs):
        opt.zero_grad()
        s = (lin(A) + 0.5 * mlp(A)).squeeze(-1)
        losses = []
        for p_idx, w_idx in groups:
            sp, sn = s[p_idx], s[w_idx]
            pair = torch.nn.functional.softplus(-(sp[:, None] - sn[None, :])).mean()
            hard_neg = torch.logsumexp(tau * sn, dim=0) / tau - np.log(len(w_idx)) / tau
            top = torch.nn.functional.softplus(-(sp - hard_neg)).mean()
            losses.append(0.6 * pair + 0.4 * top)
        loss = torch.stack(losses).mean()
        loss.backward()
        opt.step()

    mlp.eval()
    with torch.no_grad():
        out = torch.sigmoid((lin(B) + 0.5 * mlp(B)).squeeze(-1)).cpu().numpy()
    return out


def rank_norm(x):
    return rankdata(x, method="average") / (len(x) + 1.0)


def fit_model_head(tr_df, te_df, cols, head_name, cached_tabpfn=None):
    tr_w = tr_df[(tr_df.label == 1) | (tr_df.neg_type == "within")].reset_index(drop=True)
    Xtr_all = np.nan_to_num(tr_df[cols].to_numpy(np.float64))
    Xtr_w = np.nan_to_num(tr_w[cols].to_numpy(np.float64))
    ytr_w = tr_w.label.to_numpy(int)
    Xte = np.nan_to_num(te_df[cols].to_numpy(np.float64))

    sc = StandardScaler().fit(Xtr_w)
    Xw_s = sc.transform(Xtr_w)
    Xte_s = sc.transform(Xte)

    if head_name == "M31_LinearRank":
        pr, ph, prf = fit_ens(Xtr_w, ytr_w, Xte, seed=0)
        pdiff = fit_within_diff_linear(Xtr_all, tr_df, Xte, l2=3.0, top_push_w=0.4)
        return 0.25 * pr + 0.25 * ph + 0.25 * prf + 0.25 * pdiff

    if head_name == "WithinDiff_LinearOnly":
        return fit_within_diff_linear(Xtr_all, tr_df, Xte, l2=3.0, top_push_w=0.4)

    if head_name == "TabPFN_V2":
        clf = cached_tabpfn
        # TabPFN handles up to ~500 features cleanly; pass scaled numpy
        clf.fit(Xw_s, ytr_w)
        return clf.predict_proba(Xte_s)[:, 1]

    if head_name == "LightGBM_Within":
        clf = LGBMClassifier(
            n_estimators=250, learning_rate=0.03, max_depth=3, num_leaves=7,
            min_child_samples=25, subsample=0.8, colsample_bytree=0.7,
            reg_lambda=5.0, random_state=42, verbose=-1, n_jobs=8,
        )
        clf.fit(Xw_s, ytr_w)
        return clf.predict_proba(Xte_s)[:, 1]

    if head_name == "XGBoost_Within":
        clf = XGBClassifier(
            n_estimators=250, learning_rate=0.03, max_depth=3,
            min_child_weight=15, subsample=0.8, colsample_bytree=0.7,
            reg_lambda=5.0, eval_metric="logloss", random_state=42, n_jobs=8,
        )
        clf.fit(Xw_s, ytr_w)
        return clf.predict_proba(Xte_s)[:, 1]

    if head_name == "CatBoost_Within":
        clf = CatBoostClassifier(
            iterations=350, learning_rate=0.03, depth=4, l2_leaf_reg=8.0,
            random_seed=42, verbose=0, thread_count=8,
        )
        clf.fit(Xw_s, ytr_w)
        return clf.predict_proba(Xte_s)[:, 1]

    if head_name == "RankMLP_GPU":
        p0 = fit_rank_mlp_gpu(Xtr_all, tr_df, Xte, seed=0)
        p1 = fit_rank_mlp_gpu(Xtr_all, tr_df, Xte, seed=1)
        return 0.5 * (p0 + p1)

    if head_name == "Blend_Diff_TabPFN_RankMLP":
        p_diff = fit_within_diff_linear(Xtr_all, tr_df, Xte, l2=3.0, top_push_w=0.4)
        cached_tabpfn.fit(Xw_s, ytr_w)
        p_tpf = cached_tabpfn.predict_proba(Xte_s)[:, 1]
        p_mlp = 0.5 * (
            fit_rank_mlp_gpu(Xtr_all, tr_df, Xte, seed=0)
            + fit_rank_mlp_gpu(Xtr_all, tr_df, Xte, seed=1)
        )
        return 0.4 * rank_norm(p_diff) + 0.35 * rank_norm(p_tpf) + 0.25 * rank_norm(p_mlp)

    if head_name == "Blend_All_M31_TabPFN_LGBM":
        pr, ph, prf = fit_ens(Xtr_w, ytr_w, Xte, seed=0)
        p_m31 = 0.25 * pr + 0.25 * ph + 0.25 * prf + 0.25 * fit_within_diff_linear(Xtr_all, tr_df, Xte, l2=3.0, top_push_w=0.4)
        cached_tabpfn.fit(Xw_s, ytr_w)
        p_tpf = cached_tabpfn.predict_proba(Xte_s)[:, 1]
        lgb = LGBMClassifier(
            n_estimators=250, learning_rate=0.03, max_depth=3, num_leaves=7,
            min_child_samples=25, subsample=0.8, colsample_bytree=0.7,
            reg_lambda=5.0, random_state=42, verbose=-1, n_jobs=8,
        ).fit(Xw_s, ytr_w)
        p_lgb = lgb.predict_proba(Xte_s)[:, 1]
        return 0.5 * rank_norm(p_m31) + 0.3 * rank_norm(p_tpf) + 0.2 * rank_norm(p_lgb)

    raise ValueError(head_name)


def main():
    t0 = time.time()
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
    print(f"Merged 5K cohort: {len(d)} rows, device={DEVICE}, engineered MD cols={len(md_cols)}")

    tr = d[d.split == "train"].reset_index(drop=True)
    te = d[d.split == "test"].reset_index(drop=True)
    pep2cl = te.drop_duplicates("peptide").set_index("peptide")["pep_cluster"].to_dict()

    # Train-only univariate audit on NMA, Shear-mean, and new MD-asymmetry features
    tr_w = tr[(tr.label == 1) | (tr.neg_type == "within")].reset_index(drop=True)
    tr_len = (tr_w.cdr3a.fillna("").str.len() + tr_w.cdr3b.fillna("").str.len()).to_numpy()
    nma_cols = sorted(c for c in fe_nma.columns if c not in ("complex_id", "nma_n_models"))
    m28_all_cols = sorted(c for c in fe_m28.columns if c != "complex_id")
    m28_std_cols = sorted(c for c in fe_m28.columns if c.startswith("std_"))
    m27_cols = sorted(c for c in fe_m27.columns if c != "complex_id")
    ext_clean = sorted(
        c for c in fe_ext.columns
        if c != "complex_id" and not any(k in c for k in ("conf_score", "complex_iplddt", "complex_ipde", "complex_pde"))
    )
    tapas_ens_no_max = sorted(c for c in fe_tapas.columns if c != "complex_id" and not c.startswith("tapas_max_"))

    peps_tr = [
        (g.index.to_numpy(), g.label.to_numpy())
        for _, g in tr_w.groupby("peptide")
        if g.label.nunique() == 2 and len(g) >= 8
    ]
    uni_rows = []
    for c in nma_cols + m28_all_cols + md_cols:
        v = np.nan_to_num(tr_w[c].to_numpy(np.float64))
        if np.std(v) < 1e-9:
            continue
        p_aucs = [roc_auc_score(y, v[idx]) for idx, y in peps_tr if np.std(v[idx]) > 1e-9]
        m_auc = float(np.mean(p_aucs)) if p_aucs else 0.5
        uni_rows.append({
            "feature": c,
            "train_within_macro_auroc": m_auc,
            "abs_dev": abs(m_auc - 0.5),
            "spearman_len": float(spearmanr(v, tr_len)[0]),
        })
    udf = pd.DataFrame(uni_rows).sort_values("abs_dev", ascending=False)
    udf.to_csv(f"{RESULTS}/M32_md_feature_univariate.csv", index=False)
    print("\n[m32] Top 18 Train-Only Within-HLA signals across NMA / Shear / MD-Asymmetry:")
    print(udf.head(18).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    def sel_m31(df_fit):
        cols = list(ext_clean)
        cols.extend(pick_top_k_within(df_fit, m27_cols, 6))
        cols.extend(pick_top_k_within(df_fit, m28_std_cols, 5))
        chosen, _ = select_compact_within_features(df_fit, tapas_ens_no_max, k=12)
        cols.extend(chosen)
        return sorted(set(cols))

    def sel_m32_compact60(df_fit):
        # Strictly within-selected 60d across all clean physics + dynamics + TAPAS + MD-asymmetry
        pool = sorted(set(ext_clean + m27_cols + m28_all_cols + nma_cols + tapas_ens_no_max + md_cols))
        chosen, _ = select_compact_within_features(df_fit, pool, k=60)
        return sorted(chosen)

    def sel_m32_full_plus_md(df_fit):
        cols = sel_m31(df_fit)
        cols.extend(pick_top_k_within(df_fit, nma_cols, 6))
        cols.extend(pick_top_k_within(df_fit, m28_all_cols, 6))
        cols.extend(pick_top_k_within(df_fit, md_cols, 5))
        return sorted(set(cols))

    print("\nInitializing TabPFN V2 on CUDA...")
    ckpt_path = "/data/work/dream/env/tabpfn/ckpt/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt"
    tabpfn_clf = TabPFNClassifier(model_path=ckpt_path, device=DEVICE, n_estimators=8)

    experiments = [
        ("M31_126d__LinearRank_Ref", sel_m31, "M31_LinearRank"),
        ("M31_126d__WithinDiff_Only", sel_m31, "WithinDiff_LinearOnly"),
        ("M31_126d__TabPFN_V2", sel_m31, "TabPFN_V2"),
        ("M31_126d__LightGBM", sel_m31, "LightGBM_Within"),
        ("M31_126d__XGBoost", sel_m31, "XGBoost_Within"),
        ("M31_126d__CatBoost", sel_m31, "CatBoost_Within"),
        ("M31_126d__RankMLP_GPU", sel_m31, "RankMLP_GPU"),
        ("M31_126d__Blend_Diff_TabPFN_MLP", sel_m31, "Blend_Diff_TabPFN_RankMLP"),
        ("M31_126d__Blend_M31_TabPFN_LGBM", sel_m31, "Blend_All_M31_TabPFN_LGBM"),
        ("M32_Compact60__TabPFN_V2", sel_m32_compact60, "TabPFN_V2"),
        ("M32_Compact60__M31_LinearRank", sel_m32_compact60, "M31_LinearRank"),
        ("M32_Compact60__Blend_M31_TabPFN_LGBM", sel_m32_compact60, "Blend_All_M31_TabPFN_LGBM"),
        ("M32_PlusNMA_MD__M31_LinearRank", sel_m32_full_plus_md, "M31_LinearRank"),
        ("M32_PlusNMA_MD__TabPFN_V2", sel_m32_full_plus_md, "TabPFN_V2"),
        ("M32_PlusNMA_MD__Blend_M31_TabPFN_LGBM", sel_m32_full_plus_md, "Blend_All_M31_TabPFN_LGBM"),
    ]

    rows = []
    for name, sel_fn, head in experiments:
        t1 = time.time()
        oof = np.zeros(len(tr))
        for fold in range(5):
            vm = (tr.cv_fold == fold).to_numpy()
            tr_f = tr.loc[~vm].reset_index(drop=True)
            va_f = tr.loc[vm].reset_index(drop=True)
            cols_f = sel_fn(tr_f)
            oof[vm] = fit_model_head(tr_f, va_f, cols_f, head, cached_tabpfn=tabpfn_clf)
        cvm, _ = macro_metrics(tr, oof)

        cols_full = sel_fn(tr)
        sc = fit_model_head(tr, te, cols_full, head, cached_tabpfn=tabpfn_clf)
        row, _ = evaluate_all_axes(
            name, te, sc, pep2cl,
            extra={
                "cv_macro_auroc": cvm["macro_auroc"],
                "cv_macro_auc01": cvm["macro_auc01"],
                "n_features": len(cols_full),
            },
        )
        row["mc_auc01_8cl"] = mcclish(row["macro_auc01_8cl"])
        r_row, _ = evaluate_all_axes(
            f"{name}_residLen", te, residualize_within_peptide(te, sc), pep2cl,
            extra={"cv_macro_auroc": np.nan, "cv_macro_auc01": np.nan, "n_features": len(cols_full)},
        )
        r_row["mc_auc01_8cl"] = mcclish(r_row["macro_auc01_8cl"])
        rows.extend([row, r_row])
        print(
            f"[{time.time()-t1:5.1f}s] {name:38s}: CV={cvm['macro_auroc']:.3f} | "
            f"8cl={row['macro_auroc_8cl']:.3f} (AUC0.1={row['macro_auc01_8cl']:.3f} / mc={row['mc_auc01_8cl']:.3f}) | "
            f"6far={row['macro_auroc_6far']:.3f} | within={row['auroc_within']:.3f} | "
            f"residLen_8cl={r_row['macro_auroc_8cl']:.3f}",
            flush=True,
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(f"{RESULTS}/M32_nonlinear_summary.csv", index=False)
    print(f"\nWrote {RESULTS}/M32_nonlinear_summary.csv in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
