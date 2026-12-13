"""
M32b -- Focused Follow-Up Ablations on 5K VDJdb Cohort (RTX 4090):
  1. Direct 2-model blend: M31_LinearRank + TabPFN_V2 (tested on M31_126d).
  2. Pure non-confounded MD_Asymmetry features (|spearman_len| < 0.25, without raw NMA/ShearMean).
  3. Length-orthogonalized NMA + Shear + MD_Asymmetry (train-fit linear regression removing CDR3 length).
  4. Train-only ESM-2 PCA (TAPAS recipe check):
       - ESM2_TCR_PCA16 (cdr3a 8d + cdr3b 8d)
       - ESM2_Full_PCA24 (cdr3a 8d + cdr3b 8d + peptide 8d)

All scaling, length-orthogonalization, feature selection, and PCA are fit strictly inside train/CV fold.
Writes: results/M32b_ablation_summary.csv
"""
import json
import os
import sys
import time
import warnings

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("SKRUB_DATA_DIRECTORY", "/tmp/skrub_data")
os.environ.setdefault("XDG_DATA_HOME", "/tmp/xdg_data")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cfg")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from tabpfn import TabPFNClassifier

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
from m32_tabpfn_md_nonlinear import (  # noqa: E402
    DEVICE,
    FE_M27,
    FE_M28,
    FE_TAPAS,
    engineer_md_asymmetry_features,
    mcclish,
    rank_norm,
)

EMB_DIR = "/data/work/dream/data/processed/emb_esm2_t33_650M_UR50D"


def eval_scores_row(name, oof, te_score, tr, te, pep2cl, n_feat):
    cvm, _ = macro_metrics(tr, oof)
    row, _ = evaluate_all_axes(
        name, te, te_score, pep2cl,
        extra={"cv_macro_auroc": cvm["macro_auroc"], "cv_macro_auc01": cvm["macro_auc01"], "n_features": n_feat},
    )
    row["mc_auc01_8cl"] = mcclish(row["macro_auc01_8cl"])
    r_row, _ = evaluate_all_axes(
        f"{name}_residLen", te, residualize_within_peptide(te, te_score), pep2cl,
        extra={"cv_macro_auroc": np.nan, "cv_macro_auc01": np.nan, "n_features": n_feat},
    )
    r_row["mc_auc01_8cl"] = mcclish(r_row["macro_auc01_8cl"])
    print(
        f"  {name:42s}: CV={cvm['macro_auroc']:.3f} | "
        f"14p={row['macro_auroc_14p']:.3f} (AUC0.1={row['macro_auc01_14p']:.3f}) | "
        f"8cl={row['macro_auroc_8cl']:.3f} (AUC0.1={row['macro_auc01_8cl']:.3f} / mc={row['mc_auc01_8cl']:.3f}) | "
        f"6far={row['macro_auroc_6far']:.3f} | gap={row['shortcut_gap']:.3f} | residLen_8cl={r_row['macro_auroc_8cl']:.3f}",
        flush=True,
    )
    return [row, r_row]


def fit_pair_heads(tr_df, te_df, Xtr_all, Xtr_w, Xte, ytr_w, tabpfn_clf):
    """Return both M31_LinearRank and TabPFN_V2 probabilities on one feature matrix."""
    from sklearn.preprocessing import StandardScaler

    pr, ph, prf = fit_ens(Xtr_w, ytr_w, Xte, seed=0)
    p_diff = fit_within_diff_linear(Xtr_all, tr_df, Xte, l2=3.0, top_push_w=0.4)
    p_lin = 0.25 * pr + 0.25 * ph + 0.25 * prf + 0.25 * p_diff

    sc = StandardScaler().fit(Xtr_w)
    tabpfn_clf.fit(sc.transform(Xtr_w), ytr_w)
    p_tpf = tabpfn_clf.predict_proba(sc.transform(Xte))[:, 1]
    return p_lin, p_tpf


def build_feature_matrices(tr_f, te_f, base_cols, mode, dyn_cols, md_clean_cols, emb_arr, emb_idx):
    """Build train_all, train_within, test matrices strictly inside fold."""
    tr_w = tr_f[(tr_f.label == 1) | (tr_f.neg_type == "within")].reset_index(drop=True)
    ytr_w = tr_w.label.to_numpy(int)

    cols = list(base_cols)
    X_all_tr = np.nan_to_num(tr_f[cols].to_numpy(np.float64))
    X_w_tr = np.nan_to_num(tr_w[cols].to_numpy(np.float64))
    X_te = np.nan_to_num(te_f[cols].to_numpy(np.float64))

    if mode == "M31_126d":
        return X_all_tr, X_w_tr, X_te, ytr_w

    if mode == "M32b_PlusMD5":
        chosen = pick_top_k_within(tr_f, md_clean_cols, 5)
        X_all_tr = np.hstack([X_all_tr, np.nan_to_num(tr_f[chosen].to_numpy(np.float64))])
        X_w_tr = np.hstack([X_w_tr, np.nan_to_num(tr_w[chosen].to_numpy(np.float64))])
        X_te = np.hstack([X_te, np.nan_to_num(te_f[chosen].to_numpy(np.float64))])
        return X_all_tr, X_w_tr, X_te, ytr_w

    if mode == "M32b_PlusLenOrthDyn12":
        # Regress CDR3 length out of dynamics features strictly using train_w fit
        len_all = (tr_f.cdr3a.fillna("").str.len() + tr_f.cdr3b.fillna("").str.len()).to_numpy(np.float64)[:, None]
        len_w = (tr_w.cdr3a.fillna("").str.len() + tr_w.cdr3b.fillna("").str.len()).to_numpy(np.float64)[:, None]
        len_te = (te_f.cdr3a.fillna("").str.len() + te_f.cdr3b.fillna("").str.len()).to_numpy(np.float64)[:, None]

        # Fit length orthogonalizer per candidate col, rank inside train_w, keep top 12
        orth_tr_w = np.nan_to_num(tr_w[dyn_cols].to_numpy(np.float64))
        reg = LinearRegression().fit(len_w, orth_tr_w)
        res_w = orth_tr_w - reg.predict(len_w)
        res_all = np.nan_to_num(tr_f[dyn_cols].to_numpy(np.float64)) - reg.predict(len_all)
        res_te = np.nan_to_num(te_f[dyn_cols].to_numpy(np.float64)) - reg.predict(len_te)

        # Rank top 12 orthogonalized columns by train within-peptide macro AUROC
        from sklearn.metrics import roc_auc_score
        peps = [(g.index.to_numpy(), g.label.to_numpy()) for _, g in tr_w.groupby("peptide") if g.label.nunique() == 2 and len(g) >= 8]
        scored = []
        for j in range(res_w.shape[1]):
            v = res_w[:, j]
            if np.std(v) < 1e-9:
                continue
            aucs = [roc_auc_score(y, v[idx]) for idx, y in peps if np.std(v[idx]) > 1e-9]
            if aucs:
                scored.append((abs(float(np.mean(aucs)) - 0.5), j))
        scored.sort(reverse=True)
        keep_j = [j for _, j in scored[:12]]
        return (
            np.hstack([X_all_tr, res_all[:, keep_j]]),
            np.hstack([X_w_tr, res_w[:, keep_j]]),
            np.hstack([X_te, res_te[:, keep_j]]),
            ytr_w,
        )

    if mode in ("M32b_PlusESM_TCR16", "M32b_PlusESM_Full24"):
        seq_cols = [("cdr3a", 8), ("cdr3b", 8)]
        if mode == "M32b_PlusESM_Full24":
            seq_cols.append(("peptide", 8))
        extra_all, extra_w, extra_te = [], [], []
        for col, n_comp in seq_cols:
            e_all = emb_arr[tr_f[col].map(emb_idx).to_numpy(int)].astype(np.float64)
            e_w = emb_arr[tr_w[col].map(emb_idx).to_numpy(int)].astype(np.float64)
            e_te = emb_arr[te_f[col].map(emb_idx).to_numpy(int)].astype(np.float64)
            # Fit PCA only on unique sequences in train_f to mirror unsupervised protein embedding projection without weighting
            uniq_seqs = tr_f[col].drop_duplicates().map(emb_idx).to_numpy(int)
            pca = PCA(n_components=n_comp, random_state=42).fit(emb_arr[uniq_seqs].astype(np.float64))
            extra_all.append(pca.transform(e_all))
            extra_w.append(pca.transform(e_w))
            extra_te.append(pca.transform(e_te))
        return (
            np.hstack([X_all_tr] + extra_all),
            np.hstack([X_w_tr] + extra_w),
            np.hstack([X_te] + extra_te),
            ytr_w,
        )

    raise ValueError(mode)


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
    tr = d[d.split == "train"].reset_index(drop=True)
    te = d[d.split == "test"].reset_index(drop=True)
    pep2cl = te.drop_duplicates("peptide").set_index("peptide")["pep_cluster"].to_dict()

    nma_cols = sorted(c for c in fe_nma.columns if c not in ("complex_id", "nma_n_models"))
    m28_all_cols = sorted(c for c in fe_m28.columns if c != "complex_id")
    m28_std_cols = sorted(c for c in fe_m28.columns if c.startswith("std_"))
    m27_cols = sorted(c for c in fe_m27.columns if c != "complex_id")
    ext_clean = sorted(
        c for c in fe_ext.columns
        if c != "complex_id" and not any(k in c for k in ("conf_score", "complex_iplddt", "complex_ipde", "complex_pde"))
    )
    tapas_ens_no_max = sorted(c for c in fe_tapas.columns if c != "complex_id" and not c.startswith("tapas_max_"))

    def sel_m31(df_fit):
        cols = list(ext_clean)
        cols.extend(pick_top_k_within(df_fit, m27_cols, 6))
        cols.extend(pick_top_k_within(df_fit, m28_std_cols, 5))
        chosen, _ = select_compact_within_features(df_fit, tapas_ens_no_max, k=12)
        cols.extend(chosen)
        return sorted(set(cols))

    # Filter md_cols with low length confounding inside train
    tr_w0 = tr[(tr.label == 1) | (tr.neg_type == "within")]
    tr_len0 = (tr_w0.cdr3a.fillna("").str.len() + tr_w0.cdr3b.fillna("").str.len()).to_numpy()
    md_clean_cols = [c for c in md_cols if abs(spearmanr(np.nan_to_num(tr_w0[c]), tr_len0)[0]) < 0.25]
    dyn_cols = sorted(set(nma_cols + m28_all_cols + md_cols))
    print(f"Non-length-confounded MD_asym cols ({len(md_clean_cols)}): {md_clean_cols}")

    with open(f"{EMB_DIR}/index.json") as fh:
        emb_idx = json.load(fh)
    emb_arr = np.load(f"{EMB_DIR}/emb.npy", mmap_mode="r")

    ckpt_path = "/data/work/dream/env/tabpfn/ckpt/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt"
    tabpfn_clf = TabPFNClassifier(model_path=ckpt_path, device=DEVICE, n_estimators=8)

    rows = []
    for mode in ["M31_126d", "M32b_PlusMD5", "M32b_PlusLenOrthDyn12", "M32b_PlusESM_TCR16", "M32b_PlusESM_Full24"]:
        t1 = time.time()
        oof_lin = np.zeros(len(tr))
        oof_tpf = np.zeros(len(tr))
        for fold in range(5):
            vm = (tr.cv_fold == fold).to_numpy()
            tr_f = tr.loc[~vm].reset_index(drop=True)
            va_f = tr.loc[vm].reset_index(drop=True)
            base_cols = sel_m31(tr_f)
            Xall, Xw, Xva, yw = build_feature_matrices(tr_f, va_f, base_cols, mode, dyn_cols, md_clean_cols, emb_arr, emb_idx)
            oof_lin[vm], oof_tpf[vm] = fit_pair_heads(tr_f, va_f, Xall, Xw, Xva, yw, tabpfn_clf)

        base_full = sel_m31(tr)
        Xall, Xw, Xte, yw = build_feature_matrices(tr, te, base_full, mode, dyn_cols, md_clean_cols, emb_arr, emb_idx)
        te_lin, te_tpf = fit_pair_heads(tr, te, Xall, Xw, Xte, yw, tabpfn_clf)
        n_feat = Xte.shape[1]
        print(f"\n[{time.time()-t1:.1f}s] {mode} (n_feat={n_feat}):")
        rows.extend(eval_scores_row(f"{mode}__LinearRank", oof_lin, te_lin, tr, te, pep2cl, n_feat))
        rows.extend(eval_scores_row(f"{mode}__TabPFN_V2", oof_tpf, te_tpf, tr, te, pep2cl, n_feat))
        rows.extend(eval_scores_row(
            f"{mode}__Blend50_Lin_TabPFN",
            0.5 * rank_norm(oof_lin) + 0.5 * rank_norm(oof_tpf),
            0.5 * rank_norm(te_lin) + 0.5 * rank_norm(te_tpf),
            tr, te, pep2cl, n_feat,
        ))
        rows.extend(eval_scores_row(
            f"{mode}__Blend35_Lin_65_TabPFN",
            0.35 * rank_norm(oof_lin) + 0.65 * rank_norm(oof_tpf),
            0.35 * rank_norm(te_lin) + 0.65 * rank_norm(te_tpf),
            tr, te, pep2cl, n_feat,
        ))

    pd.DataFrame(rows).to_csv(f"{RESULTS}/M32b_ablation_summary.csv", index=False)
    print(f"\nWrote {RESULTS}/M32b_ablation_summary.csv in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

