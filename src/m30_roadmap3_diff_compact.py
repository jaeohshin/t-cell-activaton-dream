"""
M30 -- Roadmap #3: Low-dimensional invariant compression (25-35d, strictly
train-only selected by within-peptide within-HLA AUROC) & within-HLA
feature-difference learning (x_pos - x_within_neg) to suppress shortcut_gap
while retaining high 8-Cluster and 6-Far generalization.

Writes:
  - results/M30_roadmap3_summary.csv
  - results/M30_roadmap3_per_peptide.csv
  - results/M30_roadmap3_audit.json
"""
import json
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/data/work/dream/src")
from common import RESULTS  # noqa: E402
from m23_stage1_eval import (  # noqa: E402
    FAR_PEPS,
    FE_ENF,
    FE_EXT,
    FE_M12,
    FE_NMA,
    IDX_5K,
    evaluate_all_axes,
    fit_ens,
    fit_toppush_linear,
    macro_metrics,
    residualize_within_peptide,
    select_m21_interface,
)

FE_M27 = "/data/work/dream/data/processed/physics_energy_5k.csv"
FE_M28 = "/data/work/dream/data/processed/shear_catchbond_5k.csv"


def select_compact_within_features(df_fit, candidate_cols, k=30):
    """Select top-k features by mean within-peptide within-HLA AUROC inside train only."""
    sub = df_fit[(df_fit.label == 1) | (df_fit.neg_type == "within")]
    peps = []
    for _, g in sub.groupby("peptide"):
        if g.label.nunique() == 2 and len(g) >= 8:
            peps.append((g.index.to_numpy(), g.label.to_numpy()))

    scored = []
    for c in candidate_cols:
        vals = df_fit[c].to_numpy(np.float64)
        if np.std(vals) < 1e-9 or np.isnan(vals).mean() > 0.05:
            continue
        vals = np.nan_to_num(vals)
        aucs = []
        for idx, y in peps:
            v = vals[idx]
            if np.std(v) < 1e-9:
                continue
            aucs.append(roc_auc_score(y, v))
        if not aucs:
            continue
        mean_auc = float(np.mean(aucs))
        # Consistent directional signal across peptides (reward |mean - 0.5| minus cross-peptide variance)
        scored.append((abs(mean_auc - 0.5), mean_auc, c))
    scored.sort(reverse=True)
    return [c for _, _, c in scored[:k]], scored[:k]


def fit_within_diff_linear(Xtr, tr_df, Xte, l2=2.0, epochs=500, lr=0.04, seed=0, top_push_w=0.5, tau=2.5):
    """
    Train linear scorer strictly on within-peptide (pos - within-HLA neg) feature differences.
    Zero across-HLA negatives are used in the gradient so shortcut_gap cannot be exploited.
    """
    torch.manual_seed(seed)
    sc = StandardScaler().fit(Xtr)
    A = torch.tensor(sc.transform(Xtr), dtype=torch.float32)
    B = torch.tensor(sc.transform(Xte), dtype=torch.float32)
    y = tr_df.label.to_numpy()
    nt = tr_df.neg_type.to_numpy()

    groups = []
    for _, g in tr_df.groupby("peptide"):
        idx = g.index.to_numpy()
        p_idx = idx[y[idx] == 1]
        w_idx = idx[(y[idx] == 0) & (nt[idx] == "within")]
        if len(p_idx) == 0 or len(w_idx) == 0:
            continue
        groups.append((
            torch.tensor(p_idx, dtype=torch.long),
            torch.tensor(w_idx, dtype=torch.long),
        ))

    w = nn.Parameter(torch.zeros(A.shape[1], dtype=torch.float32))
    opt = torch.optim.AdamW([w], lr=lr, weight_decay=0.0)
    for _ in range(epochs):
        opt.zero_grad()
        s = A @ w
        losses = []
        for p_idx, w_idx in groups:
            sp, sw = s[p_idx], s[w_idx]
            # Exact antisymmetric feature-difference margin s(x_pos - x_within) = sp - sw
            diff = sp[:, None] - sw[None, :]
            pair_l = torch.nn.functional.softplus(-diff).mean()
            if top_push_w > 0:
                hard_w = (torch.logsumexp(tau * sw, dim=0) - np.log(len(w_idx))) / tau
                top_l = torch.nn.functional.softplus(-(sp - hard_w)).mean()
                losses.append((1.0 - top_push_w) * pair_l + top_push_w * top_l)
            else:
                losses.append(pair_l)
        loss = torch.stack(losses).mean() + 0.5 * l2 * (w ** 2).sum()
        loss.backward()
        opt.step()

    with torch.no_grad():
        return torch.sigmoid(B @ w).numpy()


def main():
    t0 = time.time()
    ix = pd.read_csv(IDX_5K)
    fe_enf = pd.read_csv(FE_ENF)
    fe_m12 = pd.read_csv(FE_M12)
    fe_nma = pd.read_csv(FE_NMA)
    fe_ext = pd.read_csv(FE_EXT)
    fe_m27 = pd.read_csv(FE_M27)
    fe_m28 = pd.read_csv(FE_M28)

    d = (
        ix.merge(fe_enf, on="complex_id", how="inner")
        .merge(fe_m12, on="complex_id", how="inner")
        .merge(fe_nma, on="complex_id", how="inner")
        .merge(fe_ext, on="complex_id", how="inner")
        .merge(fe_m27, on="complex_id", how="inner")
        .merge(fe_m28, on="complex_id", how="inner")
    )
    tr = d[d.split == "train"].reset_index(drop=True)
    te = d[d.split == "test"].reset_index(drop=True)
    pep2cl = te.drop_duplicates("peptide").set_index("peptide")["pep_cluster"].to_dict()

    iface_108 = select_m21_interface(fe_enf, fe_m12, fe_nma)
    ext_clean = sorted(
        c for c in fe_ext.columns
        if c != "complex_id" and not any(k in c for k in ("conf_score", "complex_iplddt", "complex_ipde", "complex_pde"))
    )
    m27_cols = sorted(c for c in fe_m27.columns if c != "complex_id")
    m28_std_cols = sorted(c for c in fe_m28.columns if c.startswith("std_"))
    clean_pool = sorted(set(iface_108 + ext_clean + m27_cols + m28_std_cols))
    ext_phys_pool = sorted(set(ext_clean + m27_cols + m28_std_cols))

    print(f"[m30] n={len(d)} (tr={len(tr)}, te={len(te)}) | clean_pool={len(clean_pool)}, ext_phys_pool={len(ext_phys_pool)}", flush=True)

    # Show full-train top-30 compact features (for interpretability log only; CV always re-selects per fold!)
    comp30_tr, comp30_scores = select_compact_within_features(tr, ext_phys_pool, k=30)
    print("[m30] Top 12 train-only invariant features (within-HLA mean AUROC):")
    for _, ma, c in comp30_scores[:12]:
        print(f"  {c:38s}: {ma:.4f}")

    def run_spec(name, pool_or_cols, mode, select_k=0):
        oof = np.zeros(len(tr))
        for fold in range(5):
            vm = (tr.cv_fold == fold).to_numpy()
            tr_f = tr.loc[~vm].reset_index(drop=True)
            va_f = tr.loc[vm].reset_index(drop=True)
            cols = select_compact_within_features(tr_f, pool_or_cols, k=select_k)[0] if select_k > 0 else pool_or_cols
            oof[vm] = _fit_pred(tr_f, va_f, cols, mode)
        cvm, _ = macro_metrics(tr, oof)

        cols_full = select_compact_within_features(tr, pool_or_cols, k=select_k)[0] if select_k > 0 else pool_or_cols
        sc = _fit_pred(tr, te, cols_full, mode)
        row, per = evaluate_all_axes(
            name, te, sc, pep2cl,
            extra={"cv_macro_auroc": cvm["macro_auroc"], "cv_macro_auc01": cvm["macro_auc01"], "n_features": len(cols_full)},
        )
        r_row, _ = evaluate_all_axes(
            f"{name}_residLen", te, residualize_within_peptide(te, sc), pep2cl,
            extra={"cv_macro_auroc": np.nan, "cv_macro_auc01": np.nan, "n_features": len(cols_full)},
        )
        return row, r_row, per, sc

    def _fit_pred(tr_df, te_df, cols, mode):
        tr_w = tr_df[(tr_df.label == 1) | (tr_df.neg_type == "within")].reset_index(drop=True)
        Xtr_all = np.nan_to_num(tr_df[cols].to_numpy(np.float64))
        ytr_all = tr_df.label.to_numpy()
        Xtr_w = np.nan_to_num(tr_w[cols].to_numpy(np.float64))
        ytr_w = tr_w.label.to_numpy()
        Xte = np.nan_to_num(te_df[cols].to_numpy(np.float64))

        if mode == "within_diff_lin":
            return fit_within_diff_linear(Xtr_all, tr_df, Xte, l2=3.0, top_push_w=0.4)
        if mode == "within_only_rank":
            pr, ph, prf = fit_ens(Xtr_w, ytr_w, Xte, seed=0)
            pdiff = fit_within_diff_linear(Xtr_all, tr_df, Xte, l2=3.0, top_push_w=0.4)
            return 0.25 * pr + 0.25 * ph + 0.25 * prf + 0.25 * pdiff
        if mode == "hybrid_diff_rank":
            pr, ph, prf = fit_ens(Xtr_all, ytr_all, Xte, seed=0)
            pa = fit_toppush_linear(Xtr_all, tr_df, Xte, mode="asym_top", tau=2.5, l2=1.5, hard_neg_weight=3.0)
            pdiff = fit_within_diff_linear(Xtr_all, tr_df, Xte, l2=3.0, top_push_w=0.5)
            return 0.2 * pr + 0.2 * ph + 0.2 * prf + 0.2 * pa + 0.2 * pdiff
        if mode == "std_rank":
            pr, ph, prf = fit_ens(Xtr_all, ytr_all, Xte, seed=0)
            pa = fit_toppush_linear(Xtr_all, tr_df, Xte, mode="asym_top", tau=2.5, l2=1.0, hard_neg_weight=2.0)
            pp = fit_toppush_linear(Xtr_all, tr_df, Xte, mode="pairwise", l2=1.0, hard_neg_weight=2.0)
            return 0.2 * (pr + ph + prf + pa + pp)
        raise ValueError(mode)

    specs = [
        ("R3_Base_ExtClean_103d_rank", ext_clean, "std_rank", 0),
        ("R3_ExtClean_103d_withinDiff_lin", ext_clean, "within_diff_lin", 0),
        ("R3_ExtClean_103d_withinOnly_rank", ext_clean, "within_only_rank", 0),
        ("R3_ExtClean_103d_hybridDiff_rank", ext_clean, "hybrid_diff_rank", 0),
        ("R3_Compact30_ExtPhys_withinDiff_lin", ext_phys_pool, "within_diff_lin", 30),
        ("R3_Compact30_ExtPhys_withinOnly_rank", ext_phys_pool, "within_only_rank", 30),
        ("R3_Compact30_ExtPhys_hybridDiff", ext_phys_pool, "hybrid_diff_rank", 30),
        ("R3_Compact32_AllClean_withinOnly_rank", clean_pool, "within_only_rank", 32),
        ("R3_Compact32_AllClean_hybridDiff", clean_pool, "hybrid_diff_rank", 32),
    ]

    rows = []
    per_tables = {}
    preds = {}
    for name, pool, mode, sk in specs:
        row, r_row, per, sc = run_spec(name, pool, mode, select_k=sk)
        rows.extend([row, r_row])
        per_tables[name] = per
        preds[name] = sc

    df_out = pd.DataFrame(rows)
    df_out.to_csv(f"{RESULTS}/M30_roadmap3_summary.csv", index=False)

    non_res = df_out[~df_out.model.str.endswith("residLen")]
    best_bal = non_res.sort_values("macro_auroc_8cl", ascending=False).iloc[0]["model"]
    low_gap = non_res[non_res.shortcut_gap.abs() < 0.015].sort_values("macro_auroc_8cl", ascending=False)
    best_lowgap = low_gap.iloc[0]["model"] if len(low_gap) else best_bal

    per_out = per_tables["R3_Base_ExtClean_103d_rank"][["peptide", "n", "auroc", "auc01"]].rename(
        columns={"auroc": "base103_auroc", "auc01": "base103_auc01"}
    )
    for mtag in (best_bal, best_lowgap):
        if mtag == "R3_Base_ExtClean_103d_rank":
            continue
        per_out = per_out.merge(
            per_tables[mtag][["peptide", "auroc", "auc01"]].rename(
                columns={"auroc": f"{mtag}_auroc", "auc01": f"{mtag}_auc01"}
            ),
            on="peptide",
        )
    per_out["pep_cluster"] = per_out.peptide.map(pep2cl)
    per_out["is_far_non_a02"] = per_out.peptide.isin(FAR_PEPS)
    per_out.to_csv(f"{RESULTS}/M30_roadmap3_per_peptide.csv", index=False)

    # Controlled within-HLA logistic regression
    te_w = te[(te.label == 1) | (te.neg_type == "within")]
    X_conf = pd.get_dummies(te_w[["peptide", "va", "vb"]], drop_first=True).astype(float)
    X_conf["la"] = te_w.cdr3a.fillna("").str.len().to_numpy()
    X_conf["lb"] = te_w.cdr3b.str.len().to_numpy()
    Xc = StandardScaler().fit_transform(X_conf.to_numpy())
    audit = {
        "best_8cl_model": best_bal,
        "best_lowgap_model": best_lowgap,
        "compact30_train_selected": comp30_tr,
        "controlled_coefs": {},
    }
    for mtag in sorted({best_bal, best_lowgap, "R3_Base_ExtClean_103d_rank"}):
        bw = preds[mtag][(te.label == 1) | (te.neg_type == "within")]
        lr = LogisticRegression(C=1.0, max_iter=1000).fit(np.hstack([Xc, StandardScaler().fit_transform(bw.reshape(-1, 1))]), te_w.label)
        audit["controlled_coefs"][mtag] = {
            "coef_controlling_pep_V_len": float(lr.coef_[0, -1]),
            "spearman_vs_len_cdr3a": float(spearmanr(bw, te_w.cdr3a.fillna("").str.len())[0]),
        }
    with open(f"{RESULTS}/M30_roadmap3_audit.json", "w") as fh:
        json.dump(audit, fh, indent=2)

    cols_show = ["model", "n_features", "cv_macro_auroc", "macro_auroc_14p", "macro_auc01_14p", "macro_auroc_8cl", "macro_auc01_8cl", "macro_auroc_6far", "macro_auc01_6far", "auroc_within", "shortcut_gap"]
    print("\n=== M30 ROADMAP #3 SUMMARY (sorted by macro_auroc_8cl) ===")
    print(df_out[cols_show].sort_values("macro_auroc_8cl", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\n[m30] done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

