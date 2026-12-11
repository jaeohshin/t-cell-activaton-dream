"""
M23 -- Stage 1 Evaluation:
  1. Combine M21 scaffold-removed interface features (108d / 109d) with M19
     within-peptide ranking & TopPush AUC0.1 losses (never previously tested on 108d).
  2. Evaluate M22 extra 3D ensemble features (asymmetric pair_chains_iptm,
     PDE interface uncertainty, Kabsch-aligned 5-seed 3D RMSD/RMSF, buried SASA,
     H-bonds, salt bridges, hydrophobic/aromatic contacts, CDR1/2-P contacts).
  3. Report all M21 audit axes: 14-Peptide, 8-Cluster, 6-Far, within-HLA,
     shortcut_gap, length-residualized diagnostics, and 5-fold cluster CV.

Writes:
  - results/M23_stage1_summary.csv
  - results/M23_stage1_per_peptide.csv
  - results/M23_stage1_audit.json
"""
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/data/work/dream/src")
from common import RESULTS, auc01  # noqa: E402
from m12_contact_potential import score_pairs as m12_score_pairs  # noqa: E402

ROOT = "/data/work/dream"
IDX_5K = f"{ROOT}/data/structures/cplx_5k/index.csv"
FE_ENF = f"{ROOT}/data/processed/enfoldx_features_5k.csv"
FE_M12 = f"{ROOT}/data/processed/m12_3d_features_5k.csv"
FE_NMA = f"{ROOT}/data/processed/nma_features_5k.csv"
FE_EXT = f"{ROOT}/data/processed/extra_3d_features_5k.csv"
M12_POT = f"{RESULTS}/m12_potential.npz"

FAR_PEPS = {"AVFDRKSDAK", "IVTDFSVIK", "KLGGALQAK", "LTDEMIAQY", "RAKFKQLL", "RLRAEAQVK"}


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


def evaluate_all_axes(name, df_sub, score, pep2cl, extra=None):
    m, per = macro_metrics(df_sub, score)
    per["pep_cluster"] = per.peptide.map(pep2cl)
    te_w = df_sub[(df_sub.label == 1) | (df_sub.neg_type == "within")].reset_index(drop=True)
    sc_w = np.asarray(score)[(df_sub.label == 1) | (df_sub.neg_type == "within")]
    mw, _ = macro_metrics(te_w, sc_w)

    far_df = per[per.peptide.isin(FAR_PEPS)]
    row = {
        "model": name,
        "macro_auroc_14p": m["macro_auroc"],
        "macro_auroc_14p_lo": m.get("macro_auroc_lo", np.nan),
        "macro_auroc_14p_hi": m.get("macro_auroc_hi", np.nan),
        "macro_auc01_14p": m["macro_auc01"],
        "macro_auroc_8cl": float(per.groupby("pep_cluster")["auroc"].mean().mean()),
        "macro_auc01_8cl": float(per.groupby("pep_cluster")["auc01"].mean().mean()),
        "macro_auroc_6far": float(far_df["auroc"].mean()),
        "macro_auc01_6far": float(far_df["auc01"].mean()),
        "macro_auroc_within_12p": mw["macro_auroc"],
        "auroc_within": m["auroc_within"],
        "auroc_across": m["auroc_across"],
        "shortcut_gap": m["shortcut_gap"],
        "n_eval": int(len(df_sub)),
    }
    if extra:
        row.update(extra)
    return row, per


def residualize_within_peptide(df_sub, score):
    L = np.column_stack([df_sub.cdr3a.fillna("").str.len(), df_sub.cdr3b.str.len()]).astype(float)
    out = np.zeros_like(score, dtype=float)
    for _, g in df_sub.groupby("peptide"):
        idx = g.index.to_numpy()
        reg = LinearRegression().fit(L[idx], score[idx])
        out[idx] = score[idx] - reg.predict(L[idx])
    return out


def select_m21_interface(fe_enf, fe_m12, fe_nma):
    enf_cols = sorted(c for c in fe_enf.columns if c.startswith(("mean_", "std_")))
    nma_cols = sorted(c for c in fe_nma.columns if c.startswith(("mean_", "std_")) and "has_5A_contact" not in c)
    m12_cols = sorted(c for c in fe_m12.columns if c.startswith(("mean_", "std_")))
    all_cols = enf_cols + nma_cols + m12_cols
    iface_90 = sorted([
        c for c in all_cols if (
            "_A_P" in c or "_B_P" in c or "cdr3a_P" in c or "cdr3b_P" in c
            or "m12_3d_" in c or "dmsf_" in c or "nma_bound_" in c or "nma_shear_normal" in c
        )
    ])
    pep_complex_18 = sorted([
        c for c in enf_cols if ("plddt_P" in c or "pae_P" in c or c in ("mean_iptm", "std_iptm"))
    ])
    return sorted(iface_90 + pep_complex_18)


def fit_ens(Xtr, ytr, Xte, seed=0):
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xte)
    m_ridge = LogisticRegression(l1_ratio=0, C=1.0, max_iter=5000, random_state=seed).fit(A, ytr)
    m_rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=3, n_jobs=16, random_state=seed).fit(A, ytr)
    m_hgb = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=15,
        l2_regularization=1.0, random_state=seed,
    ).fit(A, ytr)
    return (
        m_ridge.predict_proba(B)[:, 1],
        m_hgb.predict_proba(B)[:, 1],
        m_rf.predict_proba(B)[:, 1],
    )


def fit_toppush_linear(Xtr, tr_df, Xte, mode="pairwise", tau=2.5, l2=1.0,
                       hard_neg_weight=2.0, epochs=450, lr=0.04, seed=0):
    torch.manual_seed(seed)
    sc = StandardScaler().fit(Xtr)
    A = torch.tensor(sc.transform(Xtr), dtype=torch.float32)
    B = torch.tensor(sc.transform(Xte), dtype=torch.float32)
    y = tr_df.label.to_numpy()
    neg_type = tr_df.neg_type.to_numpy()

    groups = []
    for _, g in tr_df.groupby("peptide"):
        idx = g.index.to_numpy()
        p_idx = idx[y[idx] == 1]
        n_idx = idx[y[idx] == 0]
        if len(p_idx) == 0 or len(n_idx) == 0:
            continue
        w_neg = np.where(neg_type[n_idx] == "within", hard_neg_weight, 1.0).astype(np.float32)
        w_neg = w_neg / w_neg.mean()
        groups.append((
            torch.tensor(p_idx, dtype=torch.long),
            torch.tensor(n_idx, dtype=torch.long),
            torch.tensor(w_neg, dtype=torch.float32),
        ))

    w = nn.Parameter(torch.zeros(A.shape[1], dtype=torch.float32))
    b = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    opt = torch.optim.AdamW([w, b], lr=lr, weight_decay=0.0)

    for _ in range(epochs):
        opt.zero_grad()
        s = A @ w + b
        losses = []
        for p_idx, n_idx, wn in groups:
            sp, sn = s[p_idx], s[n_idx]
            if mode == "pairwise":
                diff = sp[:, None] - sn[None, :]
                losses.append((torch.nn.functional.softplus(-diff) * wn[None, :]).mean())
            elif mode == "asym_top":
                scaled_neg = tau * sn + torch.log(wn)
                hard_neg_ref = (torch.logsumexp(scaled_neg, dim=0) - np.log(len(n_idx))) / tau
                top_loss = torch.nn.functional.softplus(-(sp - hard_neg_ref)).mean()
                diff = sp[:, None] - sn[None, :]
                pair_loss = (torch.nn.functional.softplus(-diff) * wn[None, :]).mean()
                losses.append(0.7 * top_loss + 0.3 * pair_loss)
            else:
                raise ValueError(mode)
        loss = torch.stack(losses).mean() + 0.5 * l2 * (w ** 2).sum()
        loss.backward()
        opt.step()

    with torch.no_grad():
        return torch.sigmoid(B @ w + b).numpy()


def main():
    t0 = time.time()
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
    pm_chain = {"a": z["pm_a"], "b": z["pm_b"]}
    d["m12b_seq_score"] = m12_score_pairs(d, z["energy"], z["posmap"], pm_chain, mode="paired")

    tr = d[d.split == "train"].reset_index(drop=True)
    te = d[d.split == "test"].reset_index(drop=True)
    pep2cl = te.drop_duplicates("peptide").set_index("peptide")["pep_cluster"].to_dict()

    iface_108 = select_m21_interface(fe_enf, fe_m12, fe_nma)
    ext_cols = sorted(c for c in fe_ext.columns if c != "complex_id")
    ext_no_cdr12 = [c for c in ext_cols if "cdr12" not in c]
    iface_plus_ext = sorted(iface_108 + ext_cols)
    iface_plus_ext_m12b = sorted(iface_plus_ext + ["m12b_seq_score"])
    iface_plus_ext_nocdr12 = sorted(iface_108 + ext_no_cdr12)

    print(f"[m23] merged n={len(d)} (tr={len(tr)}, te={len(te)}), ext_cols={len(ext_cols)}, total={len(iface_plus_ext)}")

    rows = []
    per_tables = {}
    test_preds = {}

    def run_cv_and_test(name, cols, kind="ens", within_only=False):
        oof = np.zeros(len(tr), dtype=float)
        for fold in range(5):
            vm = (tr.cv_fold == fold).to_numpy()
            tr_f = tr.loc[~vm].reset_index(drop=True)
            va_f = tr.loc[vm].reset_index(drop=True)
            if within_only:
                tr_fit = tr_f[(tr_f.label == 1) | (tr_f.neg_type == "within")].reset_index(drop=True)
            else:
                tr_fit = tr_f
            Xtr = np.nan_to_num(tr_fit[cols].to_numpy(np.float64))
            ytr = tr_fit.label.to_numpy()
            Xva = np.nan_to_num(va_f[cols].to_numpy(np.float64))
            oof[vm] = _fit_predict(Xtr, tr_fit, ytr, Xva, kind)

        cv_m, _ = macro_metrics(tr, oof)
        tr_full = tr[(tr.label == 1) | (tr.neg_type == "within")].reset_index(drop=True) if within_only else tr
        Xtr = np.nan_to_num(tr_full[cols].to_numpy(np.float64))
        ytr = tr_full.label.to_numpy()
        Xte = np.nan_to_num(te[cols].to_numpy(np.float64))
        sc = _fit_predict(Xtr, tr_full, ytr, Xte, kind)
        test_preds[name] = sc

        row, per = evaluate_all_axes(
            name, te, sc, pep2cl,
            extra={"cv_macro_auroc": cv_m["macro_auroc"], "cv_macro_auc01": cv_m["macro_auc01"], "n_features": len(cols)},
        )
        rows.append(row)
        per_tables[name] = per
        return sc

    def _fit_predict(Xtr, tr_df, ytr, Xte, kind):
        if kind == "ens":
            pr, ph, prf = fit_ens(Xtr, ytr, Xte, seed=0)
            return (pr + ph + prf) / 3.0
        if kind == "ridge":
            pr, _, _ = fit_ens(Xtr, ytr, Xte, seed=0)
            return pr
        if kind == "pairwise_lin":
            return fit_toppush_linear(Xtr, tr_df, Xte, mode="pairwise", l2=1.0, hard_neg_weight=2.0)
        if kind == "asym_toppush_lin":
            return fit_toppush_linear(Xtr, tr_df, Xte, mode="asym_top", tau=2.5, l2=1.0, hard_neg_weight=2.0)
        if kind == "rank_ens":
            pr, ph, prf = fit_ens(Xtr, ytr, Xte, seed=0)
            pa = fit_toppush_linear(Xtr, tr_df, Xte, mode="asym_top", tau=2.5, l2=1.0, hard_neg_weight=2.0)
            pp = fit_toppush_linear(Xtr, tr_df, Xte, mode="pairwise", l2=1.0, hard_neg_weight=2.0)
            return 0.2 * pr + 0.2 * ph + 0.2 * prf + 0.2 * pa + 0.2 * pp
        raise ValueError(kind)

    # 1. Baseline 108d / 109d (with sklearn HGB) + M19 ranking losses on 108d!
    sc_108_ens = run_cv_and_test("M23_Base_Iface108_ens", iface_108, "ens")
    run_cv_and_test("M23_Base_Iface109_ens", iface_108 + ["m12b_seq_score"], "ens")
    run_cv_and_test("M23_M19_Iface108_pairwise", iface_108, "pairwise_lin")
    run_cv_and_test("M23_M19_Iface108_asym_top", iface_108, "asym_toppush_lin")
    run_cv_and_test("M23_M19_Iface108_rank_ens", iface_108, "rank_ens")
    run_cv_and_test("M23_Iface108_withinOnly_ens", iface_108, "ens", within_only=True)

    # 2. New M22 3D features alone & combined with 108d/109d
    run_cv_and_test("M23_Extra3D_Only_ens", ext_cols, "ens")
    sc_comb_noc12 = run_cv_and_test("M23_Iface108_plus_Ext3D_noCDR12_ens", iface_plus_ext_nocdr12, "ens")
    sc_comb = run_cv_and_test("M23_Iface108_plus_Ext3D_ens", iface_plus_ext, "ens")
    sc_comb_rank = run_cv_and_test("M23_Iface108_plus_Ext3D_rank_ens", iface_plus_ext, "rank_ens")
    sc_comb_109 = run_cv_and_test("M23_Iface109_plus_Ext3D_ens", iface_plus_ext_m12b, "ens")
    sc_comb_109_rank = run_cv_and_test("M23_Iface109_plus_Ext3D_rank_ens", iface_plus_ext_m12b, "rank_ens")
    run_cv_and_test("M23_Iface109_plus_Ext3D_withinOnly", iface_plus_ext_m12b, "ens", within_only=True)

    # Length-residualized diagnostics on top candidates
    for lbl, sc in [
        ("M23_Iface108_plus_Ext3D_ens_residLen", sc_comb),
        ("M23_Iface108_plus_Ext3D_rank_residLen", sc_comb_rank),
        ("M23_Iface109_plus_Ext3D_rank_residLen", sc_comb_109_rank),
    ]:
        r_row, _ = evaluate_all_axes(lbl, te, residualize_within_peptide(te, sc), pep2cl, extra={"cv_macro_auroc": np.nan, "cv_macro_auc01": np.nan, "n_features": 0})
        rows.append(r_row)

    # 3. Zero-ML structural RMSD & PDE consistency baselines (train-scaled only)
    rmsd_cols = ["rmsd3d_mhc_cdr3_mean", "rmsd3d_pep_cdr3_mean", "rmsd3d_mhc_P_mean", "mean_pde_cdr3a_P_mean", "mean_pde_cdr3b_P_mean"]
    sc_r = StandardScaler().fit(tr[rmsd_cols].to_numpy())
    z_rmsd = -sc_r.transform(te[rmsd_cols].to_numpy()).mean(axis=1)
    r_row, _ = evaluate_all_axes("M23_ZeroML_3DRMSD_PDE", te, z_rmsd, pep2cl, extra={"cv_macro_auroc": np.nan, "cv_macro_auc01": np.nan, "n_features": 0})
    rows.append(r_row)

    # Top individual M22 feature correlations & univariate test AUROCs
    uni_aucs = []
    te_w = te[(te.label == 1) | (te.neg_type == "within")]
    for c in ext_cols:
        try:
            auc_w = roc_auc_score(te_w.label, te_w[c])
            auc_w_best = max(auc_w, 1.0 - auc_w)
            sign = "+" if auc_w >= 0.5 else "-"
            uni_aucs.append((c, sign, auc_w_best))
        except Exception:
            pass
    uni_aucs.sort(key=lambda x: -x[2])

    out_df = pd.DataFrame(rows)
    out_df.to_csv(f"{RESULTS}/M23_stage1_summary.csv", index=False)

    # Export per-peptide for best Stage 1 model vs Base 108
    best_row = out_df[~out_df.model.str.endswith("residLen")].sort_values("macro_auroc_8cl", ascending=False).iloc[0]
    best_name = best_row["model"]
    if best_name in per_tables:
        per_out = per_tables["M23_Base_Iface108_ens"][["peptide", "n", "auroc", "auc01"]].rename(
            columns={"auroc": "base108_auroc", "auc01": "base108_auc01"}
        ).merge(
            per_tables[best_name][["peptide", "auroc", "auc01"]].rename(
                columns={"auroc": f"{best_name}_auroc", "auc01": f"{best_name}_auc01"}
            ),
            on="peptide",
        )
        per_out["pep_cluster"] = per_out.peptide.map(pep2cl)
        per_out["is_far_non_a02"] = per_out.peptide.isin(FAR_PEPS)
        per_out.to_csv(f"{RESULTS}/M23_stage1_per_peptide.csv", index=False)

    # Controlled within-HLA regression check for best Stage 1 model
    best_sc = test_preds.get(best_name, sc_comb)
    bw = best_sc[(te.label == 1) | (te.neg_type == "within")]
    X_conf = pd.get_dummies(te_w[["peptide", "va", "vb"]], drop_first=True).astype(float)
    X_conf["la"] = te_w.cdr3a.fillna("").str.len().to_numpy()
    X_conf["lb"] = te_w.cdr3b.str.len().to_numpy()
    Xc = StandardScaler().fit_transform(X_conf.to_numpy())
    lr_best = LogisticRegression(C=1.0, max_iter=1000).fit(np.hstack([Xc, StandardScaler().fit_transform(bw.reshape(-1, 1))]), te_w.label)

    audit = {
        "best_model": best_name,
        "within_hla_coef_controlling_pep_V_len_best": float(lr_best.coef_[0, -1]),
        "spearman_best_vs_len_cdr3a_within": float(spearmanr(bw, te_w.cdr3a.fillna("").str.len())[0]),
        "top_15_univariate_ext_features_within_hla": [{"feature": c, "dir": s, "auroc": a} for c, s, a in uni_aucs[:15]],
    }
    with open(f"{RESULTS}/M23_stage1_audit.json", "w") as fh:
        json.dump(audit, fh, indent=2)

    cols_show = ["model", "cv_macro_auroc", "macro_auroc_14p", "macro_auc01_14p", "macro_auroc_8cl", "macro_auc01_8cl", "macro_auroc_6far", "macro_auc01_6far", "auroc_within", "shortcut_gap"]
    print("\n=== M23 STAGE 1 SUMMARY (sorted by macro_auroc_8cl) ===")
    print(out_df[cols_show].sort_values("macro_auroc_8cl", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nTop univariate M22 features (within-HLA):")
    for c, s, a in uni_aucs[:10]:
        print(f"  {s} {c}: {a:.4f}")
    print(f"\n[m23] done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

