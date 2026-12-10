"""
M20 -- Full 5,000-complex evaluation:
  1. 5-fold unseen-cluster CV inside train (~3,142 complexes, 90 clusters)
  2. Final unseen-peptide evaluation on test (~1,858 complexes, 14 peptides, >=5 edits)
  3. 2-stage funnel (M12b screen -> Stage 2 ensemble)
  4. Identical-subset comparison against all existing sequence baselines.

Reuses M19 objective/evaluation helpers and M12b training-free scorer.
"""
import json
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, "/data/work/dream/src")
from common import RESULTS  # noqa: E402
from m12_contact_potential import score_pairs as m12_score_pairs  # noqa: E402
from m19_ranking_funnel import (  # noqa: E402
    evaluate_two_stage_funnel,
    fit_lambdarank,
    fit_standard_ens,
    fit_toppush_linear,
    macro_metrics,
)

ROOT = "/data/work/dream"
IDX_5K = f"{ROOT}/data/structures/cplx_5k/index.csv"
FE_ENF = f"{ROOT}/data/processed/enfoldx_features_5k.csv"
FE_M12 = f"{ROOT}/data/processed/m12_3d_features_5k.csv"
FE_NMA = f"{ROOT}/data/processed/nma_features_5k.csv"
M12_POT = f"{RESULTS}/m12_potential.npz"


def run_model_spec(tr_df, te_df, cols, kind):
    Xtr = np.nan_to_num(tr_df[cols].to_numpy(np.float64))
    Xte = np.nan_to_num(te_df[cols].to_numpy(np.float64))
    ytr = tr_df.label.to_numpy()
    if kind == "ridge":
        p_r, _, _ = fit_standard_ens(Xtr, ytr, Xte, seed=0)
        return p_r
    if kind == "logloss_ens":
        p_r, p_l, p_rf = fit_standard_ens(Xtr, ytr, Xte, seed=0)
        return (p_r + p_l + p_rf) / 3.0
    if kind == "pairwise_lin":
        return fit_toppush_linear(Xtr, tr_df, Xte, mode="pairwise", l2=0.5, hard_neg_weight=2.0)
    if kind == "asym_toppush_lin":
        return fit_toppush_linear(Xtr, tr_df, Xte, mode="asym_top", tau=2.5, l2=0.5, hard_neg_weight=2.0)
    if kind == "lambdarank":
        return fit_lambdarank(Xtr, tr_df, Xte, seed=0)
    if kind == "asym_rank_ens":
        p_a = fit_toppush_linear(Xtr, tr_df, Xte, mode="asym_top", tau=2.5, l2=0.5, hard_neg_weight=2.0)
        p_lr = fit_lambdarank(Xtr, tr_df, Xte, seed=0)
        _, _, p_rf = fit_standard_ens(Xtr, ytr, Xte, seed=0)
        return (p_a + p_lr + p_rf) / 3.0
    if kind == "hybrid_ens":
        p_r, _, p_rf = fit_standard_ens(Xtr, ytr, Xte, seed=0)
        p_a = fit_toppush_linear(Xtr, tr_df, Xte, mode="asym_top", tau=2.5, l2=0.5, hard_neg_weight=2.0)
        p_lr = fit_lambdarank(Xtr, tr_df, Xte, seed=0)
        return 0.25 * p_r + 0.25 * p_a + 0.25 * p_lr + 0.25 * p_rf
    raise ValueError(kind)


def main():
    t0 = time.time()
    ix = pd.read_csv(IDX_5K)
    fe_enf = pd.read_csv(FE_ENF)
    fe_m12 = pd.read_csv(FE_M12)
    fe_nma = pd.read_csv(FE_NMA)

    d = (
        ix.merge(fe_enf, on="complex_id", how="inner")
        .merge(fe_m12, on="complex_id", how="inner")
        .merge(fe_nma, on="complex_id", how="inner")
    )
    z = np.load(M12_POT, allow_pickle=True)
    pm_chain = {"a": z["pm_a"], "b": z["pm_b"]}
    d["m12b_seq_score"] = m12_score_pairs(d, z["energy"], z["posmap"], pm_chain, mode="paired")

    tr = d[d.split == "train"].reset_index(drop=True)
    te = d[d.split == "test"].reset_index(drop=True)
    print(f"[m20] 5k merged: total={len(d)} (train={len(tr)}, test={len(te)})", flush=True)
    print(d.groupby(["split", "neg_type"]).size().to_string())

    s0_cols = sorted(c for c in fe_enf.columns if c.startswith("s0_"))
    enf_cols = sorted(c for c in fe_enf.columns if c.startswith(("mean_", "std_")))
    nma_cols = sorted(c for c in fe_nma.columns if c.startswith(("mean_", "std_")) and "has_5A_contact" not in c)
    m12_cols = sorted(c for c in fe_m12.columns if c.startswith(("mean_", "std_")))

    compact_bases_enf = [
        "iptm", "chain_pair_iptm_A_P", "chain_pair_iptm_B_P",
        "avg_pae_interaction_cdr3a_P", "avg_pae_interaction_cdr3b_P",
        "avg_contact_probs_cdr3a_P", "avg_contact_probs_cdr3b_P", "avg_plddt_P",
    ]
    compact_bases_m12 = [
        "m12_3d_cdr3_paired_sum", "m12_3d_cdr3_mean", "m12_3d_cdr3_norm",
        "m12_3d_cdr3_posw", "m12_3d_cdr3_min", "m12_3d_ncont_cdr3b",
    ]
    compact_bases_nma = [
        "nma_lam1", "nma_dlam1", "nma_bound_msf_iface",
        "nma_dmsf_iface_mean", "nma_rel_dmsf_iface_mean", "nma_shear_normal_ratio",
    ]
    compact_cols = [
        f"{p}_{b}" for b in compact_bases_enf + compact_bases_m12 + compact_bases_nma for p in ("mean", "std")
        if f"{p}_{b}" in d.columns
    ]

    # ---- 1. Zero-parameter / univariate consistency baselines on test
    te_rows = []
    zeroshot = [
        ("M12b_seq_contact_potential", te["m12b_seq_score"].to_numpy()),
        ("Z_neg_std_chain_pair_iptm_B_P", -te["std_chain_pair_iptm_B_P"].to_numpy()),
        ("Z_neg_std_chain_pair_iptm_A_P", -te["std_chain_pair_iptm_A_P"].to_numpy()),
        ("Z_neg_std_iptm", -te["std_iptm"].to_numpy()),
        ("Z_neg_std_nma_shear_normal", -te["std_nma_shear_normal_ratio"].to_numpy()),
        ("Z_mean_iptm", te["mean_iptm"].to_numpy()),
    ]
    for name, sc in zeroshot:
        met, _ = macro_metrics(te, sc)
        met["model"] = name
        met["n_features"] = 0
        te_rows.append(met)

    # ---- 2. Supervised models: 5-fold unseen-cluster CV on train + full train->test
    specs = [
        ("M13a_single_structure", s0_cols, "ridge"),
        ("M13b_enfoldx_ridge", enf_cols, "ridge"),
        ("M13c_enfoldx_ensemble", enf_cols, "logloss_ens"),
        ("M17b_enfoldx_nma_ens", enf_cols + nma_cols, "logloss_ens"),
        ("M17c_all_ens", enf_cols + nma_cols + m12_cols, "logloss_ens"),
        ("M17d_compact_physics_ens", compact_cols, "logloss_ens"),
        ("M19_enf212_pairwise_lin", enf_cols, "pairwise_lin"),
        ("M19_enf_nma_hybrid_ens", enf_cols + nma_cols, "hybrid_ens"),
        ("M19_all_asym_rank_ens", enf_cols + nma_cols + m12_cols + ["m12b_seq_score"], "asym_rank_ens"),
        ("M19_all_hybrid_ens", enf_cols + nma_cols + m12_cols + ["m12b_seq_score"], "hybrid_ens"),
        ("M19_compact_hybrid_ens", compact_cols + ["m12b_seq_score"], "hybrid_ens"),
    ]

    cv_rows = []
    test_scores = {}
    for name, cols, kind in specs:
        # 5-fold unseen-cluster OOF CV inside train
        oof = np.zeros(len(tr), dtype=float)
        for fold in range(5):
            va_m = (tr.cv_fold == fold).to_numpy()
            tr_f = tr[~va_m].reset_index(drop=True)
            va_f = tr[va_m].reset_index(drop=True)
            oof[va_m] = run_model_spec(tr_f, va_f, cols, kind)
        cv_met, _ = macro_metrics(tr, oof)
        cv_met["model"] = name
        cv_met["n_features"] = len(cols)
        cv_rows.append(cv_met)

        # Full train -> unseen test
        sc = run_model_spec(tr, te, cols, kind)
        test_scores[name] = sc
        met, per = macro_metrics(te, sc)
        met["model"] = name
        met["n_features"] = len(cols)
        te_rows.append(met)

        per.to_csv(f"{RESULTS}/M20_5k_{name}_per_peptide.csv", index=False)
        pd.DataFrame({
            "complex_id": te.complex_id, "peptide": te.peptide, "hla": te.hla,
            "label": te.label, "neg_type": te.neg_type, "score": sc,
        }).to_csv(f"{RESULTS}/M20_5k_{name}_predictions.csv.gz", index=False)

    cv_df = pd.DataFrame(cv_rows)[
        ["model", "n_features", "macro_auroc", "macro_auroc_lo", "macro_auroc_hi",
         "macro_auc01", "auroc_all", "auroc_within", "auroc_across", "shortcut_gap"]
    ]
    te_df = pd.DataFrame(te_rows)[
        ["model", "n_features", "macro_auroc", "macro_auroc_lo", "macro_auroc_hi",
         "macro_auc01", "auroc_all", "auroc_within", "auroc_across", "shortcut_gap"]
    ]
    cv_df.to_csv(f"{RESULTS}/M20_5k_cv_summary.csv", index=False)
    te_df.to_csv(f"{RESULTS}/M20_5k_test_summary.csv", index=False)

    print("\n=== 5K TRAIN 5-FOLD UNSEEN-CLUSTER CV (sorted by macro_auc01) ===")
    print(cv_df.sort_values("macro_auc01", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== 5K UNSEEN TEST (n=%d, 14 peptides, sorted by macro_auc01) ===" % len(te))
    print(te_df.sort_values("macro_auc01", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ---- 3. 2-Stage Funnel on 5k test (pick Stage-2 by best 5-fold CV macro_auc01, zero test peeking!)
    best_cv_row = cv_df.sort_values("macro_auc01", ascending=False).iloc[0]
    s2_name = best_cv_row["model"]
    fdf = evaluate_two_stage_funnel(
        te, te["m12b_seq_score"].to_numpy(), test_scores[s2_name],
        tr_stage1=tr["m12b_seq_score"].to_numpy(),
    )
    fdf.to_csv(f"{RESULTS}/M20_5k_funnel_summary.csv", index=False)
    print(f"\n=== 5K 2-STAGE FUNNEL (Stage 1: M12b -> CV-selected Stage 2: {s2_name}) ===")
    print(fdf.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ---- 4. Rescore earlier sequence baselines on the exact same 5k test complexes
    te_key = te[["complex_id", "clone_id", "peptide", "hla", "cdr3a", "cdr3b", "label", "neg_type"]].copy()
    comp = [dict(model=r["model"], **{k: r[k] for k in ("macro_auroc", "macro_auc01", "auroc_all", "auroc_within", "auroc_across", "shortcut_gap")})
            for _, r in te_df.iterrows()]
    for f in sorted(os.listdir(RESULTS)):
        if not f.endswith("_predictions.csv.gz") or f.startswith(("M13", "M15", "M17", "M20")):
            continue
        bname = f[:-len("_predictions.csv.gz")]
        p = pd.read_csv(f"{RESULTS}/{f}")
        if "cdr3a" in p.columns:
            p["cdr3a"] = p.cdr3a.fillna("")
        if not {"peptide", "label", "cdr3a", "cdr3b"}.issubset(p.columns):
            continue
        scol = "score" if "score" in p.columns else p.columns[-1]
        jcols = ["peptide", "hla", "cdr3a", "cdr3b", "label", "neg_type"]
        p_dedup = p[jcols + [scol]].drop_duplicates(subset=jcols)
        m = te_key.merge(p_dedup, on=jcols, how="inner").drop_duplicates(subset=["complex_id"])
        if len(m) < 0.8 * len(te_key) or m.label.nunique() < 2:
            continue
        met, _ = macro_metrics(m, m[scol].to_numpy())
        comp.append(dict(model=bname, **{k: met.get(k) for k in ("macro_auroc", "macro_auc01", "auroc_all", "auroc_within", "auroc_across", "shortcut_gap")}))
    cdf = pd.DataFrame(comp).sort_values("macro_auroc", ascending=False)
    cdf.to_csv(f"{RESULTS}/M20_5k_subset_comparison.csv", index=False)
    print("\n=== 5K IDENTICAL-SUBSET COMPARISON (sorted by macro_auroc) ===")
    print(cdf.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\n[m20] total elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

