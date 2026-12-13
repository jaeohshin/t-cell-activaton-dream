"""
M33 (Stage 4) -- Joint Multi-Engine 5K VDJdb Model (Boltz-2 + Protenix-v2 + AF3+MMseqs2):
  1. Loads full 5K Boltz-2 HLA-only M32b_PlusMD5 features (train=3,139, test=1,857).
  2. Merges Protenix-v2+MMseqs2 train+test features (and AF3+MMseqs2 train+test when ready).
  3. Engineers cross-engine consensus/disagreement & MD asymmetry features (zero test leakage).
  4. Evaluates strictly via:
       - 5-Fold Unseen-Cluster CV inside Train (3,139 pairs)
       - Held-out Unseen Test (1,857 pairs across 14 peptides, 8 clusters, 6-Far, Raw/McClish AUC0.1, _residLen, shortcut_gap)
  5. Compares fixed model families with fold-local feature selection and saved predictions.
     No ESM ablation; no new folding. Test set has been examined previously.
"""
import argparse
import json
from pathlib import Path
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
from lightgbm import LGBMClassifier
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNClassifier

sys.path.insert(0, "/data/work/dream/src")
from evaluate_vdjdb_test1858_3engines import AF3_1858_CSV, PT2_1858_CSV, record_eval as base_record_eval  # noqa: E402
from m23_stage1_eval import FE_EXT, FE_NMA, IDX_5K, evaluate_all_axes, fit_ens  # noqa: E402
from m29b_compact_check import pick_top_k_within  # noqa: E402
from m30_roadmap3_diff_compact import fit_within_diff_linear  # noqa: E402
from fold_feature_selection import select_compact_within_features
from m32_tabpfn_md_nonlinear import (  # noqa: E402
    DEVICE,
    FE_M27,
    FE_M28,
    FE_TAPAS,
    engineer_md_asymmetry_features,
    fit_rank_mlp_gpu,
    mcclish,
    rank_norm,
)

ROOT = "/data/work/dream"
PT2_TR_CSV = f"{ROOT}/immrep25/results/vdjdb_pt2_train3139_features.csv"
AF3_TR_CSV = f"{ROOT}/immrep25/results/vdjdb_af3_mmseqs_train3139_features.csv"
ESM_CACHE = f"{ROOT}/data/processed/emb_esm2_t33_650M_UR50D"


ARTIFACT = Path(ROOT) / "runs/final_3engine"
CV_ROWS = []

def record_eval(rows, name, te, pep2cl, scores):
    if not np.isfinite(scores).all():
        raise ValueError(f"Nonfinite predictions: {name}")
    ARTIFACT.mkdir(parents=True, exist_ok=True)
    safe = name.replace(" ", "_").replace("/", "_")
    pd.DataFrame({"complex_id": te.complex_id, "label": te.label, "score": scores}).to_csv(
        ARTIFACT / (safe + "_scores.csv"), index=False)
    base_record_eval(rows, name, te, pep2cl, scores)
    pd.DataFrame(rows).to_csv(ARTIFACT / "partial_summary.csv", index=False)

def fold_rank(scores, tr):
    result = np.zeros(len(tr))
    for fold in sorted(tr.cv_fold.unique()):
        mask = (tr.cv_fold == fold).to_numpy()
        result[mask] = rank_norm(scores[mask])
    return result


def save_cv(name, tr, scores):
    row = evaluate_all_axes(name, tr, scores, dict(zip(tr.peptide, tr.pep_cluster)))[0]
    CV_ROWS.append(row)
    pd.DataFrame(CV_ROWS).to_csv(ARTIFACT / "cv_summary.csv", index=False)


def engineer_pt2_and_cross_features(df: pd.DataFrame, has_pt2: bool, has_af3: bool) -> tuple[pd.DataFrame, list[str]]:
    added = {}
    if has_pt2:
        added["pt2_eng_pae_a_minus_b"] = df["pt2_mean_pae_min_trapep"] - df["pt2_mean_pae_min_trbpep"]
        added["pt2_eng_dist_x_gpde_std"] = df["pt2_std_cdr3_pep_min_dist"] * df["pt2_std_gpde_tcrpep"]
        added["pt2_eng_dock_minus_sb"] = df["pt2_mean_docked"] - 0.1 * df["pt2_mean_tcr_pmhc_salt_bridges_45a"]
        added["pt2_eng_conf_over_gpde"] = df["pt2_mean_iptm_tcrpmhc"] / (df["pt2_max_gpde_tcrpmhc"] + 1.0)
        # Cross-engine Boltz2 vs Protenix-v2 consensus/disagreement
        added["x_angle_diff_bz_pt2"] = np.abs(df["tapas_mean_tcr_over_peptide_angle_proxy"] - df["pt2_mean_crossing_angle"])
        added["x_dist_diff_bz_pt2"] = np.abs(df["tapas_mean_cdr3_all_pep_min_dist"] - df["pt2_mean_cdr3_pep_min_dist"])
        added["x_dock_consensus_bz_pt2"] = (
            (df["tapas_mean_cdr3_all_pep_min_dist"] <= 5.0).astype(float)
            + df["pt2_mean_docked"]
        )
        added["x_hbond_sum_bz_pt2"] = df["mean_hbonds_tcr_P"] + df["pt2_mean_tcr_pmhc_hbonds_35a"]

    if has_af3:
        added["af3_eng_conf_ratio_sb"] = df["af3_mean_iptm_tcrpmhc_mean"] / (1.0 + df["af3_max_tcr_pmhc_salt_bridges_45a"])
        added["af3_eng_conf_contact_retention"] = (
            df["af3_min_cdr3_all_pep_confident_residue_contacts_5a"]
            / (df["af3_max_cdr3_all_pep_residue_contacts_5a"] + 1.0)
        )
        added["x_angle_diff_bz_af3"] = np.abs(
            df["tapas_mean_tcr_over_peptide_angle_proxy"] - df["af3_mean_tcr_over_peptide_angle_proxy"]
        )

    if has_pt2 and has_af3:
        added["x_angle_diff_af3_pt2"] = np.abs(df["af3_mean_tcr_over_peptide_angle_proxy"] - df["pt2_mean_crossing_angle"])
        added["x_hbond_consensus_af3_pt2"] = 0.5 * (df["af3_mean_tcr_pmhc_hbonds_35a"] + df["pt2_mean_tcr_pmhc_hbonds_35a"])
        added["x_sb_max_af3_pt2"] = np.maximum(df["af3_max_tcr_pmhc_salt_bridges_45a"], df["pt2_max_tcr_pmhc_salt_bridges_45a"])
        added["x_pae_min_consensus"] = np.maximum(df["af3_mean_pae_min_tcrpep"], df["pt2_mean_pae_min_tcrpep"])

    add_df = pd.DataFrame(added, index=df.index)
    return pd.concat([df, add_df], axis=1), sorted(added.keys())


def select_engine_cols(tr_df, cols, max_k=14, max_len_r=0.25):
    tr_w = tr_df[(tr_df.label == 1) | (tr_df.neg_type == "within")].reset_index(drop=True)
    tr_len = (tr_w.cdr3a.fillna("").str.len() + tr_w.cdr3b.fillna("").str.len()).to_numpy()
    clean = []
    for c in cols:
        if c not in tr_w.columns:
            continue
        v = tr_w[c].to_numpy(float)
        if np.isnan(v).mean() > 0.2 or np.nanstd(v) < 1e-10:
            continue
        v_imp = np.where(np.isfinite(v), v, np.nanmedian(v))
        if abs(spearmanr(v_imp, tr_len)[0]) < max_len_r:
            clean.append(c)
    chosen, _ = select_compact_within_features(tr_df, clean, k=max_k)
    return chosen


def fit_and_eval_head(name, tr, te, cols, rows, pep2cl, use_mlp=False, selector=None):
    tr_w = tr[(tr.label == 1) | (tr.neg_type == "within")].reset_index(drop=True)
    cols = [c for c in cols if c in tr.columns and c in te.columns]

    selected = {"full_train": cols}
    # Fold-safe median imputation fit strictly on train
    med = np.nanmedian(tr[cols].to_numpy(np.float64), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)

    def _imp(sub):
        X = sub[cols].to_numpy(np.float64)
        for j in range(X.shape[1]):
            m = ~np.isfinite(X[:, j])
            if m.any():
                X[m, j] = med[j]
        return X

    Xtr_all = _imp(tr)
    Xtr_w = _imp(tr_w)
    ytr_w = tr_w.label.to_numpy(int)
    Xte = _imp(te)

    # 5-Fold Unseen-Cluster CV inside Train
    oof_lin = np.zeros(len(tr))
    oof_tpf = np.zeros(len(tr))
    ckpt = "/data/work/dream/env/tabpfn/ckpt/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt"
    for fold in sorted(tr.cv_fold.unique()):
        m_tr = (tr.cv_fold != fold).to_numpy()
        m_va = ~m_tr
        ftr = tr.loc[m_tr].reset_index(drop=True)
        ftr_w = ftr[(ftr.label == 1) | (ftr.neg_type == "within")].reset_index(drop=True)
        fcols = selector(ftr) if selector else cols
        selected[str(fold)] = fcols
        print(f"[{name}] fold {fold}, {len(fcols)} features", flush=True)
        fmed = np.nanmedian(ftr[fcols].to_numpy(np.float64), axis=0)
        fmed = np.where(np.isfinite(fmed), fmed, 0.0)
        fX_all = np.where(np.isfinite(ftr[fcols].to_numpy(np.float64)), ftr[fcols].to_numpy(np.float64), fmed)
        fX_w = np.where(np.isfinite(ftr_w[fcols].to_numpy(np.float64)), ftr_w[fcols].to_numpy(np.float64), fmed)
        fX_va = np.where(np.isfinite(tr.loc[m_va, fcols].to_numpy(np.float64)), tr.loc[m_va, fcols].to_numpy(np.float64), fmed)
        fy_w = ftr_w.label.to_numpy(int)
        pr, ph, prf = fit_ens(fX_w, fy_w, fX_va, seed=0)
        p_diff = fit_within_diff_linear(fX_all, ftr, fX_va, l2=3.0, top_push_w=0.4)
        oof_lin[m_va] = 0.25 * pr + 0.25 * ph + 0.25 * prf + 0.25 * p_diff
        fsc = StandardScaler().fit(fX_w)
        ftpf = TabPFNClassifier(model_path=ckpt, device=DEVICE, n_estimators=2)
        ftpf.fit(fsc.transform(fX_w), fy_w)
        oof_tpf[m_va] = ftpf.predict_proba(fsc.transform(fX_va))[:, 1]

    cv_lin = evaluate_all_axes(name + "_CV", tr, oof_lin, dict(zip(tr.peptide, tr.pep_cluster)))[0]["macro_auroc_8cl"]
    cv_blend = evaluate_all_axes(
        name + "_CVb", tr, 0.5 * fold_rank(oof_lin, tr) + 0.5 * fold_rank(oof_tpf, tr), dict(zip(tr.peptide, tr.pep_cluster))
    )[0]["macro_auroc_8cl"]
    print(f"[{name}] 5-Fold CV 8cl: LinearRank={cv_lin:.3f}, Blend50={cv_blend:.3f}", flush=True)

    save_cv(name + "__LinearRank", tr, oof_lin)
    save_cv(name + "__TabPFN", tr, oof_tpf)
    save_cv(name + "__Blend50", tr, .5 * fold_rank(oof_lin, tr) + .5 * fold_rank(oof_tpf, tr))
    # Full Train -> Unseen Test
    pr, ph, prf = fit_ens(Xtr_w, ytr_w, Xte, seed=0)
    p_diff = fit_within_diff_linear(Xtr_all, tr, Xte, l2=3.0, top_push_w=0.4)
    p_lin = 0.25 * pr + 0.25 * ph + 0.25 * prf + 0.25 * p_diff

    sc = StandardScaler().fit(Xtr_w)
    tpf = TabPFNClassifier(model_path=ckpt, device=DEVICE, n_estimators=8)
    tpf.fit(sc.transform(Xtr_w), ytr_w)
    p_tpf = tpf.predict_proba(sc.transform(Xte))[:, 1]
    p_blend = 0.5 * rank_norm(p_lin) + 0.5 * rank_norm(p_tpf)

    record_eval(rows, f"{name}__LinearRank (CV={cv_lin:.3f})", te, pep2cl, p_lin)
    record_eval(rows, f"{name}__TabPFN", te, pep2cl, p_tpf)
    record_eval(rows, f"{name}__Blend50 (CV={cv_blend:.3f})", te, pep2cl, p_blend)

    artifact = Path(ROOT) / "runs/final_3engine"
    artifact.mkdir(parents=True, exist_ok=True)
    (artifact / (name + "_features.json")).write_text(json.dumps(selected, indent=2))
    pd.DataFrame({"complex_id": tr.complex_id, "fold": tr.cv_fold, "label": tr.label,
                  "lin": oof_lin, "tpf": oof_tpf}).to_csv(artifact / (name + "_oof.csv"), index=False)
    pd.DataFrame({"complex_id": te.complex_id, "label": te.label, "lin": p_lin,
                  "tpf": p_tpf, "blend": p_blend}).to_csv(artifact / (name + "_test.csv"), index=False)
    preds = {"oof_lin": oof_lin, "oof_tpf": oof_tpf, "lin": p_lin, "tpf": p_tpf, "blend": p_blend, "cv_lin": cv_lin, "cv_blend": cv_blend}
    if use_mlp:
        p_mlp = fit_rank_mlp_gpu(Xtr_all, tr, Xte, hidden=48, l2=1e-2, epochs=260, lr=3e-3, seed=0)
        lgb = LGBMClassifier(
            n_estimators=250, learning_rate=0.03, max_depth=3, num_leaves=7,
            min_child_samples=25, subsample=0.8, colsample_bytree=0.7,
            reg_lambda=5.0, random_state=42, verbose=-1, n_jobs=8,
        ).fit(sc.transform(Xtr_w), ytr_w)
        p_gbdt = lgb.predict_proba(sc.transform(Xte))[:, 1]
        p_4h = 0.35 * rank_norm(p_lin) + 0.30 * rank_norm(p_tpf) + 0.20 * rank_norm(p_gbdt) + 0.15 * rank_norm(p_mlp)
        record_eval(rows, f"{name}__4HeadBlend", te, pep2cl, p_4h)
        preds["4head"] = p_4h
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-csv", default=f"{ROOT}/results/M33_final_3engine_summary.csv")
    args = ap.parse_args()

    ARTIFACT.mkdir(parents=True, exist_ok=True)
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

    has_pt2 = os.path.exists(PT2_TR_CSV) and os.path.exists(PT2_1858_CSV)
    has_af3 = os.path.exists(AF3_TR_CSV) and os.path.exists(AF3_1858_CSV)

    pt2_raw_cols, af3_raw_cols = [], []
    if has_pt2:
        pt2_all = pd.concat([pd.read_csv(PT2_TR_CSV), pd.read_csv(PT2_1858_CSV)], ignore_index=True)
        pt2_raw_cols = [c for c in pt2_all.columns if c != "complex_id"]
        d = d.merge(pt2_all, on="complex_id", how="inner", validate="one_to_one")
    if has_af3:
        af3_all = pd.concat([pd.read_csv(AF3_TR_CSV), pd.read_csv(AF3_1858_CSV)], ignore_index=True)
        af3_raw_cols = [c for c in af3_all.columns if c != "complex_id"]
        d = d.merge(af3_all, on="complex_id", how="inner", validate="one_to_one")

    if not (has_pt2 and has_af3):
        raise ValueError("Final evaluation requires both AF3 and PT2 train/test features")
    d, x_cols = engineer_pt2_and_cross_features(d, has_pt2=has_pt2, has_af3=has_af3)

    tr = d[d.split == "train"].reset_index(drop=True)
    te = d[d.split == "test"].reset_index(drop=True)
    assert len(tr) == 3139 and len(te) == 1857, (len(tr), len(te))
    assert d.complex_id.is_unique
    assert not set(tr.peptide) & set(te.peptide)
    assert tr.groupby("pep_cluster").cv_fold.nunique().max() == 1
    pep2cl = dict(zip(te.peptide, te.pep_cluster))
    print(f"Loaded M33 dataset: train={len(tr)}, test={len(te)}, has_pt2={has_pt2}, has_af3={has_af3}")

    # Baseline Boltz-2 M32b feature selection strictly on Train
    m28_std_cols = sorted(c for c in fe_m28.columns if c.startswith("std_"))
    m27_cols = sorted(c for c in fe_m27.columns if c != "complex_id")
    ext_clean = sorted(
        c for c in fe_ext.columns
        if c != "complex_id" and not any(k in c for k in ("conf_score", "complex_iplddt", "complex_ipde", "complex_pde"))
    )
    tapas_ens_no_max = sorted(c for c in fe_tapas.columns if c != "complex_id" and not c.startswith("tapas_max_"))

    def cached_selector(func):
        cache = {}
        def select(fit):
            key = tuple(fit.complex_id)
            if key not in cache:
                cache[key] = func(fit)
            return cache[key]
        return select

    @cached_selector
    def boltz_selector(fit):
        cols = list(ext_clean)
        cols += pick_top_k_within(fit, m27_cols, 6)
        cols += pick_top_k_within(fit, m28_std_cols, 5)
        cols += select_compact_within_features(fit, tapas_ens_no_max, k=12)[0]
        fw = fit[(fit.label == 1) | (fit.neg_type == "within")]
        lengths = (fw.cdr3a.fillna("").str.len() + fw.cdr3b.fillna("").str.len()).to_numpy()
        clean = [c for c in md_cols if abs(spearmanr(np.nan_to_num(fw[c]), lengths)[0]) < .25]
        cols += pick_top_k_within(fit, clean, 5)
        return sorted(set(cols))

    @cached_selector
    def pt2_selector(fit):
        return select_engine_cols(fit, pt2_raw_cols, max_k=14)

    @cached_selector
    def af3_selector(fit):
        return select_engine_cols(fit, af3_raw_cols, max_k=14)

    # Two-engine ablation must exclude every AF3-dependent cross feature.
    pt2_x_cols = [c for c in x_cols if "af3" not in c and c != "x_pae_min_consensus"]
    def joint2_selector(fit):
        return sorted(set(boltz_selector(fit) + pt2_selector(fit) + select_engine_cols(fit, pt2_x_cols, max_k=6)))

    def joint3_selector(fit):
        return sorted(set(boltz_selector(fit) + pt2_selector(fit) + af3_selector(fit) + select_engine_cols(fit, x_cols, max_k=8)))

    boltz_cols = boltz_selector(tr)

    rows = []
    bz_res = fit_and_eval_head("M32b_BoltzOnly", tr, te, boltz_cols, rows, pep2cl, use_mlp=False, selector=boltz_selector)

    pt2_res = None
    if has_pt2:
        pt2_sel = select_engine_cols(tr, pt2_raw_cols, max_k=14, max_len_r=0.25)
        print(f"Selected {len(pt2_sel)} PT2 len-clean features: {pt2_sel}")
        pt2_res = fit_and_eval_head("M33_PT2_Supervised", tr, te, pt2_sel, rows, pep2cl, use_mlp=False, selector=pt2_selector)

        x_sel = select_engine_cols(tr, pt2_x_cols, max_k=6, max_len_r=0.25)
        joint_bz_pt2 = sorted(set(boltz_cols + pt2_sel + x_sel))
        print(f"Joint Boltz+PT2 features: {len(joint_bz_pt2)} (x_sel={x_sel})")
        j_bz_pt2_res = fit_and_eval_head("M33_Joint_Boltz_PT2", tr, te, joint_bz_pt2, rows, pep2cl, use_mlp=True, selector=joint2_selector)

        # Late fusion: Boltz LinearRank + Supervised PT2 vs ZeroShot PT2
        pt2_zs = 0.25 * (
            rank_norm(np.nan_to_num(te["pt2_mean_iptm_tcrpmhc"].to_numpy(float)))
            + rank_norm(-np.nan_to_num(te["pt2_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
            + rank_norm(-np.nan_to_num(te["pt2_mean_gpde_tcrpmhc"].to_numpy(float), nan=10.0))
            + rank_norm(np.nan_to_num(te["pt2_mean_tcr_pmhc_hbonds_35a"].to_numpy(float)))
        )
        record_eval(
            rows,
            "M33_LateFuse_BoltzLin_PT2SupLin",
            te,
            pep2cl,
            0.5 * rank_norm(bz_res["lin"]) + 0.5 * rank_norm(pt2_res["lin"]),
        )
        record_eval(
            rows,
            "M33_LateFuse_BoltzLin_PT2SupBlend_PT2ZS",
            te,
            pep2cl,
            0.4 * rank_norm(bz_res["lin"]) + 0.3 * rank_norm(pt2_res["blend"]) + 0.3 * rank_norm(pt2_zs),
        )

    if has_af3:
        af3_sel = select_engine_cols(tr, af3_raw_cols, max_k=14, max_len_r=0.25)
        print(f"Selected {len(af3_sel)} AF3 len-clean features: {af3_sel}")
        af3_res = fit_and_eval_head("M33_AF3_Supervised", tr, te, af3_sel, rows, pep2cl, use_mlp=False, selector=af3_selector)
        x_all_sel = select_engine_cols(tr, x_cols, max_k=8, max_len_r=0.25)
        joint_all = sorted(set(boltz_cols + (pt2_sel if has_pt2 else []) + af3_sel + x_all_sel))
        j_all_res = fit_and_eval_head("M33_Joint_All3Engines", tr, te, joint_all, rows, pep2cl, use_mlp=True, selector=joint3_selector)
        if has_pt2:
            record_eval(
                rows,
                "M33_LateFuse_3Engine_SupLin",
                te,
                pep2cl,
                (rank_norm(bz_res["lin"]) + rank_norm(pt2_res["lin"]) + rank_norm(af3_res["lin"])) / 3.0,
            )
            record_eval(
                rows,
                "M33_LateFuse_3Engine_SupBlend",
                te,
                pep2cl,
                (rank_norm(bz_res["blend"]) + rank_norm(pt2_res["blend"]) + rank_norm(af3_res["blend"])) / 3.0,
            )

    if has_pt2 and has_af3:
        oof_late = sum(fold_rank(r["oof_lin"], tr) for r in [bz_res, pt2_res, af3_res]) / 3
        oof_blend = sum(.5 * fold_rank(r["oof_lin"], tr) + .5 * fold_rank(r["oof_tpf"], tr)
                        for r in [bz_res, pt2_res, af3_res]) / 3
        save_cv("M33_LateFuse_3Engine_SupLin", tr, oof_late)
        save_cv("M33_LateFuse_3Engine_SupBlend", tr, oof_blend)
    cv_table = pd.DataFrame(CV_ROWS).sort_values("macro_auroc_8cl", ascending=False)
    (ARTIFACT / "cv_selection.json").write_text(json.dumps({
        "criterion": "training OOF macro_auroc_8cl", "selected": cv_table.iloc[0]["model"],
        "note": "Previously examined test set; no confirmatory claim. 4HeadBlend has no OOF and is not selectable."
    }, indent=2))
    res_df = pd.DataFrame(rows)
    res_df.to_csv(args.out_csv, index=False)
    cols_show = [
        "model", "macro_auroc_14p", "macro_auroc_8cl", "macro_auc01_8cl",
        "mc_auc01_8cl", "macro_auroc_6far", "mc_auc01_6far", "auroc_within", "shortcut_gap",
    ]
    print("\n=== M33 Multi-Engine Results (n=3,139 Train -> n=1,857 Unseen Test) ===")
    print(res_df[cols_show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
