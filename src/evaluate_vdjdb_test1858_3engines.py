"""
Stage 1 Full Unseen Test Evaluation across VDJdb cplx_5k test set (n=1,857):
  - Boltz-2 HLA-only M32b_PlusMD5 (LinearRank, TabPFN_V2, Blend50; trained strictly on 3,139 train pairs)
  - AF3 + MMseqs2 (Zero-Shot composites & individual physics/confidence axes)
  - Protenix-v2 + MMseqs2 (when vdjdb_pt2_test1858_features.csv is available)
  - Cross-Engine Zero-Shot Stacking (Boltz2 + AF3, Boltz2 + PT2, Boltz2 + AF3 + PT2)
  - Full reporting across 14-Peptide, 8-Cluster, 6-Far, Raw AUC0.1, McClish AUC0.1, _residLen, & shortcut_gap
"""
import argparse
import os
import sys
import warnings

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("SKRUB_DATA_DIRECTORY", "/tmp/skrub_data")
os.environ.setdefault("XDG_DATA_HOME", "/tmp/xdg_data")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNClassifier

sys.path.insert(0, "/data/work/dream/src")
from m23_stage1_eval import (  # noqa: E402
    FE_EXT,
    FE_NMA,
    IDX_5K,
    evaluate_all_axes,
    fit_ens,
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

ROOT = "/data/work/dream"
AF3_1858_CSV = f"{ROOT}/immrep25/results/vdjdb_af3_test1858_mmseqs_features.csv"
PT2_1858_CSV = f"{ROOT}/immrep25/results/vdjdb_pt2_test1858_features.csv"


def compute_boltz_m32b_test_preds():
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

    m28_std_cols = sorted(c for c in fe_m28.columns if c.startswith("std_"))
    m27_cols = sorted(c for c in fe_m27.columns if c != "complex_id")
    ext_clean = sorted(
        c for c in fe_ext.columns
        if c != "complex_id" and not any(k in c for k in ("conf_score", "complex_iplddt", "complex_ipde", "complex_pde"))
    )
    tapas_ens_no_max = sorted(c for c in fe_tapas.columns if c != "complex_id" and not c.startswith("tapas_max_"))

    cols = list(ext_clean)
    cols.extend(pick_top_k_within(tr, m27_cols, 6))
    cols.extend(pick_top_k_within(tr, m28_std_cols, 5))
    chosen, _ = select_compact_within_features(tr, tapas_ens_no_max, k=12)
    cols.extend(chosen)

    tr_w = tr[(tr.label == 1) | (tr.neg_type == "within")].reset_index(drop=True)
    tr_len = (tr_w.cdr3a.fillna("").str.len() + tr_w.cdr3b.fillna("").str.len()).to_numpy()
    md_clean = [c for c in md_cols if abs(spearmanr(np.nan_to_num(tr_w[c]), tr_len)[0]) < 0.25]
    cols.extend(pick_top_k_within(tr, md_clean, 5))
    cols = sorted(set(cols))

    Xtr_all = np.nan_to_num(tr[cols].to_numpy(np.float64))
    Xtr_w = np.nan_to_num(tr_w[cols].to_numpy(np.float64))
    ytr_w = tr_w.label.to_numpy(int)
    Xte = np.nan_to_num(te[cols].to_numpy(np.float64))

    pr, ph, prf = fit_ens(Xtr_w, ytr_w, Xte, seed=0)
    p_diff = fit_within_diff_linear(Xtr_all, tr, Xte, l2=3.0, top_push_w=0.4)
    p_lin = 0.25 * pr + 0.25 * ph + 0.25 * prf + 0.25 * p_diff

    sc = StandardScaler().fit(Xtr_w)
    ckpt = "/data/work/dream/env/tabpfn/ckpt/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt"
    tpf = TabPFNClassifier(model_path=ckpt, device=DEVICE, n_estimators=8)
    tpf.fit(sc.transform(Xtr_w), ytr_w)
    p_tpf = tpf.predict_proba(sc.transform(Xte))[:, 1]
    p_blend = 0.5 * rank_norm(p_lin) + 0.5 * rank_norm(p_tpf)
    return te, p_lin, p_tpf, p_blend


def record_eval(rows, name, te, pep2cl, scores):
    s = np.nan_to_num(np.asarray(scores, float), nan=0.5)
    r, _ = evaluate_all_axes(
        name, te, s, pep2cl,
        extra={
            "mc_auc01_8cl": mcclish(0.0),
            "mc_auc01_6far": mcclish(0.0),
        },
    )
    r["mc_auc01_8cl"] = mcclish(r["macro_auc01_8cl"])
    r["mc_auc01_6far"] = mcclish(r["macro_auc01_6far"])
    rows.append(r)

    res = residualize_within_peptide(te, s)
    rr, _ = evaluate_all_axes(name + "_residLen", te, res, pep2cl)
    rr["mc_auc01_8cl"] = mcclish(rr["macro_auc01_8cl"])
    rr["mc_auc01_6far"] = mcclish(rr["macro_auc01_6far"])
    rows.append(rr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--af3-csv", default=AF3_1858_CSV)
    ap.add_argument("--pt2-csv", default=PT2_1858_CSV)
    ap.add_argument("--out-csv", default=f"{ROOT}/results/vdjdb_test1858_3engines_eval.csv")
    args = ap.parse_args()

    te, p_bl, p_tpf, p_blend = compute_boltz_m32b_test_preds()
    pep2cl = dict(zip(te.peptide, te.pep_cluster))
    rows = []

    record_eval(rows, "Boltz2_M32b_PlusMD5__LinearRank", te, pep2cl, p_bl)
    record_eval(rows, "Boltz2_M32b_PlusMD5__Blend50", te, pep2cl, p_blend)

    r_bl = rank_norm(p_bl)
    r_bb = rank_norm(p_blend)

    af3_zs = None
    if os.path.exists(args.af3_csv):
        af3 = pd.read_csv(args.af3_csv)
        m = te[["complex_id"]].merge(af3, on="complex_id", how="left")
        print(f"AF3 matched {m['af3_mean_iptm'].notna().sum()}/{len(te)} test complexes")
        pos_m = m[te.label.to_numpy() == 1]
        neg_m = m[(te.label.to_numpy() == 0) & (te.neg_type.to_numpy() == "within")]
        print(
            f"AF3+MMseqs2 pDockQ2_pmhc med: Pos={pos_m['af3_mean_pdockq2_pmhc'].median():.3f} "
            f"vs Within-Neg={neg_m['af3_mean_pdockq2_pmhc'].median():.3f}"
        )
        af3_zs_conf4 = 0.25 * (
            rank_norm(np.nan_to_num(m["af3_mean_iptm_tcrpmhc_mean"].to_numpy(float)))
            + rank_norm(-np.nan_to_num(m["af3_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
            + rank_norm(np.nan_to_num(m["af3_mean_pdockq2_pmhc"].to_numpy(float)))
            + rank_norm(np.nan_to_num(m["af3_mean_avgipae_pmhc"].to_numpy(float)))
        )
        af3_zs = 0.25 * (
            rank_norm(np.nan_to_num(m["af3_mean_iptm_tcrpmhc_mean"].to_numpy(float)))
            + rank_norm(-np.nan_to_num(m["af3_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
            + rank_norm(np.nan_to_num(m["af3_mean_pdockq2_pmhc"].to_numpy(float)))
            + rank_norm(np.nan_to_num(m["af3_mean_tcr_pmhc_hbonds_35a"].to_numpy(float)))
        )
        af3_sb = 0.5 * rank_norm(af3_zs) + 0.5 * rank_norm(-np.nan_to_num(m["af3_max_tcr_pmhc_salt_bridges_45a"].to_numpy(float)))

        record_eval(rows, "AF3_MMseqs2__ZeroShot_Conf4", te, pep2cl, af3_zs_conf4)
        record_eval(rows, "AF3_MMseqs2__ZeroShot_4Conf_Hbond", te, pep2cl, af3_zs)
        record_eval(rows, "AF3_MMseqs2__ZeroShot_PlusNegSB", te, pep2cl, af3_sb)
        record_eval(rows, "STACK_2Way_BoltzLin_AF3_50_50", te, pep2cl, 0.5 * r_bl + 0.5 * rank_norm(af3_zs))
        record_eval(rows, "STACK_2Way_BoltzBlend_AF3_50_50", te, pep2cl, 0.5 * r_bb + 0.5 * rank_norm(af3_zs))
        record_eval(rows, "STACK_2Way_BoltzLin70_AF3_30", te, pep2cl, 0.7 * r_bl + 0.3 * rank_norm(af3_zs))

    pt2_zs = None
    if os.path.exists(args.pt2_csv):
        pt2 = pd.read_csv(args.pt2_csv)
        m2 = te[["complex_id"]].merge(pt2, on="complex_id", how="left")
        print(f"Protenix-v2 matched {m2['pt2_best_iptm_tcrpmhc'].notna().sum()}/{len(te)} test complexes")
        pos_p = m2[te.label.to_numpy() == 1]
        neg_p = m2[(te.label.to_numpy() == 0) & (te.neg_type.to_numpy() == "within")]
        print(
            f"PT2 iptm_tcrpmhc med: Pos={pos_p['pt2_best_iptm_tcrpmhc'].median():.3f} (mean={pos_p['pt2_best_iptm_tcrpmhc'].mean():.3f}) "
            f"vs Within-Neg={neg_p['pt2_best_iptm_tcrpmhc'].median():.3f} (mean={neg_p['pt2_best_iptm_tcrpmhc'].mean():.3f})"
        )
        pt2_iptm = rank_norm(np.nan_to_num(m2["pt2_mean_iptm_tcrpmhc"].to_numpy(float)))
        pt2_conf4 = 0.25 * (
            rank_norm(np.nan_to_num(m2["pt2_mean_iptm_tcrpmhc"].to_numpy(float)))
            + rank_norm(-np.nan_to_num(m2["pt2_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
            + rank_norm(np.nan_to_num(m2["pt2_mean_iptm"].to_numpy(float)))
            + rank_norm(-np.nan_to_num(m2["pt2_mean_gpde_tcrpmhc"].to_numpy(float), nan=10.0))
        )
        pt2_zs = 0.25 * (
            rank_norm(np.nan_to_num(m2["pt2_mean_iptm_tcrpmhc"].to_numpy(float)))
            + rank_norm(-np.nan_to_num(m2["pt2_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
            + rank_norm(-np.nan_to_num(m2["pt2_mean_gpde_tcrpmhc"].to_numpy(float), nan=10.0))
            + rank_norm(np.nan_to_num(m2["pt2_mean_tcr_pmhc_hbonds_35a"].to_numpy(float)))
        )
        record_eval(rows, "PT2__ZeroShot_iptm_tcrpmhc", te, pep2cl, pt2_iptm)
        record_eval(rows, "PT2__ZeroShot_4Conf", te, pep2cl, pt2_conf4)
        record_eval(rows, "PT2__ZeroShot_4Conf_Hbond", te, pep2cl, pt2_zs)
        record_eval(rows, "STACK_2Way_BoltzLin_PT2_50_50", te, pep2cl, 0.5 * r_bl + 0.5 * rank_norm(pt2_zs))
        record_eval(rows, "STACK_2Way_BoltzBlend_PT2_50_50", te, pep2cl, 0.5 * r_bb + 0.5 * rank_norm(pt2_zs))
        record_eval(rows, "STACK_2Way_BoltzLin65_PT2_35", te, pep2cl, 0.65 * r_bl + 0.35 * rank_norm(pt2_conf4))

    if af3_zs is not None and pt2_zs is not None:
        r_af = rank_norm(af3_zs)
        r_p2 = rank_norm(pt2_zs)
        r_p4 = rank_norm(pt2_conf4)
        record_eval(rows, "STACK_2Way_AF3_PT2_50_50", te, pep2cl, 0.5 * r_af + 0.5 * r_p2)
        record_eval(rows, "STACK_3Way_Equal_BoltzLin_AF3_PT2Hb", te, pep2cl, (r_bl + r_af + r_p2) / 3.0)
        record_eval(rows, "STACK_3Way_Equal_BoltzLin_AF3_PT2Conf4", te, pep2cl, (r_bl + r_af + r_p4) / 3.0)
        record_eval(rows, "STACK_3Way_50BoltzLin_20AF3_30PT2Conf4", te, pep2cl, 0.5 * r_bl + 0.2 * r_af + 0.3 * r_p4)
        record_eval(rows, "STACK_3Way_Equal_BoltzBlend_AF3_PT2Conf4", te, pep2cl, (r_bb + r_af + r_p4) / 3.0)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(args.out_csv, index=False)
    cols_show = [
        "model", "macro_auroc_14p", "macro_auroc_8cl", "macro_auc01_8cl",
        "mc_auc01_8cl", "macro_auroc_6far", "mc_auc01_6far", "auroc_within", "shortcut_gap",
    ]
    print("\n=== Stage 1 Full VDJdb Test Evaluation (n=1,857) ===")
    print(res_df[cols_show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()

