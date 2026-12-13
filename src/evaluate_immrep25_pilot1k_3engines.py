"""
Stage 3 Independent Cohort Evaluation on IMMREP25 1,000-pair pilot:
  Compares:
    1. AF3 MSA-free (TAPAS setup: official single-chain templates, no MSA)
    2. Protenix-v2 + MMseqs2 (0 templates)
    3. AF3 + MMseqs2 (0 templates)
    4. Boltz-2 HLA-only M32b_PlusMD5 (trained strictly on VDJdb 3,139 train -> zero-shot transfer)
    5. Cross-engine zero-shot & transfer stacks
  Reports Macro 4-Peptide AUROC, Raw AUC0.1, McClish AUC0.1, _residLen AUROC/McClish,
  and per-peptide AUROC (FEAQ, FLDC, GENA, HLDD).
"""
import argparse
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
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNClassifier

sys.path.insert(0, "/data/work/dream/src")
from common import auc01  # noqa: E402
from m23_stage1_eval import FE_EXT, FE_NMA, IDX_5K, fit_ens  # noqa: E402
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
META_CSV = f"{ROOT}/data/immrep25/immrep25_pilot1k.csv"
AF3_FREE_CSV = f"{ROOT}/immrep25/results/pilot1k_af3_features.csv"
PT2_CSV = f"{ROOT}/immrep25/results/immrep25_pt2_pilot1k_features.csv"
AF3_MM_CSV = f"{ROOT}/immrep25/results/immrep25_af3_mmseqs_pilot1k_features.csv"
BZ_EXT = f"{ROOT}/immrep25/results/immrep25_boltz_extra_3d_1k.csv"
BZ_NMA = f"{ROOT}/immrep25/results/immrep25_boltz_nma_1k.csv"
BZ_M27 = f"{ROOT}/immrep25/results/immrep25_boltz_m27_1k.csv"
BZ_M28 = f"{ROOT}/immrep25/results/immrep25_boltz_m28_1k.csv"
BZ_TAP = f"{ROOT}/immrep25/results/immrep25_boltz_tapas_1k.csv"


def resid_len_within_pep(df, scores):
    s = np.asarray(scores, float).copy()
    out = np.zeros_like(s)
    la = df["tcra_cdr3"].fillna("").str.len().to_numpy(float)
    lb = df["tcrb_cdr3"].fillna("").str.len().to_numpy(float)
    Xlen = np.column_stack([la, lb, la + lb])
    for pep, idx in df.groupby("peptide").groups.items():
        ii = np.array(sorted(idx))
        if len(ii) < 10:
            out[ii] = s[ii]
            continue
        reg = LinearRegression().fit(Xlen[ii], s[ii])
        out[ii] = s[ii] - reg.predict(Xlen[ii])
    return out


def score_and_record(rows, name, df, scores):
    s = np.nan_to_num(np.asarray(scores, float), nan=0.5)
    for suffix, sc_arr in [("", s), ("_residLen", resid_len_within_pep(df, s))]:
        per = []
        row = {"model": name + suffix}
        for pep, g in sorted(df.groupby("peptide")):
            ii = g.index.to_numpy()
            y = g["label"].to_numpy(int)
            au = float(roc_auc_score(y, sc_arr[ii]))
            raw = float(auc01(y, sc_arr[ii]))
            mc = mcclish(raw)
            per.append((au, raw, mc))
            row[f"auc_{pep[:4]}"] = au
        row["macro4p_auroc"] = float(np.mean([x[0] for x in per]))
        row["raw_auc01"] = float(np.mean([x[1] for x in per]))
        row["mc_auc01"] = float(np.mean([x[2] for x in per]))
        rows.append(row)


def compute_boltz_m32b_immrep_transfer(df):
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

    bz_ext = pd.read_csv(BZ_EXT)
    bz_nma = pd.read_csv(BZ_NMA)
    bz_m27 = pd.read_csv(BZ_M27)
    bz_m28 = pd.read_csv(BZ_M28)
    bz_tap = pd.read_csv(BZ_TAP)

    te = (
        df[["pair_id"]].rename(columns={"pair_id": "complex_id"})
        .merge(bz_ext, on="complex_id", how="left")
        .merge(bz_m27, on="complex_id", how="left")
        .merge(bz_m28, on="complex_id", how="left")
        .merge(bz_nma, on="complex_id", how="left")
        .merge(bz_tap, on="complex_id", how="left")
    )
    te, _ = engineer_md_asymmetry_features(te)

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
    cols = sorted(c for c in set(cols) if c in te.columns)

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

    bz_zs = 0.25 * (
        rank_norm(np.nan_to_num(te["tapas_mean_avgipae_pmhc"].to_numpy(float)))
        + rank_norm(np.nan_to_num(te["tapas_mean_pdockq2_pmhc"].to_numpy(float)))
        + rank_norm(np.nan_to_num(te["tapas_mean_cdr3_all_pep_confident_residue_contacts_5a"].to_numpy(float)))
        + rank_norm(-np.nan_to_num(te["tapas_mean_cdr3_all_pep_min_dist"].to_numpy(float), nan=20.0))
    )
    return p_lin, p_blend, bz_zs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-csv", default=f"{ROOT}/results/immrep25_pilot1k_3engines_eval.csv")
    args = ap.parse_args()

    df = pd.read_csv(META_CSV).reset_index(drop=True)
    rows = []

    len_neg = -(df["tcra_cdr3"].str.len() + df["tcrb_cdr3"].str.len()).to_numpy(float)
    score_and_record(rows, "Baseline__NegCDR3LenSum", df, len_neg)

    af3_free_zs = None
    if os.path.exists(AF3_FREE_CSV):
        af_free = pd.read_csv(AF3_FREE_CSV)
        m0 = df[["pair_id"]].merge(af_free, on="pair_id", how="left")
        print(f"AF3 MSA-free matched {m0['af3_best_avgipae_pmhc'].notna().sum()}/{len(df)}")
        tapas4_zs = 0.25 * (
            rank_norm(np.nan_to_num(m0["af3_best_avgipae_pmhc"].to_numpy(float)))
            + rank_norm(np.nan_to_num(m0["af3_best_avgipae_tcr"].to_numpy(float)))
            + rank_norm(np.nan_to_num(m0["af3_best_pdockq2_pmhc"].to_numpy(float)))
            + rank_norm(np.nan_to_num(m0["af3_best_pdockq2_tcr"].to_numpy(float)))
        )
        af3_free_zs = 0.25 * (
            rank_norm(np.nan_to_num(m0["af3_mean_iptm_tcrpmhc_mean"].to_numpy(float)))
            + rank_norm(-np.nan_to_num(m0["af3_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
            + rank_norm(np.nan_to_num(m0["af3_mean_pdockq2_pmhc"].to_numpy(float)))
            + rank_norm(np.nan_to_num(m0["af3_mean_tcr_pmhc_hbonds_35a"].to_numpy(float)))
        )
        score_and_record(rows, "AF3_MSAFree__TAPAS_Conf4_ZeroShot", df, tapas4_zs)
        score_and_record(rows, "AF3_MSAFree__ZeroShot_4Conf_Hbond", df, af3_free_zs)

    pt2_conf4 = pt2_zs = None
    if os.path.exists(PT2_CSV):
        pt2 = pd.read_csv(PT2_CSV)
        id_col = "pair_id" if "pair_id" in pt2.columns else "complex_id"
        m2 = df[["pair_id"]].merge(pt2, left_on="pair_id", right_on=id_col, how="left")
        print(f"PT2+MMseqs2 matched {m2['pt2_best_iptm_tcrpmhc'].notna().sum()}/{len(df)}")
        pt2_gpde = 0.5 * (
            rank_norm(-np.nan_to_num(m2["pt2_best_pae_mean_tcrpep"].to_numpy(float), nan=30.0))
            + rank_norm(-np.nan_to_num(m2["pt2_max_gpde_tcrpmhc"].to_numpy(float), nan=10.0))
        )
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
        score_and_record(rows, "PT2_MMseqs2__ZeroShot_GPDE_PAEmean", df, pt2_gpde)
        score_and_record(rows, "PT2_MMseqs2__ZeroShot_4Conf", df, pt2_conf4)
        score_and_record(rows, "PT2_MMseqs2__ZeroShot_4Conf_Hbond", df, pt2_zs)

    af3_mm_tapas4 = af3_mm_zs = None
    if os.path.exists(AF3_MM_CSV):
        af_mm = pd.read_csv(AF3_MM_CSV)
        id_col = "pair_id" if "pair_id" in af_mm.columns else "complex_id"
        m3 = df[["pair_id"]].merge(af_mm, left_on="pair_id", right_on=id_col, how="left")
        print(f"AF3+MMseqs2 matched {m3['af3_mean_iptm_tcrpmhc_mean'].notna().sum()}/{len(df)}")
        af3_mm_tapas4 = 0.25 * (
            rank_norm(np.nan_to_num(m3["af3_best_avgipae_pmhc"].to_numpy(float)))
            + rank_norm(np.nan_to_num(m3["af3_best_avgipae_tcr"].to_numpy(float)))
            + rank_norm(np.nan_to_num(m3["af3_best_pdockq2_pmhc"].to_numpy(float)))
            + rank_norm(np.nan_to_num(m3["af3_best_pdockq2_tcr"].to_numpy(float)))
        )
        af3_mm_zs = 0.25 * (
            rank_norm(np.nan_to_num(m3["af3_mean_iptm_tcrpmhc_mean"].to_numpy(float)))
            + rank_norm(-np.nan_to_num(m3["af3_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
            + rank_norm(np.nan_to_num(m3["af3_mean_pdockq2_pmhc"].to_numpy(float)))
            + rank_norm(np.nan_to_num(m3["af3_mean_tcr_pmhc_hbonds_35a"].to_numpy(float)))
        )
        score_and_record(rows, "AF3_MMseqs2__TAPAS_Conf4_ZeroShot", df, af3_mm_tapas4)
        score_and_record(rows, "AF3_MMseqs2__ZeroShot_4Conf_Hbond", df, af3_mm_zs)

    bz_lin = bz_blend = None
    if all(os.path.exists(p) for p in (BZ_EXT, BZ_NMA, BZ_M27, BZ_M28, BZ_TAP)):
        bz_lin, bz_blend, bz_zs = compute_boltz_m32b_immrep_transfer(df)
        score_and_record(rows, "Boltz2_HLA__ZeroShot_TAPAS4", df, bz_zs)
        score_and_record(rows, "Boltz2_HLA__M32b_Lin_VDJdbTransfer", df, bz_lin)
        score_and_record(rows, "Boltz2_HLA__M32b_Blend50_VDJdbTransfer", df, bz_blend)

    if pt2_conf4 is not None and af3_mm_tapas4 is not None:
        score_and_record(rows, "STACK_2Way_AF3MM_TAPAS4_PT2Conf4", df, 0.5 * rank_norm(af3_mm_tapas4) + 0.5 * rank_norm(pt2_conf4))
    if bz_lin is not None and pt2_conf4 is not None:
        score_and_record(rows, "STACK_2Way_BoltzM32b_PT2Conf4", df, 0.5 * rank_norm(bz_lin) + 0.5 * rank_norm(pt2_conf4))
    if bz_lin is not None and af3_mm_tapas4 is not None and pt2_conf4 is not None:
        score_and_record(
            rows,
            "STACK_3Way_BoltzM32b_AF3MM_PT2Conf4",
            df,
            (rank_norm(bz_lin) + rank_norm(af3_mm_tapas4) + rank_norm(pt2_conf4)) / 3.0,
        )
    if bz_lin is not None and af3_mm_zs is not None and pt2_zs is not None:
        score_and_record(
            rows,
            "STACK_3Way_BoltzM32b_AF3MMHb_PT2Hb",
            df,
            (rank_norm(bz_lin) + rank_norm(af3_mm_zs) + rank_norm(pt2_zs)) / 3.0,
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.out_csv, index=False)
    print("\n=== Stage 3 IMMREP25 1,000-Pair Pilot Benchmark ===")
    print(out_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
