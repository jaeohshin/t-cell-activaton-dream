"""
Comprehensive 3-way evaluation on the identical 100 unseen VDJdb test complexes:
  - Boltz-2 (trained M32b_PlusMD5 LinearRank & TabPFN_V2 on 3,142 train rows -> tested on these 100 pairs)
  - AF3 + MMseqs2 (uniref50_gpu, no templates, 3.1 min MSA)
  - AF3 + Jackhmmer (unpaired+paired+PDB templates, 2.5h MSA)
  - Fusion: M32b_PlusMD5 (Boltz-2) + AF3+MMseqs2 / AF3+Jackhmmer (both zero-shot rank blend & 4-fold LOPO)

Writes:
  - results/vdjdb_af3_100_3way_models.csv
  - results/vdjdb_af3_100_top_univariate_mm_vs_jack.csv
"""
import os
import sys
import warnings

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("SKRUB_DATA_DIRECTORY", "/tmp/skrub_data")
os.environ.setdefault("XDG_DATA_HOME", "/tmp/xdg_data")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNClassifier

sys.path.insert(0, "/data/work/dream/src")
from common import RESULTS, auc01  # noqa: E402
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
META_100 = f"{ROOT}/data/processed/vdjdb_af3_100.csv"
FE_MM = f"{ROOT}/immrep25/results/vdjdb_af3_100_mmseqs_features.csv"
FE_JK = f"{ROOT}/immrep25/results/vdjdb_af3_100_features.csv"


def resid_len_within_pep(df, score):
    out = np.asarray(score, dtype=float).copy()
    lengths = (df.cdr3a.fillna("").str.len() + df.cdr3b.fillna("").str.len()).to_numpy(float)[:, None]
    for _, g in df.groupby("peptide"):
        idx = g.index.to_numpy()
        if len(idx) >= 5 and np.std(lengths[idx]) > 0:
            reg = LinearRegression().fit(lengths[idx], out[idx])
            out[idx] = out[idx] - reg.predict(lengths[idx])
    return out


def eval_4p(df, score, name):
    s = np.nan_to_num(np.asarray(score, float), nan=0.5)
    aus, a01s, per_p = [], [], {}
    for pep, g in df.groupby("peptide"):
        idx = g.index.to_numpy()
        y = g.label.to_numpy(int)
        v = s[idx]
        au = float(roc_auc_score(y, v))
        a01 = float(auc01(y, v))
        aus.append(au)
        a01s.append(a01)
        per_p[pep] = au
    rs = resid_len_within_pep(df, s)
    r_aus = [float(roc_auc_score(g.label, rs[g.index.to_numpy()])) for _, g in df.groupby("peptide")]
    r_a01 = [float(auc01(g.label, rs[g.index.to_numpy()])) for _, g in df.groupby("peptide")]
    m_01 = float(np.mean(a01s))
    return {
        "model": name,
        "macro_auroc_4p": float(np.mean(aus)),
        "macro_auc01_4p": m_01,
        "mc_auc01_4p": mcclish(m_01),
        "residLen_auroc_4p": float(np.mean(r_aus)),
        "residLen_mc_auc01_4p": mcclish(float(np.mean(r_a01))),
        **{f"auc_{k}": v for k, v in per_p.items()},
    }


def get_m32b_boltz_preds_on_100(cids_100):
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
    te = d[d.complex_id.isin(set(cids_100))].copy()
    te = te.set_index("complex_id").loc[cids_100].reset_index()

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
    return p_lin, p_tpf, p_blend


def top_univariate_table(meta, fe_df, tag):
    d = meta.merge(fe_df, on="complex_id", how="inner")
    peps = [(g.index.to_numpy(), g.label.to_numpy(int)) for _, g in d.groupby("peptide")]
    rows = []
    for c in fe_df.columns:
        if c == "complex_id":
            continue
        v = d[c].to_numpy(float)
        if np.isnan(v).mean() > 0.2:
            continue
        v = np.nan_to_num(v, nan=np.nanmedian(v))
        if np.std(v) < 1e-9:
            continue
        aus = [roc_auc_score(y, v[idx]) for idx, y in peps if np.std(v[idx]) > 1e-9]
        if len(aus) < 4:
            continue
        m = float(np.mean(aus))
        sign = 1.0 if m >= 0.5 else -1.0
        au = m if m >= 0.5 else 1.0 - m
        rows.append({"source": tag, "feature": c, "dir": "+" if sign > 0 else "-", "macro_auroc_4p": au})
    return pd.DataFrame(rows).sort_values("macro_auroc_4p", ascending=False)


def lopo_logreg(df, cols, C=0.2):
    preds = np.zeros(len(df))
    for pep in df.peptide.unique():
        m_te = (df.peptide == pep).to_numpy()
        m_tr = ~m_te
        Xtr = df.loc[m_tr, cols].to_numpy(float)
        Xte = df.loc[m_te, cols].to_numpy(float)
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        for j in range(Xtr.shape[1]):
            Xtr[np.isnan(Xtr[:, j]), j] = med[j]
            Xte[np.isnan(Xte[:, j]), j] = med[j]
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced").fit(sc.transform(Xtr), df.loc[m_tr, "label"].to_numpy(int))
        preds[m_te] = clf.predict_proba(sc.transform(Xte))[:, 1]
    return preds


def main():
    meta = pd.read_csv(META_100)
    mm = pd.read_csv(FE_MM)
    jk = pd.read_csv(FE_JK)

    # 1. Top univariate across all 409 features for MMseqs2 vs Jackhmmer
    u_mm = top_univariate_table(meta, mm, "AF3_MMseqs2")
    u_jk = top_univariate_table(meta, jk, "AF3_Jackhmmer")
    pd.concat([u_mm.head(20), u_jk.head(20)]).to_csv(f"{RESULTS}/vdjdb_af3_100_top_univariate_mm_vs_jack.csv", index=False)
    print("\n=== Top 10 Univariate Features: AF3+MMseqs2 vs AF3+Jackhmmer (100 pairs) ===")
    print(u_mm.head(10).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("---")
    print(u_jk.head(10).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # 2. Boltz-2 M32b_PlusMD5 predictions on exact 100 complexes
    p_boltz_lin, p_boltz_tpf, p_boltz_blend = get_m32b_boltz_preds_on_100(meta.complex_id.tolist())

    # 3. Clean compact AF3 biophysical feature list (no leakage, pre-defined in analyze_af3_pilot1k)
    af3_compact_cols = [
        "af3_best_avgipae_pmhc", "af3_best_pdockq2_pmhc", "af3_best_pdockq2_tcr",
        "af3_mean_avgipae_pmhc", "af3_mean_pdockq2_pmhc", "af3_min_pdockq2_pmhc",
        "af3_mean_iptm_tcrpmhc_mean", "af3_mean_iptm", "af3_mean_pae_min_tcrpmhc",
        "af3_mean_pae_min_tcrpep", "af3_min_tcr_over_peptide_angle_proxy",
        "af3_mean_tcr_over_peptide_angle_proxy", "af3_mean_cdr3_all_pep_residue_contacts_5a",
        "af3_mean_cdr3_all_pep_confident_residue_contacts_5a", "af3_best_cdr3_all_pep_min_dist",
        "af3_mean_tcr_pmhc_hbonds_35a", "af3_mean_tcr_pmhc_salt_bridges_45a",
        "af3_mean_tcr_pmhc_hydrophobic_45a", "af3_mean_beta_alpha_pep_contact_asym",
        "af3_ens_rmsd_mean_pep", "af3_ens_rmsd_mean_c3a", "af3_ens_rmsd_mean_c3b",
        "af3_ens_tcr_centroid_spread",
    ]
    af3_conf_cols = ["af3_mean_iptm_tcrpmhc_mean", "af3_mean_iptm", "af3_mean_pdockq2_pmhc", "af3_mean_pae_min_tcrpep"]

    d_mm = meta.merge(mm, on="complex_id")
    d_jk = meta.merge(jk, on="complex_id")

    # Zero-shot AF3 unweighted composite (strictly 0 parameters fit on 100 test set)
    def zero_shot_af3(df):
        return 0.25 * (
            rank_norm(np.nan_to_num(df["af3_mean_iptm_tcrpmhc_mean"].to_numpy(float)))
            + rank_norm(-np.nan_to_num(df["af3_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
            + rank_norm(np.nan_to_num(df["af3_mean_pdockq2_pmhc"].to_numpy(float)))
            + rank_norm(np.nan_to_num(df["af3_mean_tcr_pmhc_hbonds_35a"].to_numpy(float)))
        )

    zs_mm = zero_shot_af3(d_mm)
    zs_jk = zero_shot_af3(d_jk)

    d_mm["boltz_lin"] = p_boltz_lin
    d_mm["boltz_blend"] = p_boltz_blend
    d_jk["boltz_lin"] = p_boltz_lin
    d_jk["boltz_blend"] = p_boltz_blend

    rows = [
        eval_4p(meta, p_boltz_lin, "Boltz2_M32b_PlusMD5__LinearRank (Train3142)"),
        eval_4p(meta, p_boltz_tpf, "Boltz2_M32b_PlusMD5__TabPFN_V2 (Train3142)"),
        eval_4p(meta, p_boltz_blend, "Boltz2_M32b_PlusMD5__Blend50 (Train3142)"),
        eval_4p(meta, zs_mm, "AF3_MMseqs2__ZeroShot_4Conf_Hbond"),
        eval_4p(meta, zs_jk, "AF3_Jackhmmer__ZeroShot_4Conf_Hbond"),
        eval_4p(meta, 0.5 * rank_norm(p_boltz_lin) + 0.5 * rank_norm(zs_mm), "STACK_ZeroShot_50_BoltzLin_50_AF3_MMseqs2"),
        eval_4p(meta, 0.5 * rank_norm(p_boltz_blend) + 0.5 * rank_norm(zs_mm), "STACK_ZeroShot_50_BoltzBlend_50_AF3_MMseqs2"),
        eval_4p(meta, 0.5 * rank_norm(p_boltz_lin) + 0.5 * rank_norm(zs_jk), "STACK_ZeroShot_50_BoltzLin_50_AF3_Jackhmmer"),
        eval_4p(meta, lopo_logreg(d_mm, af3_conf_cols, C=0.2), "LOPO4_AF3_MMseqs2_Conf4"),
        eval_4p(meta, lopo_logreg(d_jk, af3_conf_cols, C=0.2), "LOPO4_AF3_Jackhmmer_Conf4"),
        eval_4p(meta, lopo_logreg(d_mm, af3_compact_cols, C=0.1), "LOPO4_AF3_MMseqs2_Compact23"),
        eval_4p(meta, lopo_logreg(d_jk, af3_compact_cols, C=0.1), "LOPO4_AF3_Jackhmmer_Compact23"),
        eval_4p(meta, lopo_logreg(d_mm, ["boltz_lin"] + af3_conf_cols, C=0.2), "LOPO4_BoltzLin_plus_AF3_MMseqs2_Conf4"),
        eval_4p(meta, lopo_logreg(d_mm, ["boltz_lin"] + af3_compact_cols, C=0.1), "LOPO4_BoltzLin_plus_AF3_MMseqs2_Compact23"),
    ]
    res = pd.DataFrame(rows)
    res.to_csv(f"{RESULTS}/vdjdb_af3_100_3way_models.csv", index=False)
    print("\n=== 100-Pair Unseen Test Comparison (Boltz-2 vs AF3+MMseqs2 vs AF3+Jackhmmer + Fusion) ===")
    print(res[["model", "macro_auroc_4p", "macro_auc01_4p", "mc_auc01_4p", "residLen_auroc_4p", "auc_GILGFVFTL", "auc_AVFDRKSDAK", "auc_KLGGALQAK", "auc_RLRAEAQVK"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()

