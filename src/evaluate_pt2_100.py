"""
Stage 0 Evaluation & Go/No-Go Gate 0 on vdjdb_af3_100 (100 unseen-peptide pairs):
  - Standalone Protenix-v2 calibration, docked rate, univariate physics/confidence, & zero-shot composite
  - 2-way and 3-way stacking with Boltz2_M32b_PlusMD5 and AF3_MMseqs2
  - Strict reporting of Macro 4p AUROC, Raw AUC0.1, McClish AUC0.1, and _residLen
"""
import os
import sys
import warnings

os.environ.setdefault("HF_HUB_OFFLINE", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/data/work/dream/src")
from evaluate_100_3way_and_stacking import (  # noqa: E402
    FE_MM,
    META_100,
    eval_4p,
    get_m32b_boltz_preds_on_100,
    lopo_logreg,
    top_univariate_table,
)
from m32_tabpfn_md_nonlinear import rank_norm  # noqa: E402

ROOT = "/data/work/dream"
FE_PT2 = f"{ROOT}/immrep25/results/vdjdb_pt2_100_features.csv"


def main():
    meta = pd.read_csv(META_100)
    mm = pd.read_csv(FE_MM)
    pt2 = pd.read_csv(FE_PT2)

    d_mm = meta.merge(mm, on="complex_id")
    d_pt2 = meta.merge(pt2, on="complex_id")
    assert len(d_pt2) == 100, f"Expected 100 rows, got {len(d_pt2)}"

    # Calibration diagnostics
    pos = d_pt2[d_pt2.label == 1]
    neg = d_pt2[d_pt2.label == 0]
    print("=== Protenix-v2 Calibration & Docking Diagnostics (n=100: 40 Pos, 60 Neg) ===")
    for col in [
        "pt2_best_iptm_tcrpmhc",
        "pt2_mean_iptm_tcrpmhc",
        "pt2_best_iptm",
        "pt2_best_ranking_score",
        "pt2_best_pae_min_tcrpep",
        "pt2_mean_gpde_tcrpmhc",
        "pt2_mean_docked",
    ]:
        print(
            f"  {col:28s}: Pos med={pos[col].median():.3f} (mean={pos[col].mean():.3f}) | "
            f"Neg med={neg[col].median():.3f} (mean={neg[col].mean():.3f})"
        )

    # Top univariate features
    u_pt2 = top_univariate_table(meta, pt2, "Protenix_v2")
    u_pt2.to_csv(f"{ROOT}/results/vdjdb_pt2_100_univariate.csv", index=False)
    print("\n=== Top 15 Protenix-v2 Univariate Features (Macro 4p AUROC) ===")
    print(u_pt2.head(15).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Reference predictions: Boltz2 M32b and AF3 MMseqs2 zero-shot
    p_boltz_lin, p_boltz_tpf, p_boltz_blend = get_m32b_boltz_preds_on_100(meta.complex_id.tolist())

    zs_af3 = 0.25 * (
        rank_norm(np.nan_to_num(d_mm["af3_mean_iptm_tcrpmhc_mean"].to_numpy(float)))
        + rank_norm(-np.nan_to_num(d_mm["af3_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
        + rank_norm(np.nan_to_num(d_mm["af3_mean_pdockq2_pmhc"].to_numpy(float)))
        + rank_norm(np.nan_to_num(d_mm["af3_mean_tcr_pmhc_hbonds_35a"].to_numpy(float)))
    )

    # Zero-shot Protenix-v2 composites (0 parameters fit on 100-pair test set)
    zs_pt2_conf4 = 0.25 * (
        rank_norm(np.nan_to_num(d_pt2["pt2_mean_iptm_tcrpmhc"].to_numpy(float)))
        + rank_norm(-np.nan_to_num(d_pt2["pt2_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
        + rank_norm(np.nan_to_num(d_pt2["pt2_mean_iptm"].to_numpy(float)))
        + rank_norm(-np.nan_to_num(d_pt2["pt2_mean_gpde_tcrpmhc"].to_numpy(float), nan=10.0))
    )
    zs_pt2_conf_hb = 0.25 * (
        rank_norm(np.nan_to_num(d_pt2["pt2_mean_iptm_tcrpmhc"].to_numpy(float)))
        + rank_norm(-np.nan_to_num(d_pt2["pt2_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
        + rank_norm(-np.nan_to_num(d_pt2["pt2_mean_gpde_tcrpmhc"].to_numpy(float), nan=10.0))
        + rank_norm(np.nan_to_num(d_pt2["pt2_mean_tcr_pmhc_hbonds_35a"].to_numpy(float)))
    )
    zs_pt2_rank = rank_norm(np.nan_to_num(d_pt2["pt2_mean_ranking_score"].to_numpy(float)))
    zs_pt2_iptm = rank_norm(np.nan_to_num(d_pt2["pt2_mean_iptm_tcrpmhc"].to_numpy(float)))

    pt2_conf_cols = ["pt2_mean_iptm_tcrpmhc", "pt2_mean_iptm", "pt2_mean_pae_min_tcrpep", "pt2_mean_gpde_tcrpmhc"]
    pt2_phys_cols = pt2_conf_cols + [
        "pt2_mean_cdr3_pep_min_dist", "pt2_mean_cdr3_pep_conf_contacts_5a",
        "pt2_mean_tcr_pmhc_hbonds_35a", "pt2_mean_tcr_pmhc_salt_bridges_45a",
        "pt2_min_crossing_angle", "pt2_ens_tcr_centroid_spread",
    ]

    r_bl = rank_norm(p_boltz_lin)
    r_bb = rank_norm(p_boltz_blend)
    r_af = rank_norm(zs_af3)
    r_p1 = rank_norm(zs_pt2_conf4)
    r_p2 = rank_norm(zs_pt2_conf_hb)

    rows = [
        eval_4p(meta, p_boltz_lin, "Boltz2_M32b_Lin (Train3142)"),
        eval_4p(meta, zs_af3, "AF3_MMseqs2__ZeroShot_4Conf_Hbond"),
        eval_4p(meta, zs_pt2_rank, "PT2__ZeroShot_ranking_score"),
        eval_4p(meta, zs_pt2_iptm, "PT2__ZeroShot_iptm_tcrpmhc"),
        eval_4p(meta, zs_pt2_conf4, "PT2__ZeroShot_4Conf"),
        eval_4p(meta, zs_pt2_conf_hb, "PT2__ZeroShot_4Conf_Hbond"),
        eval_4p(meta, 0.5 * r_bl + 0.5 * r_af, "STACK_2Way_50_BoltzLin_50_AF3"),
        eval_4p(meta, 0.5 * r_bb + 0.5 * r_af, "STACK_2Way_50_BoltzBlend_50_AF3"),
        eval_4p(meta, 0.5 * r_bl + 0.5 * r_p2, "STACK_2Way_50_BoltzLin_50_PT2"),
        eval_4p(meta, 0.5 * r_af + 0.5 * r_p2, "STACK_2Way_50_AF3_50_PT2"),
        eval_4p(meta, (r_bl + r_af + r_p1) / 3.0, "STACK_3Way_Equal_BoltzLin_AF3_PT2Conf4"),
        eval_4p(meta, (r_bl + r_af + r_p2) / 3.0, "STACK_3Way_Equal_BoltzLin_AF3_PT2ConfHb"),
        eval_4p(meta, 0.4 * r_bl + 0.4 * r_af + 0.2 * r_p2, "STACK_3Way_40_40_20_PT2ConfHb"),
        eval_4p(meta, (r_bb + r_af + r_p2) / 3.0, "STACK_3Way_Equal_BoltzBlend_AF3_PT2ConfHb"),
        eval_4p(meta, lopo_logreg(d_pt2, pt2_conf_cols, C=0.2), "LOPO4_PT2_Conf4"),
        eval_4p(meta, lopo_logreg(d_pt2, pt2_phys_cols, C=0.1), "LOPO4_PT2_Phys10"),
    ]
    res_df = pd.DataFrame(rows)
    res_df.to_csv(f"{ROOT}/results/vdjdb_pt2_100_eval.csv", index=False)
    print("\n=== Stage 0 Model & Stacking Evaluation (vdjdb_af3_100, n=100) ===")
    cols_show = [
        "model", "macro_auroc_4p", "macro_auc01_4p", "mc_auc01_4p",
        "residLen_auroc_4p", "residLen_mc_auc01_4p",
        "auc_AVFDRKSDAK", "auc_GILGFVFTL", "auc_KLGGALQAK", "auc_RLRAEAQVK",
    ]
    print(res_df[cols_show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()

