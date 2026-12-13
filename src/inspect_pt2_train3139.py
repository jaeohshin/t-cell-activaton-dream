"""
Inspect Protenix-v2 univariate 8-cluster / within-HLA / length-correlation signals
strictly inside Train (n=3,139) to explain why 14-feature TabPFN overfit vs Zero-Shot
and guide ultra-clean Stage 4 biophysical generalization.
"""
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, "/data/work/dream/src")
from m23_stage1_eval import IDX_5K, evaluate_all_axes  # noqa: E402
from m32_tabpfn_md_nonlinear import rank_norm  # noqa: E402

ROOT = "/data/work/dream"


def main():
    ix = pd.read_csv(IDX_5K)
    pt2 = pd.read_csv(f"{ROOT}/immrep25/results/vdjdb_pt2_train3139_features.csv")
    tr = ix[ix.split == "train"].merge(pt2, on="complex_id", how="inner").reset_index(drop=True)
    tr_w = tr[(tr.label == 1) | (tr.neg_type == "within")].reset_index(drop=True)
    tr_len = (tr_w.cdr3a.fillna("").str.len() + tr_w.cdr3b.fillna("").str.len()).to_numpy()
    pep2cl = dict(zip(tr.peptide, tr.pep_cluster))

    rows = []
    for c in [x for x in pt2.columns if x != "complex_id"]:
        v = tr[c].to_numpy(float)
        if np.isnan(v).mean() > 0.2 or np.nanstd(v) < 1e-10:
            continue
        v_imp = np.where(np.isfinite(v), v, np.nanmedian(v))
        vw = tr_w[c].to_numpy(float)
        vw_imp = np.where(np.isfinite(vw), vw, np.nanmedian(vw))
        sp_len = float(spearmanr(vw_imp, tr_len)[0])
        r = evaluate_all_axes(c, tr, v_imp, pep2cl)[0]
        au8 = r["macro_auroc_8cl"]
        sgn = "+" if au8 >= 0.5 else "-"
        rows.append({
            "feature": c,
            "dir": sgn,
            "train_8cl": max(au8, 1.0 - au8),
            "train_within": r["auroc_within"] if au8 >= 0.5 else 1.0 - r["auroc_within"],
            "abs_sp_len": abs(sp_len),
        })
    udf = pd.DataFrame(rows).sort_values("train_8cl", ascending=False)
    print("\n=== Top 25 PT2 Univariate Signals Strictly on Train 3,139 ===")
    print(udf.head(25).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Check Zero-Shot PT2 variants on Train 3,139 directly
    pt2_conf4 = 0.25 * (
        rank_norm(np.nan_to_num(tr["pt2_mean_iptm_tcrpmhc"].to_numpy(float)))
        + rank_norm(-np.nan_to_num(tr["pt2_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
        + rank_norm(np.nan_to_num(tr["pt2_mean_iptm"].to_numpy(float)))
        + rank_norm(-np.nan_to_num(tr["pt2_mean_gpde_tcrpmhc"].to_numpy(float), nan=10.0))
    )
    pt2_zs_hb = 0.25 * (
        rank_norm(np.nan_to_num(tr["pt2_mean_iptm_tcrpmhc"].to_numpy(float)))
        + rank_norm(-np.nan_to_num(tr["pt2_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
        + rank_norm(-np.nan_to_num(tr["pt2_mean_gpde_tcrpmhc"].to_numpy(float), nan=10.0))
        + rank_norm(np.nan_to_num(tr["pt2_mean_tcr_pmhc_hbonds_35a"].to_numpy(float)))
    )
    pt2_gpde_ens = 0.25 * (
        rank_norm(-np.nan_to_num(tr["pt2_best_pae_mean_tcrpep"].to_numpy(float), nan=30.0))
        + rank_norm(-np.nan_to_num(tr["pt2_max_gpde_tcrpmhc"].to_numpy(float), nan=10.0))
        + rank_norm(-np.nan_to_num(tr["pt2_std_gpde_tcrpep"].to_numpy(float), nan=5.0))
        + rank_norm(-np.nan_to_num(tr["pt2_std_cdr3_pep_min_dist"].to_numpy(float), nan=5.0))
    )
    print("\n=== PT2 Zero-Shot Composites Evaluated Strictly on Train 3,139 ===")
    for nm, sc in [("PT2_ZS_4Conf", pt2_conf4), ("PT2_ZS_4Conf_Hbond", pt2_zs_hb), ("PT2_ZS_GPDE_PAEmean_EnsStd", pt2_gpde_ens)]:
        r = evaluate_all_axes(nm, tr, sc, pep2cl)[0]
        print(f"  {nm:30s}: 8cl={r['macro_auroc_8cl']:.3f} | within={r['auroc_within']:.3f} | auc01={r['macro_auc01_8cl']:.3f} | gap={r['shortcut_gap']:.3f}")


if __name__ == "__main__":
    main()

