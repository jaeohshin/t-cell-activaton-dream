"""
Inspect per-peptide breakdown (all 14 unseen peptides + 6-Far subset) and top Stage 1
univariate signals across AF3+MMseqs2 and Protenix-v2 on n=1,857 VDJdb unseen test pairs.
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, "/data/work/dream/src")
from evaluate_vdjdb_test1858_3engines import AF3_1858_CSV, PT2_1858_CSV, compute_boltz_m32b_test_preds  # noqa: E402
from m23_stage1_eval import FAR_PEPS, auc01  # noqa: E402
from m32_tabpfn_md_nonlinear import mcclish, rank_norm  # noqa: E402


def main():
    te, p_bl, _, _ = compute_boltz_m32b_test_preds()
    af3 = pd.read_csv(AF3_1858_CSV)
    pt2 = pd.read_csv(PT2_1858_CSV)
    m = te.merge(af3, on="complex_id", how="left").merge(pt2, on="complex_id", how="left")

    r_bl = rank_norm(p_bl)
    af3_zs = 0.25 * (
        rank_norm(np.nan_to_num(m["af3_mean_iptm_tcrpmhc_mean"].to_numpy(float)))
        + rank_norm(-np.nan_to_num(m["af3_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
        + rank_norm(np.nan_to_num(m["af3_mean_pdockq2_pmhc"].to_numpy(float)))
        + rank_norm(np.nan_to_num(m["af3_mean_tcr_pmhc_hbonds_35a"].to_numpy(float)))
    )
    pt2_zs = 0.25 * (
        rank_norm(np.nan_to_num(m["pt2_mean_iptm_tcrpmhc"].to_numpy(float)))
        + rank_norm(-np.nan_to_num(m["pt2_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
        + rank_norm(-np.nan_to_num(m["pt2_mean_gpde_tcrpmhc"].to_numpy(float), nan=10.0))
        + rank_norm(np.nan_to_num(m["pt2_mean_tcr_pmhc_hbonds_35a"].to_numpy(float)))
    )
    s3 = (r_bl + rank_norm(af3_zs) + rank_norm(pt2_zs)) / 3.0

    m["s_boltz"] = r_bl
    m["s_af3"] = rank_norm(af3_zs)
    m["s_pt2"] = rank_norm(pt2_zs)
    m["s_3way"] = s3

    rows = []
    for pep, g in sorted(m.groupby("peptide")):
        y = g.label.to_numpy(int)
        if len(np.unique(y)) < 2:
            continue
        rows.append({
            "peptide": pep,
            "hla": g.hla.iloc[0],
            "far": "*" if pep in FAR_PEPS else "",
            "n_pos": int(y.sum()),
            "n_neg": int((1 - y).sum()),
            "boltz_m32b": roc_auc_score(y, g["s_boltz"]),
            "af3_zs": roc_auc_score(y, g["s_af3"]),
            "pt2_zs": roc_auc_score(y, g["s_pt2"]),
            "stack_3way": roc_auc_score(y, g["s_3way"]),
            "mc_auc01_3way": mcclish(auc01(y, g["s_3way"].to_numpy())),
        })
    pdf = pd.DataFrame(rows)
    print("\n=== Per-Peptide Unseen Test AUROC (n=1,857) ===")
    print(pdf.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Top individual features across 8-Cluster & 6-Far (from PT2 and AF3)
    feat_cols = [c for c in list(af3.columns) + list(pt2.columns) if c != "complex_id"]
    urows = []
    pep2cl = dict(zip(m.peptide, m.pep_cluster))
    for c in feat_cols:
        vals = m[c].to_numpy(float)
        if not np.isfinite(vals).all():
            continue
        cl_au = {}
        far_au = []
        for pep, g in m.groupby("peptide"):
            y = g.label.to_numpy(int)
            if len(np.unique(y)) < 2:
                continue
            v = g[c].to_numpy(float)
            if np.std(v) < 1e-12:
                continue
            au = roc_auc_score(y, v)
            cl_au.setdefault(pep2cl[pep], []).append(au)
            if pep in FAR_PEPS:
                far_au.append(au)
        if not cl_au:
            continue
        m8 = float(np.mean([np.mean(vs) for vs in cl_au.values()]))
        m6 = float(np.mean(far_au)) if far_au else 0.5
        sgn = "+" if m8 >= 0.5 else "-"
        urows.append({"feature": c, "sign": sgn, "auroc_8cl": max(m8, 1.0 - m8), "auroc_6far": m6 if m8 >= 0.5 else 1.0 - m6})
    udf = pd.DataFrame(urows).sort_values("auroc_8cl", ascending=False)
    print("\n=== Top 20 Univariate 8-Cluster Signals (AF3 + PT2 on 1,857 Test) ===")
    print(udf.head(20).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    udf.to_csv("/data/work/dream/results/stage1_af3_pt2_univariate_1857.csv", index=False)
    pdf.to_csv("/data/work/dream/results/stage1_per_peptide_1857.csv", index=False)


if __name__ == "__main__":
    main()

