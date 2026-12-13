"""
Head-to-head paired evaluation of MSA-ON AlphaFold 3 vs Boltz-2 on the identical 100 VDJdb test pairs
(4 unseen peptides: GILGFVFTL [A*02:01], AVFDRKSDAK [A*11:01], KLGGALQAK [A*03:01], RLRAEAQVK [A*03:01];
10 Pos + 15 Within-HLA Neg per peptide).

Evaluates:
  1. Confidence & docking calibration (AF3 pDockQ2 / avgipae / CDR3<=5A docked rate vs Boltz-2).
  2. Per-peptide and macro AUROC, Raw AUC0.1, McClish AUC0.1, and _residLen length-controlled AUROC.
  3. Whether stacking MSA-ON AF3 scores onto M32b_PlusMD5 (trained strictly on 3,142 Boltz-2 train rows)
     improves discrimination on the 100 paired test complexes.

Writes: results/vdjdb_af3_100_vs_boltz2.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/data/work/dream/src")
from common import RESULTS, auc01  # noqa: E402

ROOT = "/data/work/dream"
META_100 = f"{ROOT}/data/processed/vdjdb_af3_100.csv"
AF3_FE = f"{ROOT}/immrep25/results/vdjdb_af3_100_features.csv"
BOLTZ_TAPAS = f"{ROOT}/data/processed/tapas_iface_features_5k.csv"
BOLTZ_EXT = f"{ROOT}/data/processed/extra_3d_features_5k.csv"
OUT_CSV = f"{RESULTS}/vdjdb_af3_100_vs_boltz2.csv"


def mcclish(raw):
    return 0.5 + (raw - 0.05) / 1.9


def resid_len_within_pep(df, score):
    out = np.asarray(score, dtype=float).copy()
    lengths = (df.cdr3a.fillna("").str.len() + df.cdr3b.fillna("").str.len()).to_numpy(float)[:, None]
    for _, g in df.groupby("peptide"):
        idx = g.index.to_numpy()
        if len(idx) >= 5 and np.std(lengths[idx]) > 0:
            reg = LinearRegression().fit(lengths[idx], out[idx])
            out[idx] = out[idx] - reg.predict(lengths[idx])
    return out


def eval_score(df, score, label_name):
    s = np.asarray(score, dtype=float)
    peps = []
    per_p = {}
    for pep, g in df.groupby("peptide"):
        y = g.label.to_numpy(int)
        v = s[g.index.to_numpy()]
        m = np.isfinite(v)
        if m.sum() < 4 or len(np.unique(y[m])) < 2:
            continue
        au = float(roc_auc_score(y[m], v[m]))
        a01 = float(auc01(y[m], v[m]))
        peps.append((au, a01))
        per_p[pep] = au
    macro_au = float(np.mean([x[0] for x in peps]))
    macro_01 = float(np.mean([x[1] for x in peps]))
    r_s = resid_len_within_pep(df, np.nan_to_num(s, nan=np.nanmedian(s)))
    r_au = float(np.mean([roc_auc_score(g.label, r_s[g.index.to_numpy()]) for _, g in df.groupby("peptide") if g.label.nunique() == 2]))
    return {
        "feature_or_model": label_name,
        "macro_auroc_4p": macro_au,
        "macro_auc01_4p": macro_01,
        "mc_auc01_4p": mcclish(macro_01),
        "residLen_auroc_4p": r_au,
        "pos_mean": float(np.nanmean(s[df.label == 1])),
        "neg_mean": float(np.nanmean(s[df.label == 0])),
        **{f"auc_{k}": v for k, v in per_p.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--af3_fe", default=AF3_FE)
    ap.add_argument("--out_csv", default=OUT_CSV)
    args = ap.parse_args()

    if not os.path.exists(args.af3_fe):
        raise FileNotFoundError(f"Waiting for {args.af3_fe}")
    m = pd.read_csv(META_100)
    af3 = pd.read_csv(args.af3_fe)
    bt = pd.read_csv(BOLTZ_TAPAS)
    be = pd.read_csv(BOLTZ_EXT)
    df = m.merge(af3, on="complex_id", how="inner").merge(bt, on="complex_id", how="left").merge(be, on="complex_id", how="left")
    print(f"Matched {len(df)}/100 pairs ({df.label.sum()} Pos, {(1-df.label).sum()} Within-HLA Neg)")

    # Docking & confidence distribution comparison
    print("\n=== Confidence & Docking Summary (Pos vs Neg) ===")
    for col in [
        "af3_best_pdockq2_pmhc", "af3_mean_pdockq2_pmhc", "af3_best_avgipae_pmhc",
        "af3_mean_iptm", "af3_mean_cdr3_all_pep_residue_contacts_5a",
        "tapas_best_pdockq2_pmhc", "tapas_mean_pdockq2_pmhc", "tapas_best_avgipae_pmhc",
        "tapas_mean_cdr3_all_pep_residue_contacts_5a",
    ]:
        if col not in df.columns:
            continue
        p = df.loc[df.label == 1, col]
        n = df.loc[df.label == 0, col]
        print(f"  {col:46s}: Pos med={p.median():.4f} (iqr={p.quantile(0.75)-p.quantile(0.25):.4f}) | Neg med={n.median():.4f}")

    for pfx, col in [("AF3  ", "af3_mean_cdr3_all_pep_residue_contacts_5a"), ("Boltz", "tapas_mean_cdr3_all_pep_residue_contacts_5a")]:
        p_dock = (df.loc[df.label == 1, col] > 0).mean() * 100
        n_dock = (df.loc[df.label == 0, col] > 0).mean() * 100
        print(f"  {pfx} docked (>0 CDR3<=5A contacts): Pos={p_dock:.1f}%, Neg={n_dock:.1f}%")

    # Univariate paired comparison on key metrics
    rows = []
    candidates = [
        ("AF3: best_pdockq2_pmhc", "af3_best_pdockq2_pmhc", 1.0),
        ("AF3: mean_pdockq2_pmhc", "af3_mean_pdockq2_pmhc", 1.0),
        ("AF3: best_avgipae_pmhc", "af3_best_avgipae_pmhc", 1.0),
        ("AF3: mean_iptm", "af3_mean_iptm", 1.0),
        ("AF3: mean_iptm_tcrpmhc", "af3_mean_iptm_tcrpmhc_mean", 1.0),
        ("AF3: -mean_pae_min_tcrpep", "af3_mean_pae_min_tcrpep", -1.0),
        ("AF3: mean_cdr3_pep_contacts_5a", "af3_mean_cdr3_all_pep_residue_contacts_5a", 1.0),
        ("AF3: mean_cdr3_pep_conf_contacts_5a", "af3_mean_cdr3_all_pep_confident_residue_contacts_5a", 1.0),
        ("AF3: mean_tcr_pmhc_hbonds_35a", "af3_mean_tcr_pmhc_hbonds_35a", 1.0),
        ("AF3: -ens_rmsd_mean_c3b", "af3_ens_rmsd_mean_c3b", -1.0),
        ("Boltz2: best_pdockq2_pmhc", "tapas_best_pdockq2_pmhc", 1.0),
        ("Boltz2: mean_pdockq2_pmhc", "tapas_mean_pdockq2_pmhc", 1.0),
        ("Boltz2: best_avgipae_pmhc", "tapas_best_avgipae_pmhc", 1.0),
        ("Boltz2: mean_cdr3_pep_contacts_5a", "tapas_mean_cdr3_all_pep_residue_contacts_5a", 1.0),
        ("Boltz2: mean_cdr3_pep_conf_contacts_5a", "tapas_mean_cdr3_all_pep_confident_residue_contacts_5a", 1.0),
        ("Boltz2: mean_hbonds_cdr3_P", "mean_hbonds_cdr3_P", 1.0),
        ("Boltz2: -rmsd3d_mhc_cdr3b_mean", "rmsd3d_mhc_cdr3b_mean", -1.0),
    ]
    for label, col, sign in candidates:
        if col in df.columns:
            rows.append(eval_score(df, sign * df[col].to_numpy(float), label))

    out_df = pd.DataFrame(rows).sort_values("macro_auroc_4p", ascending=False)
    out_df.to_csv(args.out_csv, index=False)
    print(f"\nWrote {args.out_csv}")
    print(out_df[["feature_or_model", "macro_auroc_4p", "macro_auc01_4p", "mc_auc01_4p", "residLen_auroc_4p", "auc_GILGFVFTL", "auc_AVFDRKSDAK", "auc_KLGGALQAK", "auc_RLRAEAQVK"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()

