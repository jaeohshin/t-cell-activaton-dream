"""
Comprehensive analysis of the syntax 1,000-pair IMMREP25 AlphaFold 3 pilot:
  1. AF3 confidence/docking calibration vs Boltz-2 (5K VDJdb cohort).
  2. Docking geometry sanity: how often does MSA-free AF3 actually dock TCR onto peptide (<5A)?
  3. Zero-shot univariate AUROC + Raw/McClish AUC0.1 across all 4 peptides (A*02 & B*40).
  4. Leakage-free Leave-One-Peptide-Out (4-fold LOPO) + VDJdb-pretrained TabPFN/LogReg transfer test
     comparing TAPAS Conf4, TAPAS Geom11, TAPAS 15, and 5-sample Ensemble + Physics.
"""
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/data/work/dream/src")
from common import auc01  # raw 0.05-baseline

ROOT = "/data/work/dream"
PILOT_META = f"{ROOT}/data/immrep25/immrep25_pilot1k.csv"
PILOT_FE = f"{ROOT}/immrep25/results/pilot1k_af3_features.csv"
OUT_UNI = f"{ROOT}/immrep25/results/pilot1k_univariate_metrics.csv"
OUT_LOPO = f"{ROOT}/immrep25/results/pilot1k_lopo_models.csv"
OUT_AUDIT = f"{ROOT}/immrep25/results/pilot1k_audit_summary.json"


def mcclish(raw_auc01):
    return float(0.5 + (raw_auc01 - 0.05) / 1.9)


def eval_per_pep(df, score_col):
    rows = []
    for pep, g in df.groupby("peptide"):
        y = g["label"].to_numpy(int)
        s = g[score_col].to_numpy(float)
        if len(np.unique(y)) < 2:
            continue
        m = np.isfinite(s)
        if not m.all():
            s = np.where(m, s, np.nanmedian(s) if np.isfinite(s).any() else 0.0)
        au = float(roc_auc_score(y, s))
        raw = float(auc01(y, s))
        rows.append({
            "peptide": pep, "hla": g["hla"].iloc[0],
            "auroc": au, "raw_auc01": raw, "mc_auc01": mcclish(raw),
        })
    rdf = pd.DataFrame(rows)
    return {
        "macro_auroc": float(rdf["auroc"].mean()),
        "macro_raw_auc01": float(rdf["raw_auc01"].mean()),
        "macro_mc_auc01": float(rdf["mc_auc01"].mean()),
        "pooled_auroc": float(roc_auc_score(df["label"], np.nan_to_num(df[score_col], nan=0.0))),
        "per_pep": rows,
    }


def main():
    meta = pd.read_csv(PILOT_META)
    fe = pd.read_csv(PILOT_FE)
    df = meta.merge(fe, on="pair_id", how="inner")
    print(f"Loaded merged pilot1k: {len(df)} rows, {fe.shape[1]-1} extracted AF3 features")

    # 1. Calibration & Docking Rate Audit
    pos = df[df["label"] == 1]
    neg = df[df["label"] == 0]
    audit = {"n_total": int(len(df)), "n_pos": int(len(pos)), "n_neg": int(len(neg)), "peptides": {}}
    print("\n=== [1] DOCKING & CONFIDENCE CALIBRATION (AF3 MSA-FREE + SINGLE-CHAIN TEMPLATES) ===")
    for col in [
        "af3_best_avgipae_pmhc", "af3_best_avgipae_tcr",
        "af3_best_pdockq2_pmhc", "af3_best_pdockq2_tcr",
        "af3_best_iptm", "af3_best_pae_min_tcrpmhc",
        "af3_best_cdr3_all_pep_min_dist", "af3_best_cdr3_all_pep_residue_contacts_5a",
        "af3_best_cdr3_all_pep_confident_residue_contacts_5a",
        "af3_best_tcr_over_peptide_angle_proxy", "af3_ens_rmsd_mean_c3b",
    ]:
        p = pos[col].dropna()
        n = neg[col].dropna()
        print(
            f"  {col:50s}: Pos q10/med/q90={p.quantile(0.1):.3f}/{p.median():.3f}/{p.quantile(0.9):.3f} | "
            f"Neg={n.quantile(0.1):.3f}/{n.median():.3f}/{n.quantile(0.9):.3f}"
        )

    docked_5a_pos = float((pos["af3_best_cdr3_all_pep_min_dist"] <= 5.0).mean())
    docked_5a_neg = float((neg["af3_best_cdr3_all_pep_min_dist"] <= 5.0).mean())
    pae10_pos = float((pos["af3_best_pae_min_tcrpmhc"] <= 10.0).mean())
    pae10_neg = float((neg["af3_best_pae_min_tcrpmhc"] <= 10.0).mean())
    print(f"\nDocking rate (CDR3-Pep <= 5A): Pos={docked_5a_pos:.3f}, Neg={docked_5a_neg:.3f}")
    print(f"Confident docking (PAE_min <= 10A): Pos={pae10_pos:.3f}, Neg={pae10_neg:.3f}")
    audit["docked_5a_pos"] = docked_5a_pos
    audit["docked_5a_neg"] = docked_5a_neg
    audit["pae10_pos"] = pae10_pos
    audit["pae10_neg"] = pae10_neg

    # Length baseline check
    df["neg_cdr3a_len"] = -df["tcra_cdr3"].str.len().astype(float)
    df["neg_cdr3b_len"] = -df["tcrb_cdr3"].str.len().astype(float)
    len_a = eval_per_pep(df, "neg_cdr3a_len")
    len_b = eval_per_pep(df, "neg_cdr3b_len")
    print(f"\nLength Trap Audit: -len(CDR3a) macro4p={len_a['macro_auroc']:.4f} | -len(CDR3b)={len_b['macro_auroc']:.4f}")
    audit["len_trap"] = {"cdr3a": len_a, "cdr3b": len_b}

    # 2. Univariate Scan across all extracted AF3 features (both directions -> report signed direction)
    feat_cols = [c for c in fe.columns if c != "pair_id"]
    uni_rows = []
    for c in feat_cols:
        s = df[c].to_numpy(float)
        if np.isnan(s).mean() > 0.3 or np.nanstd(s) < 1e-10:
            continue
        s_imp = np.where(np.isfinite(s), s, np.nanmedian(s))
        df["_tmp"] = s_imp
        ev_pos = eval_per_pep(df, "_tmp")
        df["_tmp"] = -s_imp
        ev_neg = eval_per_pep(df, "_tmp")
        use = ev_pos if ev_pos["macro_auroc"] >= ev_neg["macro_auroc"] else ev_neg
        sign = "+" if ev_pos["macro_auroc"] >= ev_neg["macro_auroc"] else "-"
        sp_a = abs(float(spearmanr(s_imp, df["tcra_cdr3"].str.len())[0]))
        sp_b = abs(float(spearmanr(s_imp, df["tcrb_cdr3"].str.len())[0]))
        row = {
            "feature": c,
            "dir": sign,
            "macro4p_auroc": use["macro_auroc"],
            "macro4p_raw_auc01": use["macro_raw_auc01"],
            "macro4p_mc_auc01": use["mc_auc01"] if "mc_auc01" in use else use["macro_mc_auc01"],
            "pooled_auroc": use["pooled_auroc"],
            "abs_sp_cdr3a": sp_a,
            "abs_sp_cdr3b": sp_b,
        }
        for pr in use["per_pep"]:
            row[f"auc_{pr['peptide'][:4]}"] = pr["auroc"]
        uni_rows.append(row)
    df.drop(columns=["_tmp"], inplace=True, errors="ignore")
    udf = pd.DataFrame(uni_rows).sort_values("macro4p_auroc", ascending=False)
    udf.to_csv(OUT_UNI, index=False)
    print("\n=== [2] TOP 20 UNIVARIATE AF3 SIGNALS (4-PEPTIDE MACRO AUROC) ===")
    cols_show = ["feature", "dir", "macro4p_auroc", "macro4p_mc_auc01", "auc_FEAQ", "auc_FLDC", "auc_GENA", "auc_HLDD"]
    print(udf[cols_show].head(20).to_string(index=False))

    print("\n=== [2b] OFFICIAL TAPAS-4 CONFIDENCE UNIGRAMS (IN AF3 BEST) ===")
    tapas4 = ["af3_best_avgipae_pmhc", "af3_best_avgipae_tcr", "af3_best_pdockq2_pmhc", "af3_best_pdockq2_tcr"]
    print(udf[udf["feature"].isin(tapas4)][cols_show].to_string(index=False))

    # 3. Leakage-Free Leave-One-Peptide-Out (4-Fold LOPO) Supervised Evaluation
    sets = {
        "TAPAS_Conf4_best": [f"af3_best_{x}" for x in ["avgipae_pmhc", "avgipae_tcr", "pdockq2_pmhc", "pdockq2_tcr"]],
        "TAPAS_Geom11_best": [
            "af3_best_cdr3_all_pep_centroid_dist",
            "af3_best_cdr3_all_pep_confident_residue_contacts_5a",
            "af3_best_cdr3_all_pep_group1_contact_fraction_5a",
            "af3_best_cdr3_all_pep_group2_contact_fraction_5a",
            "af3_best_cdr3_all_pep_residue_contacts_5a",
            "af3_best_cdr3a_pep_confident_residue_contacts_5a",
            "af3_best_cdr3a_pep_residue_contacts_5a",
            "af3_best_cdr3b_pep_confident_residue_contacts_5a",
            "af3_best_cdr3b_pep_residue_contacts_5a",
            "af3_best_tcr_over_peptide_angle_proxy",
            "af3_best_tcr_pep_centroid_dist",
        ],
    }
    sets["TAPAS_15_best"] = sets["TAPAS_Conf4_best"] + sets["TAPAS_Geom11_best"]
    sets["AF3_5Sample_Conf_Geom_Ens"] = [
        c for c in fe.columns if c != "pair_id"
        and not any(k in c for k in ("_max_", "has_clash", "global_plddt"))
    ]
    # Focused compact biophysical+5sample set
    sets["AF3_Compact_Phys_Ens_24d"] = [
        "af3_best_avgipae_pmhc", "af3_best_pdockq2_pmhc", "af3_best_pdockq2_tcr",
        "af3_mean_avgipae_pmhc", "af3_mean_pdockq2_pmhc", "af3_min_pdockq2_pmhc",
        "af3_best_iptm_tcrpep_max", "af3_mean_pae_min_tcrpmhc", "af3_min_pae_min_tcrpmhc",
        "af3_min_tcr_over_peptide_angle_proxy", "af3_mean_tcr_over_peptide_angle_proxy",
        "af3_min_cdr3_all_pep_residue_contacts_5a", "af3_mean_cdr3_all_pep_residue_contacts_5a",
        "af3_min_cdr3_all_pep_confident_residue_contacts_5a", "af3_best_cdr3_all_pep_min_dist",
        "af3_min_cdr3_all_pep_min_dist", "af3_mean_tcr_pmhc_hbonds_35a",
        "af3_mean_tcr_pmhc_salt_bridges_45a", "af3_mean_tcr_pmhc_hydrophobic_45a",
        "af3_mean_beta_alpha_pep_contact_asym",
        "af3_ens_rmsd_mean_pep", "af3_ens_rmsd_mean_c3a", "af3_ens_rmsd_mean_c3b",
        "af3_ens_tcr_centroid_spread",
    ]

    lopo_rows = []
    peps = sorted(df["peptide"].unique())
    for name, cols in sets.items():
        use_cols = [c for c in cols if c in df.columns]
        for C_reg in ([0.05, 0.2] if len(use_cols) > 20 else [0.1, 1.0]):
            preds = np.zeros(len(df))
            for hold_pep in peps:
                tr_m = df["peptide"] != hold_pep
                te_m = ~tr_m
                Xtr = df.loc[tr_m, use_cols].to_numpy(float)
                Xte = df.loc[te_m, use_cols].to_numpy(float)
                med = np.nanmedian(Xtr, axis=0)
                med = np.where(np.isfinite(med), med, 0.0)
                for j in range(Xtr.shape[1]):
                    Xtr[np.isnan(Xtr[:, j]), j] = med[j]
                    Xte[np.isnan(Xte[:, j]), j] = med[j]
                sc = StandardScaler().fit(Xtr)
                clf = LogisticRegression(C=C_reg, max_iter=1000, class_weight="balanced")
                clf.fit(sc.transform(Xtr), df.loc[tr_m, "label"].to_numpy(int))
                preds[te_m] = clf.predict_proba(sc.transform(Xte))[:, 1]
            df["_pred"] = preds
            ev = eval_per_pep(df, "_pred")
            row = {
                "model": f"{name}_C{C_reg}",
                "n_features": len(use_cols),
                "lopo_macro4p_auroc": ev["macro_auroc"],
                "lopo_raw_auc01": ev["macro_raw_auc01"],
                "lopo_mc_auc01": ev["macro_mc_auc01"],
                "lopo_pooled_auroc": ev["pooled_auroc"],
            }
            for pr in ev["per_pep"]:
                row[f"auc_{pr['peptide'][:4]}"] = pr["auroc"]
            lopo_rows.append(row)
    df.drop(columns=["_pred"], inplace=True, errors="ignore")
    ldf = pd.DataFrame(lopo_rows).sort_values("lopo_macro4p_auroc", ascending=False)
    ldf.to_csv(OUT_LOPO, index=False)
    print("\n=== [3] LEAVE-ONE-PEPTIDE-OUT (4-FOLD LOPO) LOGISTIC REGRESSION RESULTS ===")
    print(ldf.to_string(index=False))

    with open(OUT_AUDIT, "w") as fh:
        json.dump(audit, fh, indent=2)
    print(f"\nSaved {OUT_UNI}, {OUT_LOPO}, {OUT_AUDIT}")


if __name__ == "__main__":
    main()

