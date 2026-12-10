"""
M21 -- Final verified 5,000-complex evaluation & audit summary.

Produces reproducible summary tables (all reported under 14-peptide, 8-cluster,
and 6-doubly-unseen non-A*02 peptide stratifications, plus length & STCRDab audits):
  - results/M21_final_summary.csv
  - results/M21_per_peptide.csv
  - results/M21_audit_checks.json
"""
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/data/work/dream/src")
from build_dataset import lev  # noqa: E402
from common import RESULTS  # noqa: E402
from m12_contact_potential import (  # noqa: E402
    AA,
    AIDX,
    CUTOFF,
    NBINS_P,
    NBINS_T,
    STC,
    cdr3_span,
    read_chains,
    score_pairs as m12_score_pairs,
)
from m19_ranking_funnel import fit_standard_ens, macro_metrics  # noqa: E402

ROOT = "/data/work/dream"
IDX_5K = f"{ROOT}/data/structures/cplx_5k/index.csv"
FE_ENF = f"{ROOT}/data/processed/enfoldx_features_5k.csv"
FE_M12 = f"{ROOT}/data/processed/m12_3d_features_5k.csv"
FE_NMA = f"{ROOT}/data/processed/nma_features_5k.csv"
M12_POT = f"{RESULTS}/m12_potential.npz"

FAR_PEPS = {"AVFDRKSDAK", "IVTDFSVIK", "KLGGALQAK", "LTDEMIAQY", "RAKFKQLL", "RLRAEAQVK"}


def select_feature_groups(fe_enf, fe_m12, fe_nma):
    """Return all_264, iface_only_90, iface_plus_pep_108, and scaffold_156 columns."""
    enf_cols = sorted(c for c in fe_enf.columns if c.startswith(("mean_", "std_")))
    nma_cols = sorted(c for c in fe_nma.columns if c.startswith(("mean_", "std_")) and "has_5A_contact" not in c)
    m12_cols = sorted(c for c in fe_m12.columns if c.startswith(("mean_", "std_")))
    all_cols = enf_cols + nma_cols + m12_cols

    iface_90 = sorted([
        c for c in all_cols if (
            "_A_P" in c or "_B_P" in c or "cdr3a_P" in c or "cdr3b_P" in c
            or "m12_3d_" in c or "dmsf_" in c or "nma_bound_" in c or "nma_shear_normal" in c
        )
    ])
    pep_complex_18 = sorted([
        c for c in enf_cols if ("plddt_P" in c or "pae_P" in c or c in ("mean_iptm", "std_iptm"))
    ])
    iface_108 = sorted(iface_90 + pep_complex_18)
    scaffold_156 = sorted(set(all_cols) - set(iface_108))
    return all_cols, enf_cols, iface_90, iface_108, scaffold_156


def evaluate_all_axes(name, df_sub, score, pep2cl, extra=None):
    m, per = macro_metrics(df_sub, score)
    per["pep_cluster"] = per.peptide.map(pep2cl)
    te_w = df_sub[(df_sub.label == 1) | (df_sub.neg_type == "within")].reset_index(drop=True)
    sc_w = np.asarray(score)[(df_sub.label == 1) | (df_sub.neg_type == "within")]
    mw, _ = macro_metrics(te_w, sc_w)

    far_df = per[per.peptide.isin(FAR_PEPS)]
    row = {
        "model": name,
        "macro_auroc_14p": m["macro_auroc"],
        "macro_auroc_14p_lo": m.get("macro_auroc_lo", np.nan),
        "macro_auroc_14p_hi": m.get("macro_auroc_hi", np.nan),
        "macro_auc01_14p": m["macro_auc01"],
        "macro_auroc_8cl": float(per.groupby("pep_cluster")["auroc"].mean().mean()),
        "macro_auc01_8cl": float(per.groupby("pep_cluster")["auc01"].mean().mean()),
        "macro_auroc_6far": float(far_df["auroc"].mean()),
        "macro_auc01_6far": float(far_df["auc01"].mean()),
        "macro_auroc_within_12p": mw["macro_auroc"],
        "auroc_within": m["auroc_within"],
        "auroc_across": m["auroc_across"],
        "shortcut_gap": m["shortcut_gap"],
        "n_eval": int(len(df_sub)),
    }
    if extra:
        row.update(extra)
    return row, per


def residualize_within_peptide(df_sub, score):
    """Diagnostic: remove CDR3a & CDR3b length linear effect inside each test peptide."""
    L = np.column_stack([df_sub.cdr3a.fillna("").str.len(), df_sub.cdr3b.str.len()]).astype(float)
    out = np.zeros_like(score, dtype=float)
    for _, g in df_sub.groupby("peptide"):
        idx = g.index.to_numpy()
        reg = LinearRegression().fit(L[idx], score[idx])
        out[idx] = score[idx] - reg.predict(L[idx])
    return out


def build_clean_stcrdab_potential(test_peptides):
    """Rebuild STCRDab potential excluding any crystal peptide within Lev < 4 of any test peptide."""
    meta = pd.read_csv(f"{STC}/class1_tcr.csv")
    pair_c = np.zeros((20, 20), dtype=np.float64)
    pm = {"a": np.zeros((NBINS_T, NBINS_P)), "b": np.zeros((NBINS_T, NBINS_P))}
    used, excluded = 0, 0
    for r in meta.itertuples(index=False):
        path = f"{STC}/pdb/{r.pdb}.pdb"
        if not os.path.exists(path) or os.path.getsize(path) < 5000:
            continue
        chains = [c for c in [r.Achain, r.Bchain, r.antigen_chain] if isinstance(c, str)]
        if len(chains) < 3:
            continue
        try:
            res = read_chains(path, set(chains))
        except Exception:
            continue
        pep = res.get(r.antigen_chain, [])
        if not (7 <= len(pep) <= 15):
            continue
        pseq = "".join(x[1] for x in pep)
        if any(lev(pseq, tp, cap=3) < 4 for tp in test_peptides):
            excluded += 1
            continue
        cdr = {"a": cdr3_span(res.get(r.Achain, [])), "b": cdr3_span(res.get(r.Bchain, []))}
        if len(cdr["a"]) + len(cdr["b"]) < 6:
            continue
        used += 1
        npep = len(pep)
        for ch, loop in cdr.items():
            nt = len(loop)
            for i, (_, a_t, xyz_t) in enumerate(loop):
                for j, (_, a_p, xyz_p) in enumerate(pep):
                    if np.sqrt(((xyz_t[:, None, :] - xyz_p[None, :, :]) ** 2).sum(-1)).min() <= CUTOFF:
                        pair_c[AIDX[a_t], AIDX[a_p]] += 1
                        bt = min(NBINS_T - 1, int(i / nt * NBINS_T))
                        bp = min(NBINS_P - 1, int(j / npep * NBINS_P))
                        pm[ch][bt, bp] += 1
    tot = pair_c.sum()
    fa, fb, fab = pair_c.sum(1) / tot, pair_c.sum(0) / tot, pair_c / tot
    energy = -np.log((fab + 1e-6) / (np.outer(fa, fb) + 1e-6))
    for k in pm:
        pm[k] = pm[k] / pm[k].sum()
    return energy, pm, used, excluded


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
    pep2cl = te.drop_duplicates("peptide").set_index("peptide")["pep_cluster"].to_dict()

    all_cols, enf_cols, iface_90, iface_108, scaffold_156 = select_feature_groups(fe_enf, fe_m12, fe_nma)
    rows = []
    per_tables = {}

    def run_supervised(label, cols):
        oof = np.zeros(len(tr), dtype=float)
        for fold in range(5):
            vm = (tr.cv_fold == fold).to_numpy()
            pr, pl, prf = fit_standard_ens(
                np.nan_to_num(tr.loc[~vm, cols].to_numpy(np.float64)),
                tr.loc[~vm, "label"].to_numpy(),
                np.nan_to_num(tr.loc[vm, cols].to_numpy(np.float64)),
                seed=0,
            )
            oof[vm] = (pr + pl + prf) / 3.0
        cv_m, _ = macro_metrics(tr, oof)
        pr, pl, prf = fit_standard_ens(
            np.nan_to_num(tr[cols].to_numpy(np.float64)),
            tr.label.to_numpy(),
            np.nan_to_num(te[cols].to_numpy(np.float64)),
            seed=0,
        )
        sc = (pr + pl + prf) / 3.0
        row, per = evaluate_all_axes(
            label, te, sc, pep2cl,
            extra={"cv_macro_auroc": cv_m["macro_auroc"], "cv_macro_auc01": cv_m["macro_auc01"], "n_features": len(cols)},
        )
        rows.append(row)
        per_tables[label] = per
        return sc

    # Supervised models across scaffold ablations
    sc_scaffold = run_supervised("Scaffold_Only_156d", scaffold_156)
    sc_m13c = run_supervised("M13c_Full_enFoldX_212d", enf_cols)
    sc_all = run_supervised("All_Features_264d", all_cols)
    sc_iface90 = run_supervised("Interface_Only_90d", iface_90)
    sc_iface108 = run_supervised("Interface_Plus_Pep_108d", iface_108)
    sc_iface109 = run_supervised("Interface_Plus_Pep_M12b_109d", iface_108 + ["m12b_seq_score"])

    # Length-residualized diagnostic on Interface models
    for lbl, sc in [("Interface_Only_90d_residLen", sc_iface90), ("Interface_Plus_Pep_108d_residLen", sc_iface108)]:
        r_row, _ = evaluate_all_axes(lbl, te, residualize_within_peptide(te, sc), pep2cl, extra={"cv_macro_auroc": np.nan, "cv_macro_auc01": np.nan, "n_features": 0})
        rows.append(r_row)

    # Zero-ML 6-std consistency baselines (strictly scaled using train mean/std only!)
    std6 = [
        "std_iptm", "std_chain_pair_iptm_B_P", "std_chain_pair_iptm_A_P",
        "std_avg_contact_probs_cdr3b_P", "std_avg_contact_probs_cdr3a_P",
        "std_nma_shear_normal_ratio",
    ]
    sc6 = StandardScaler().fit(tr[std6].to_numpy())
    z6_te = -sc6.transform(te[std6].to_numpy()).mean(axis=1)
    sc_m12 = StandardScaler().fit(tr[["m12b_seq_score"]].to_numpy())
    zm12_te = sc_m12.transform(te[["m12b_seq_score"]].to_numpy())[:, 0]
    sc_z6 = z6_te
    sc_z6_m12 = z6_te + 0.3 * zm12_te

    for lbl, sc, nf in [
        ("ZeroML_6std_TrainScaled", sc_z6, 0),
        ("ZeroML_6std_plus_0.3M12b", sc_z6_m12, 0),
        ("ZeroML_6std_residLen", residualize_within_peptide(te, sc_z6), 0),
        ("Length_Control_NegCDR3a", -te.cdr3a.fillna("").str.len().to_numpy(float), 1),
    ]:
        r_row, per = evaluate_all_axes(lbl, te, sc, pep2cl, extra={"cv_macro_auroc": np.nan, "cv_macro_auc01": np.nan, "n_features": nf})
        rows.append(r_row)
        per_tables[lbl] = per

    # STCRDab strict homolog-excluded M12b check
    e_clean, pm_clean, stc_used, stc_excl = build_clean_stcrdab_potential(sorted(te.peptide.unique()))
    sc_m12_clean = m12_score_pairs(te, e_clean, None, pm_clean, mode="paired")
    for lbl, sc in [("M12b_STCRDab_Orig", te.m12b_seq_score.to_numpy()), ("M12b_STCRDab_NoTestHomologs", sc_m12_clean)]:
        r_row, _ = evaluate_all_axes(lbl, te, sc, pep2cl, extra={"cv_macro_auroc": np.nan, "cv_macro_auc01": np.nan, "n_features": 0})
        rows.append(r_row)

    # Rescore earlier baselines on exact same 1,857 test complexes
    te_key = te[["complex_id", "peptide", "hla", "cdr3a", "cdr3b", "label", "neg_type"]].copy()
    te_key["cdr3a"] = te_key.cdr3a.fillna("")
    for fn, lbl in [
        ("M2_kmer_lgbm_predictions.csv.gz", "Seq_kmer_LightGBM"),
        ("M4_esm_finetune_predictions.csv.gz", "Seq_ESM2_Finetune"),
        ("M6_retrieval_predictions.csv.gz", "Seq_Nearest_Retrieval"),
        ("M14_nettcr_official_predictions.csv.gz", "Seq_NetTCR22_Official"),
        ("M16_ergo2_retrained_predictions.csv.gz", "Seq_ERGO2_Official"),
    ]:
        fpath = f"{RESULTS}/{fn}"
        if not os.path.exists(fpath):
            continue
        p = pd.read_csv(fpath)
        if "cdr3a" in p.columns:
            p["cdr3a"] = p.cdr3a.fillna("")
        jcols = ["peptide", "hla", "cdr3a", "cdr3b", "label", "neg_type"]
        scol = "score" if "score" in p.columns else p.columns[-1]
        m = te_key.merge(p[jcols + [scol]].drop_duplicates(subset=jcols), on=jcols, how="inner").drop_duplicates("complex_id")
        r_row, _ = evaluate_all_axes(lbl, m, m[scol].to_numpy(), pep2cl, extra={"cv_macro_auroc": np.nan, "cv_macro_auc01": np.nan, "n_features": np.nan})
        rows.append(r_row)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(f"{RESULTS}/M21_final_summary.csv", index=False)

    # Per-peptide export for headline models
    per_final = per_tables["Interface_Plus_Pep_108d"][["peptide", "n", "auroc", "auc01"]].rename(
        columns={"auroc": "iface108_auroc", "auc01": "iface108_auc01"}
    )
    for tag, sc in [("iface109", sc_iface109), ("z6_m12", sc_z6_m12)]:
        _, pt = macro_metrics(te, sc)
        per_final = per_final.merge(
            pt[["peptide", "auroc", "auc01"]].rename(columns={"auroc": f"{tag}_auroc", "auc01": f"{tag}_auc01"}),
            on="peptide",
        )
    per_final["pep_cluster"] = per_final.peptide.map(pep2cl)
    per_final["is_far_non_a02"] = per_final.peptide.isin(FAR_PEPS)
    per_final.to_csv(f"{RESULTS}/M21_per_peptide.csv", index=False)

    # Save audit metadata
    te_w = te[(te.label == 1) | (te.neg_type == "within")].copy()
    z6_w = sc_z6[(te.label == 1) | (te.neg_type == "within")]
    if108_w = sc_iface108[(te.label == 1) | (te.neg_type == "within")]
    X_conf = pd.get_dummies(te_w[["peptide", "va", "vb"]], drop_first=True).astype(float)
    X_conf["la"] = te_w.cdr3a.fillna("").str.len().to_numpy()
    X_conf["lb"] = te_w.cdr3b.str.len().to_numpy()
    Xc = StandardScaler().fit_transform(X_conf.to_numpy())
    lr_z6 = LogisticRegression(C=1.0, max_iter=1000).fit(np.hstack([Xc, StandardScaler().fit_transform(z6_w.reshape(-1, 1))]), te_w.label)
    lr_if = LogisticRegression(C=1.0, max_iter=1000).fit(np.hstack([Xc, StandardScaler().fit_transform(if108_w.reshape(-1, 1))]), te_w.label)

    audit = {
        "n_index": int(len(ix)),
        "n_valid": int(len(d)),
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "skipped_pseudogene_rows": sorted(set(ix.complex_id) - set(d.complex_id)),
        "shared_train_test_clones": int(len(set(tr.clone_id) & set(te.clone_id))),
        "stcrdab_clean_used": int(stc_used),
        "stcrdab_clean_excluded_homologs": int(stc_excl),
        "within_hla_coef_controlling_pep_V_len_z6": float(lr_z6.coef_[0, -1]),
        "within_hla_coef_controlling_pep_V_len_iface108": float(lr_if.coef_[0, -1]),
        "spearman_z6_vs_len_cdr3a_within": float(spearmanr(z6_w, te_w.cdr3a.fillna("").str.len())[0]),
        "spearman_iface108_vs_len_cdr3a_within": float(spearmanr(if108_w, te_w.cdr3a.fillna("").str.len())[0]),
    }
    with open(f"{RESULTS}/M21_audit_checks.json", "w") as fh:
        json.dump(audit, fh, indent=2)

    cols_show = ["model", "macro_auroc_14p", "macro_auc01_14p", "macro_auroc_8cl", "macro_auc01_8cl", "macro_auroc_6far", "macro_auc01_6far", "auroc_within", "shortcut_gap"]
    print(out_df[cols_show].sort_values("macro_auroc_8cl", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nAudit:", json.dumps(audit, indent=2))
    print(f"\n[m21] saved M21_final_summary.csv & M21_per_peptide.csv in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

