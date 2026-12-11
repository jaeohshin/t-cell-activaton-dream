"""M29b -- Leakage-free compact check: select top M27 energy & M28 std-shear features strictly inside train."""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/data/work/dream/src")
from common import RESULTS
from m23_stage1_eval import (
    FE_EXT,
    IDX_5K,
    evaluate_all_axes,
    fit_ens,
    fit_toppush_linear,
    macro_metrics,
    residualize_within_peptide,
)

FE_M27 = "/data/work/dream/data/processed/physics_energy_5k.csv"
FE_M28 = "/data/work/dream/data/processed/shear_catchbond_5k.csv"


def pick_top_k_within(df_fit, cols, k):
    w = df_fit[(df_fit.label == 1) | (df_fit.neg_type == "within")]
    scored = []
    for c in cols:
        v = w[c].to_numpy()
        if np.std(v) < 1e-9:
            continue
        a = roc_auc_score(w.label, v)
        scored.append((max(a, 1.0 - a), c))
    scored.sort(reverse=True)
    return [c for _, c in scored[:k]]


def main():
    ix = pd.read_csv(IDX_5K)
    fe_ext = pd.read_csv(FE_EXT)
    fe_m27 = pd.read_csv(FE_M27)
    fe_m28 = pd.read_csv(FE_M28)
    d = ix.merge(fe_ext, on="complex_id").merge(fe_m27, on="complex_id").merge(fe_m28, on="complex_id")
    tr = d[d.split == "train"].reset_index(drop=True)
    te = d[d.split == "test"].reset_index(drop=True)
    pep2cl = te.drop_duplicates("peptide").set_index("peptide")["pep_cluster"].to_dict()

    ext_clean = sorted(
        c for c in fe_ext.columns
        if c != "complex_id" and not any(k in c for k in ("conf_score", "complex_iplddt", "complex_ipde", "complex_pde"))
    )
    m27_cols = sorted(c for c in fe_m27.columns if c != "complex_id")
    # Pre-registered biophysical rule: use cross-seed variance (std_*) of shear rupture/work to avoid size confounding
    m28_std_cols = sorted(c for c in fe_m28.columns if c.startswith("std_"))

    tr_m27_6 = pick_top_k_within(tr, m27_cols, 6)
    tr_m28_5 = pick_top_k_within(tr, m28_std_cols, 5)
    print(f"[m29b] train-selected top6 M27: {tr_m27_6}")
    print(f"[m29b] train-selected top5 M28(std): {tr_m28_5}")

    rows = []
    for name, k27, k28 in [
        ("Base_103d_rank", 0, 0),
        ("TrainSel_103d_plus_6Phys_rank", 6, 0),
        ("TrainSel_103d_plus_5ShearStd_rank", 0, 5),
        ("TrainSel_103d_plus_11PhysShearStd_rank", 6, 5),
    ]:
        oof = np.zeros(len(tr))
        for fold in range(5):
            vm = (tr.cv_fold == fold).to_numpy()
            tr_f = tr.loc[~vm].reset_index(drop=True)
            va_f = tr.loc[vm].reset_index(drop=True)
            sel = sorted(
                ext_clean
                + (pick_top_k_within(tr_f, m27_cols, k27) if k27 else [])
                + (pick_top_k_within(tr_f, m28_std_cols, k28) if k28 else [])
            )
            Xtr = np.nan_to_num(tr_f[sel].to_numpy(np.float64))
            Xva = np.nan_to_num(va_f[sel].to_numpy(np.float64))
            pr, ph, prf = fit_ens(Xtr, tr_f.label.to_numpy(), Xva, seed=0)
            pa = fit_toppush_linear(Xtr, tr_f, Xva, mode="asym_top", tau=2.5, l2=1.0, hard_neg_weight=2.0)
            pp = fit_toppush_linear(Xtr, tr_f, Xva, mode="pairwise", l2=1.0, hard_neg_weight=2.0)
            oof[vm] = 0.2 * (pr + ph + prf + pa + pp)
        cvm, _ = macro_metrics(tr, oof)

        cols = sorted(ext_clean + (tr_m27_6 if k27 else []) + (tr_m28_5 if k28 else []))
        Xtr = np.nan_to_num(tr[cols].to_numpy(np.float64))
        Xte = np.nan_to_num(te[cols].to_numpy(np.float64))
        pr, ph, prf = fit_ens(Xtr, tr.label.to_numpy(), Xte, seed=0)
        pa = fit_toppush_linear(Xtr, tr, Xte, mode="asym_top", tau=2.5, l2=1.0, hard_neg_weight=2.0)
        pp = fit_toppush_linear(Xtr, tr, Xte, mode="pairwise", l2=1.0, hard_neg_weight=2.0)
        sc = 0.2 * (pr + ph + prf + pa + pp)
        row, _ = evaluate_all_axes(name, te, sc, pep2cl, extra={"cv_macro_auroc": cvm["macro_auroc"], "n_features": len(cols)})
        rows.append(row)
        r_row, _ = evaluate_all_axes(
            f"{name}_residLen", te, residualize_within_peptide(te, sc), pep2cl,
            extra={"cv_macro_auroc": np.nan, "n_features": len(cols)},
        )
        rows.append(r_row)

    out = pd.DataFrame(rows)
    out.to_csv(f"{RESULTS}/M29b_compact_check.csv", index=False)
    cols_show = ["model", "n_features", "cv_macro_auroc", "macro_auroc_14p", "macro_auc01_14p", "macro_auroc_8cl", "macro_auc01_8cl", "macro_auroc_6far", "macro_auc01_6far", "auroc_within", "shortcut_gap"]
    print(out[cols_show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
