"""
M25c -- Diagnostic follow-up to M25b:
Test removing the 10 AA physicochemical (Atchley/KD) node columns from the
5-seed MIL graph net (keeping ONLY pure 3D geometry, pLDDT, RMSF, PAE, PDE,
M12 energy, and H-bond/SB/Hyd/Aro edges) with higher regularization (hid=16,
dropout=0.5, weight_decay=5e-2) to verify whether Atchley node features caused
the 0.673 CV -> 0.463 Test memorization collapse in M25b.
"""
import sys
import time
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/data/work/dream/src")
from common import RESULTS  # noqa: E402
from m23_stage1_eval import IDX_5K, FE_EXT, evaluate_all_axes, fit_ens, macro_metrics, residualize_within_peptide  # noqa: E402
from m25b_train_gnn import GRAPHS_PT, BipartiteSeedMILNet, train_fold  # noqa: E402
import m25b_train_gnn  # noqa: E402


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.load(GRAPHS_PT, weights_only=False)
    ix = pd.read_csv(IDX_5K)
    d = pd.DataFrame({"complex_id": g["complex_id"]}).merge(ix, on="complex_id", how="inner")

    # Strip the first 10 AA physicochemical columns -> keep ONLY [is_a, is_b, pos, plddt_m, plddt_s, rmsf, mhc_prox] (7 dims)
    nt_phys = g["node_t"][:, :, 10:].clone()
    np_phys = g["node_p"][:, :, 10:].clone()
    peps_cat = pd.Categorical(d.peptide).codes

    data = {
        "node_t": nt_phys,
        "node_p": np_phys,
        "edges": g["edges"],
        "lt": g["lt"],
        "lp": g["lp"],
        "label": torch.tensor(d.label.to_numpy(np.float32)),
        "weight": torch.tensor(np.where(d.neg_type.to_numpy() == "within", 1.5, 0.7).astype(np.float32)),
        "pep_id": torch.tensor(peps_cat, dtype=torch.long),
        "df_peps": d.peptide.to_numpy(),
    }

    # Monkey-patch compact high-reg model for pure-physics test
    orig_cls = m25b_train_gnn.BipartiteSeedMILNet

    class CompactPurePhysNet(orig_cls):
        def __init__(self, node_dim=7, edge_dim=12, hid=16, dropout=0.5):
            super().__init__(node_dim=node_dim, edge_dim=edge_dim, hid=16, dropout=0.5)

    m25b_train_gnn.BipartiteSeedMILNet = CompactPurePhysNet

    tr_mask = (d.split == "train").to_numpy()
    te_idx = np.where(d.split == "test")[0]
    oof_gnn = np.zeros(len(d), dtype=np.float64)
    te_preds_folds = []

    for fold in range(5):
        va_idx = np.where(tr_mask & (d.cv_fold.to_numpy() == fold))[0]
        tr_idx = np.where(tr_mask & (d.cv_fold.to_numpy() != fold))[0]
        va_seeds, te_seeds = [], []
        for s in (0, 1, 2):
            vp, tp, _ = train_fold(data, tr_idx, va_idx, te_idx, device, seed=s + fold * 10, epochs=24, lr=1e-3)
            va_seeds.append(vp)
            te_seeds.append(tp)
        oof_gnn[va_idx] = np.mean(va_seeds, axis=0)
        te_preds_folds.append(np.mean(te_seeds, axis=0))

    sc_gnn_te = np.mean(te_preds_folds, axis=0)
    tr_df = d[tr_mask].reset_index(drop=True)
    te_df = d[d.split == "test"].reset_index(drop=True)
    pep2cl = te_df.drop_duplicates("peptide").set_index("peptide")["pep_cluster"].to_dict()

    # Compare with Tabular ExtClean_103d
    fe_ext = pd.read_csv(FE_EXT)
    dm = d.merge(fe_ext, on="complex_id", how="inner")
    ext_cols = sorted(c for c in fe_ext.columns if c != "complex_id")
    ext_clean = [c for c in ext_cols if not any(k in c for k in ("conf_score", "complex_iplddt", "complex_ipde", "complex_pde"))]
    tr_tab = dm[dm.split == "train"].reset_index(drop=True)
    te_tab = dm[dm.split == "test"].reset_index(drop=True)
    oof_tab = np.zeros(len(tr_tab))
    for fold in range(5):
        vm = (tr_tab.cv_fold == fold).to_numpy()
        pr, ph, prf = fit_ens(
            np.nan_to_num(tr_tab.loc[~vm, ext_clean].to_numpy(np.float64)),
            tr_tab.loc[~vm, "label"].to_numpy(),
            np.nan_to_num(tr_tab.loc[vm, ext_clean].to_numpy(np.float64)),
            seed=0,
        )
        oof_tab[vm] = (pr + ph + prf) / 3.0
    pr, ph, prf = fit_ens(
        np.nan_to_num(tr_tab[ext_clean].to_numpy(np.float64)),
        tr_tab.label.to_numpy(),
        np.nan_to_num(te_tab[ext_clean].to_numpy(np.float64)),
        seed=0,
    )
    sc_tab_te = (pr + ph + prf) / 3.0

    sc_g = StandardScaler().fit(oof_gnn[tr_mask].reshape(-1, 1))
    sc_t = StandardScaler().fit(oof_tab.reshape(-1, 1))
    oof_b20 = 0.2 * sc_g.transform(oof_gnn[tr_mask].reshape(-1, 1))[:, 0] + 0.8 * sc_t.transform(oof_tab.reshape(-1, 1))[:, 0]
    te_b20 = 0.2 * sc_g.transform(sc_gnn_te.reshape(-1, 1))[:, 0] + 0.8 * sc_t.transform(sc_tab_te.reshape(-1, 1))[:, 0]

    rows = []
    for lbl, oof_s, te_s in [
        ("M25c_GNN_PurePhys_NoAA", oof_gnn[tr_mask], sc_gnn_te),
        ("M25c_Hybrid_20PureGNN_80Tab", oof_b20, te_b20),
    ]:
        cvm, _ = macro_metrics(tr_df, oof_s)
        row, _ = evaluate_all_axes(lbl, te_df, te_s, pep2cl, extra={"cv_macro_auroc": cvm["macro_auroc"], "cv_macro_auc01": cvm["macro_auc01"], "n_features": 0})
        rows.append(row)
        r_row, _ = evaluate_all_axes(f"{lbl}_residLen", te_df, residualize_within_peptide(te_df, te_s), pep2cl, extra={"cv_macro_auroc": np.nan, "cv_macro_auc01": np.nan, "n_features": 0})
        rows.append(r_row)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(f"{RESULTS}/M25c_pure_physics_gnn.csv", index=False)
    cols_show = ["model", "cv_macro_auroc", "macro_auroc_14p", "macro_auc01_14p", "macro_auroc_8cl", "macro_auc01_8cl", "macro_auroc_6far", "macro_auc01_6far", "auroc_within", "shortcut_gap"]
    print(out_df[cols_show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"[m25c] done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

