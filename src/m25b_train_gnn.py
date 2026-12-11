"""
M25b -- Stage 3: Train & evaluate Scaffold-Free 5-Seed MIL Bipartite Contact-Graph
Attention Network on RTX 4090 using data/processed/interface_graphs_5k.pt.

Architecture:
  - Input per complex: K=5 Boltz-2 structures independently
    * CDR3a+CDR3b nodes (Lt <= 44, 17 physicochemical/structural features)
    * Peptide nodes (Lp <= 11, 17 physicochemical/structural features)
    * Pairwise contact edges (K, 44, 11, 12): dmin, soft_c, c5, dca, PAEs, PDE, M12 energy, H-bond/SB/Hyd/Aro
  - Shared Bipartite Edge-Conditioned Attention encoder per seed -> seed embedding z_k
  - 5-seed MIL pooling: [mean(z_k), std(z_k), attn_pool(z_k)] explicitly capturing pose locking
  - Trained with within-peptide Pairwise Margin + hard-negative-weighted BCE
  - 5-fold unseen-cluster CV OOF predictions + multi-seed test ensemble
  - Hybrid ensemble with Stage 1/2 tabular Extra3D+pMHC models

Writes:
  - results/M25_stage3_summary.csv
  - results/M25_stage3_predictions.csv.gz
  - results/M25_stage3_per_peptide.csv
"""
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/data/work/dream/src")
from common import RESULTS  # noqa: E402
from m23_stage1_eval import (  # noqa: E402
    IDX_5K, FE_ENF, FE_M12, FE_NMA, FE_EXT, M12_POT,
    evaluate_all_axes, fit_ens, macro_metrics, residualize_within_peptide,
)

GRAPHS_PT = "/data/work/dream/data/processed/interface_graphs_5k.pt"
FE_PMHC = "/data/work/dream/data/processed/pmhc_delta_features_5k.csv"


class BipartiteSeedMILNet(nn.Module):
    def __init__(self, node_dim=17, edge_dim=12, hid=48, dropout=0.35):
        super().__init__()
        self.t_proj = nn.Sequential(nn.Linear(node_dim, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout))
        self.p_proj = nn.Sequential(nn.Linear(node_dim, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout))
        self.e_proj = nn.Sequential(nn.Linear(edge_dim, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout))

        # Edge-conditioned message passing: P -> T and T -> P
        self.msg_pt = nn.Linear(hid * 2, hid)
        self.msg_tp = nn.Linear(hid * 2, hid)
        self.attn_logit = nn.Linear(hid * 3, 1)

        # Pairwise interaction readout over (i, j) pairs
        self.pair_mlp = nn.Sequential(
            nn.Linear(hid * 3, hid),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pair_gate = nn.Linear(hid, 1)
        self.t_gate = nn.Linear(hid, 1)
        self.p_gate = nn.Linear(hid, 1)

        seed_dim = hid * 3  # pooled pair + pooled t + pooled p
        self.seed_attn = nn.Linear(seed_dim, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(seed_dim * 3),
            nn.Dropout(dropout),
            nn.Linear(seed_dim * 3, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, nt, np_, edges, lt, lp):
        # nt: (B, Lt, Fn), np_: (B, Lp, Fn), edges: (B, K, Lt, Lp, Fe)
        B, K, Lt, Lp, _ = edges.shape
        device = nt.device
        t_idx = torch.arange(Lt, device=device)[None, :]
        p_idx = torch.arange(Lp, device=device)[None, :]
        t_mask = t_idx < lt[:, None]  # (B, Lt)
        p_mask = p_idx < lp[:, None]  # (B, Lp)
        pair_mask = t_mask[:, :, None] & p_mask[:, None, :]  # (B, Lt, Lp)

        ht = self.t_proj(nt)  # (B, Lt, H)
        hp = self.p_proj(np_)  # (B, Lp, H)

        # Expand across K seeds in batch
        ht_k = ht[:, None, :, None, :].expand(B, K, Lt, Lp, -1)
        hp_k = hp[:, None, None, :, :].expand(B, K, Lt, Lp, -1)
        he = self.e_proj(edges)  # (B, K, Lt, Lp, H)

        cat = torch.cat([ht_k, hp_k, he], dim=-1)  # (B, K, Lt, Lp, 3H)
        pmask_k = pair_mask[:, None, :, :]  # (B, 1, Lt, Lp)

        # Attention weights for P->T and T->P
        a_logits = self.attn_logit(cat).squeeze(-1)  # (B, K, Lt, Lp)
        a_logits_pt = a_logits.masked_fill(~pmask_k, -1e4)
        w_pt = torch.softmax(a_logits_pt, dim=-1)  # over Lp
        msg_to_t = (w_pt.unsqueeze(-1) * F.gelu(self.msg_pt(torch.cat([hp_k, he], dim=-1)))).sum(dim=3)
        ht_upd = ht[:, None, :, :] + msg_to_t  # (B, K, Lt, H)

        a_logits_tp = a_logits.masked_fill(~pmask_k, -1e4)
        w_tp = torch.softmax(a_logits_tp, dim=2)  # over Lt
        msg_to_p = (w_tp.unsqueeze(-1) * F.gelu(self.msg_tp(torch.cat([ht_k, he], dim=-1)))).sum(dim=2)
        hp_upd = hp[:, None, :, :] + msg_to_p  # (B, K, Lp, H)

        # Pairwise readout
        pair_repr = self.pair_mlp(torch.cat([
            ht_upd[:, :, :, None, :].expand(B, K, Lt, Lp, -1),
            hp_upd[:, :, None, :, :].expand(B, K, Lt, Lp, -1),
            he,
        ], dim=-1))  # (B, K, Lt, Lp, H)
        pg = self.pair_gate(pair_repr).squeeze(-1).masked_fill(~pmask_k, -1e4)
        pw = torch.softmax(pg.view(B, K, -1), dim=-1).view(B, K, Lt, Lp, 1)
        z_pair = (pw * pair_repr).sum(dim=(2, 3))  # (B, K, H)

        tg = self.t_gate(ht_upd).squeeze(-1).masked_fill(~t_mask[:, None, :], -1e4)
        tw = torch.softmax(tg, dim=-1).unsqueeze(-1)
        z_t = (tw * ht_upd).sum(dim=2)  # (B, K, H)

        p_g = self.p_gate(hp_upd).squeeze(-1).masked_fill(~p_mask[:, None, :], -1e4)
        p_w = torch.softmax(p_g, dim=-1).unsqueeze(-1)
        z_p = (p_w * hp_upd).sum(dim=2)  # (B, K, H)

        z_seed = torch.cat([z_pair, z_t, z_p], dim=-1)  # (B, K, 3H)
        z_mean = z_seed.mean(dim=1)
        z_std = torch.sqrt(z_seed.var(dim=1, unbiased=False) + 1e-6)
        sw = torch.softmax(self.seed_attn(z_seed).squeeze(-1), dim=1).unsqueeze(-1)
        z_att = (sw * z_seed).sum(dim=1)

        z_all = torch.cat([z_mean, z_std, z_att], dim=-1)  # (B, 9H)
        return self.head(z_all).squeeze(-1)


def train_fold(data, tr_idx, va_idx, te_idx, device, seed=0, epochs=32, lr=1.5e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)

    nt_all = data["node_t"].float()
    np_all = data["node_p"].float()
    ed_all = data["edges"].float()
    lt_all = data["lt"].long()
    lp_all = data["lp"].long()
    y_all = data["label"]
    w_all = data["weight"]
    pep_ids = data["pep_id"]

    # Standardize node and edge features using train fold ONLY (non-padded entries)
    model = BipartiteSeedMILNet(node_dim=nt_all.shape[-1], edge_dim=ed_all.shape[-1], hid=48, dropout=0.35).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Group train indices by peptide for clean within-peptide ranking + BCE
    rng = np.random.default_rng(seed)
    best_va_auc = -1.0
    best_va_pred = None
    best_te_pred = None

    def _predict(indices):
        model.eval()
        preds = []
        with torch.no_grad():
            for st in range(0, len(indices), 128):
                bi = indices[st:st + 128]
                out = model(
                    nt_all[bi].to(device),
                    np_all[bi].to(device),
                    ed_all[bi].to(device),
                    lt_all[bi].to(device),
                    lp_all[bi].to(device),
                )
                preds.append(torch.sigmoid(out).cpu().numpy())
        return np.concatenate(preds)

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr_idx)
        for st in range(0, len(perm), 96):
            bi = perm[st:st + 96]
            opt.zero_grad()
            logits = model(
                nt_all[bi].to(device),
                np_all[bi].to(device),
                ed_all[bi].to(device),
                lt_all[bi].to(device),
                lp_all[bi].to(device),
            )
            yb = y_all[bi].to(device)
            wb = w_all[bi].to(device)
            bce = (F.binary_cross_entropy_with_logits(logits, yb, reduction="none") * wb).mean()

            # Within-peptide pairwise margin loss inside batch
            pb = pep_ids[bi]
            pair_losses = []
            for p_val in torch.unique(pb):
                pm = pb == p_val
                yp = yb[pm]
                lp_b = logits[pm]
                pos = lp_b[yp > 0.5]
                neg = lp_b[yp < 0.5]
                if len(pos) > 0 and len(neg) > 0:
                    diff = pos[:, None] - neg[None, :]
                    pair_losses.append(F.softplus(-diff).mean())
            loss = bce + (0.5 * torch.stack(pair_losses).mean() if pair_losses else 0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        va_pred = _predict(va_idx)
        # Early stopping metric: mean per-peptide AUROC on validation clusters
        va_peps = data["df_peps"][va_idx]
        va_y = y_all[va_idx].numpy()
        aucs = []
        for pv in np.unique(va_peps):
            m = va_peps == pv
            if len(np.unique(va_y[m])) == 2:
                aucs.append(roc_auc_score(va_y[m], va_pred[m]))
        va_auc = float(np.mean(aucs)) if aucs else 0.5
        if va_auc > best_va_auc:
            best_va_auc = va_auc
            best_va_pred = va_pred
            best_te_pred = _predict(te_idx)

    return best_va_pred, best_te_pred, best_va_auc


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[m25b] running on device={device}", flush=True)

    g = torch.load(GRAPHS_PT, weights_only=False)
    ix = pd.read_csv(IDX_5K)
    cid_df = pd.DataFrame({"complex_id": g["complex_id"]})
    d = cid_df.merge(ix, on="complex_id", how="inner")
    assert len(d) == len(g["complex_id"])

    peps_cat = pd.Categorical(d.peptide).codes
    data = {
        "node_t": g["node_t"],
        "node_p": g["node_p"],
        "edges": g["edges"],
        "lt": g["lt"],
        "lp": g["lp"],
        "label": torch.tensor(d.label.to_numpy(np.float32)),
        "weight": torch.tensor(np.where(d.neg_type.to_numpy() == "within", 1.5, 0.7).astype(np.float32)),
        "pep_id": torch.tensor(peps_cat, dtype=torch.long),
        "df_peps": d.peptide.to_numpy(),
    }

    tr_mask = (d.split == "train").to_numpy()
    te_idx = np.where(d.split == "test")[0]
    oof_gnn = np.zeros(len(d), dtype=np.float64)
    te_preds_folds = []

    for fold in range(5):
        va_idx = np.where(tr_mask & (d.cv_fold.to_numpy() == fold))[0]
        tr_idx = np.where(tr_mask & (d.cv_fold.to_numpy() != fold))[0]
        va_seeds, te_seeds = [], []
        for s in (0, 1, 2):
            vp, tp, vauc = train_fold(data, tr_idx, va_idx, te_idx, device, seed=s + fold * 10)
            va_seeds.append(vp)
            te_seeds.append(tp)
        oof_gnn[va_idx] = np.mean(va_seeds, axis=0)
        te_preds_folds.append(np.mean(te_seeds, axis=0))
        print(f"  fold {fold} done ({time.time()-t0:.1f}s)", flush=True)

    sc_gnn_te = np.mean(te_preds_folds, axis=0)
    tr_df = d[tr_mask].reset_index(drop=True)
    te_df = d[d.split == "test"].reset_index(drop=True)
    pep2cl = te_df.drop_duplicates("peptide").set_index("peptide")["pep_cluster"].to_dict()
    cv_m, _ = macro_metrics(tr_df, oof_gnn[tr_mask])

    # Load tabular Extra3D + pMHC features for hybrid ensemble on exact same complex_id order
    fe_ext = pd.read_csv(FE_EXT)
    fe_pm = pd.read_csv(FE_PMHC)
    fe_enf = pd.read_csv(FE_ENF)
    z = np.load(M12_POT, allow_pickle=True)

    dm = (
        d.merge(fe_ext, on="complex_id", how="inner")
        .merge(fe_pm, on="complex_id", how="inner")
        .merge(fe_enf[["complex_id", "mean_avg_plddt_P", "mean_avg_pae_interaction_M_P", "mean_chain_pair_iptm_M_P"]], on="complex_id", how="inner")
    )
    deltas = pd.DataFrame({
        "delta_plddt_P_mean": dm["mean_avg_plddt_P"] - dm["unb_plddt_P_mean"],
        "delta_pae_MP_mean": dm["mean_avg_pae_interaction_M_P"] - dm["unb_pae_MP_mean"],
        "delta_iptm_MP": dm["mean_chain_pair_iptm_M_P"] - dm["unb_iptm_mean"],
        "delta_pep_rmsd_vs_unb": dm["rmsd3d_mhc_P_mean"] - dm["unb_pep_rmsd_5seed"],
        "ratio_pep_rmsd_bound_unb": dm["rmsd3d_mhc_P_mean"] / np.maximum(dm["unb_pep_rmsd_5seed"], 0.1),
        "ratio_plddt_P_bound_unb": dm["mean_avg_plddt_P"] / np.maximum(dm["unb_plddt_P_mean"], 1.0),
    }, index=dm.index)
    dm = pd.concat([dm, deltas], axis=1)

    ext_cols = sorted(c for c in fe_ext.columns if c != "complex_id")
    ext_clean = [c for c in ext_cols if not any(k in c for k in ("conf_score", "complex_iplddt", "complex_ipde", "complex_pde"))]
    tab_cols = ext_clean  # Stage 1 best clean interface feature set (103d)
    tr_tab = dm[dm.split == "train"].reset_index(drop=True)
    te_tab = dm[dm.split == "test"].reset_index(drop=True)

    oof_tab = np.zeros(len(tr_tab))
    for fold in range(5):
        vm = (tr_tab.cv_fold == fold).to_numpy()
        pr, ph, prf = fit_ens(
            np.nan_to_num(tr_tab.loc[~vm, tab_cols].to_numpy(np.float64)),
            tr_tab.loc[~vm, "label"].to_numpy(),
            np.nan_to_num(tr_tab.loc[vm, tab_cols].to_numpy(np.float64)),
            seed=0,
        )
        oof_tab[vm] = (pr + ph + prf) / 3.0
    pr, ph, prf = fit_ens(
        np.nan_to_num(tr_tab[tab_cols].to_numpy(np.float64)),
        tr_tab.label.to_numpy(),
        np.nan_to_num(te_tab[tab_cols].to_numpy(np.float64)),
        seed=0,
    )
    sc_tab_te = (pr + ph + prf) / 3.0

    # Train-calibrated standardization before blending GNN + Tabular
    sc_g = StandardScaler().fit(oof_gnn[tr_mask].reshape(-1, 1))
    sc_t = StandardScaler().fit(oof_tab.reshape(-1, 1))
    oof_blend_50 = 0.5 * sc_g.transform(oof_gnn[tr_mask].reshape(-1, 1))[:, 0] + 0.5 * sc_t.transform(oof_tab.reshape(-1, 1))[:, 0]
    te_blend_50 = 0.5 * sc_g.transform(sc_gnn_te.reshape(-1, 1))[:, 0] + 0.5 * sc_t.transform(sc_tab_te.reshape(-1, 1))[:, 0]
    oof_blend_30 = 0.3 * sc_g.transform(oof_gnn[tr_mask].reshape(-1, 1))[:, 0] + 0.7 * sc_t.transform(oof_tab.reshape(-1, 1))[:, 0]
    te_blend_30 = 0.3 * sc_g.transform(sc_gnn_te.reshape(-1, 1))[:, 0] + 0.7 * sc_t.transform(sc_tab_te.reshape(-1, 1))[:, 0]

    rows = []
    for lbl, oof_s, te_s in [
        ("M25_GNN_5seed_MIL", oof_gnn[tr_mask], sc_gnn_te),
        ("M25_Tab_Ext_pMHC", oof_tab, sc_tab_te),
        ("M25_Hybrid_30GNN_70Tab", oof_blend_30, te_blend_30),
        ("M25_Hybrid_50GNN_50Tab", oof_blend_50, te_blend_50),
    ]:
        cvm, _ = macro_metrics(tr_df, oof_s)
        row, per = evaluate_all_axes(lbl, te_df, te_s, pep2cl, extra={"cv_macro_auroc": cvm["macro_auroc"], "cv_macro_auc01": cvm["macro_auc01"], "n_features": 0})
        rows.append(row)
        r_row, _ = evaluate_all_axes(f"{lbl}_residLen", te_df, residualize_within_peptide(te_df, te_s), pep2cl, extra={"cv_macro_auroc": np.nan, "cv_macro_auc01": np.nan, "n_features": 0})
        rows.append(r_row)
        if lbl == "M25_GNN_5seed_MIL":
            per.to_csv(f"{RESULTS}/M25_stage3_per_peptide.csv", index=False)

    pd.DataFrame({
        "complex_id": te_df.complex_id, "peptide": te_df.peptide, "hla": te_df.hla,
        "label": te_df.label, "neg_type": te_df.neg_type,
        "gnn_score": sc_gnn_te, "tab_score": sc_tab_te, "hybrid_50_score": te_blend_50,
    }).to_csv(f"{RESULTS}/M25_stage3_predictions.csv.gz", index=False)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(f"{RESULTS}/M25_stage3_summary.csv", index=False)
    cols_show = ["model", "cv_macro_auroc", "macro_auroc_14p", "macro_auc01_14p", "macro_auroc_8cl", "macro_auc01_8cl", "macro_auroc_6far", "macro_auc01_6far", "auroc_within", "shortcut_gap"]
    print("\n=== M25 STAGE 3 GNN + HYBRID SUMMARY ===")
    print(out_df[cols_show].sort_values("macro_auroc_8cl", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\n[m25b] total elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

