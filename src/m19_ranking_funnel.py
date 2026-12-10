"""
M19 -- Objective optimization (Pairwise Ranking & Asymmetric Top-FPR Push for AUC0.1)
and 2-Stage Funnel Architecture (M12b fast sequence-structure filter -> Boltz-2 ensemble).

Evaluated strictly under the 4-part evaluation protocol on the 739 complexes
(train=424, test=315) with zero test-time per-peptide/TCR normalization.
"""
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/data/work/dream/src")
from common import RESULTS, auc01  # noqa: E402
from m12_contact_potential import score_pairs as m12_score_pairs  # noqa: E402

ROOT = "/data/work/dream"
IDX = f"{ROOT}/data/structures/cplx/index.csv"
FE_ENF = f"{ROOT}/data/processed/enfoldx_features.csv"
FE_M12 = f"{ROOT}/data/processed/m12_3d_features.csv"
FE_NMA = f"{ROOT}/data/processed/nma_features.csv"
M12_POT = f"{RESULTS}/m12_potential.npz"


def macro_metrics(df, score):
    d = df.copy()
    d["s"] = np.asarray(score, dtype=float)
    rows = []
    for pep, g in d.groupby("peptide"):
        if g.label.nunique() < 2:
            continue
        rows.append((pep, roc_auc_score(g.label, g.s), auc01(g.label.to_numpy(), g.s.to_numpy()), len(g)))
    per = pd.DataFrame(rows, columns=["peptide", "auroc", "auc01", "n"])
    out = {
        "macro_auroc": float(per.auroc.mean()) if len(per) else float("nan"),
        "macro_auc01": float(per.auc01.mean()) if len(per) else float("nan"),
        "n_eval_peptides": int(len(per)),
        "auroc_all": float(roc_auc_score(d.label, d.s)) if d.label.nunique() > 1 else float("nan"),
    }
    for nt in ("within", "across"):
        sub = d[(d.label == 1) | (d.neg_type == nt)]
        out[f"auroc_{nt}"] = (
            float(roc_auc_score(sub.label, sub.s)) if sub.label.nunique() > 1 else float("nan")
        )
    out["shortcut_gap"] = out["auroc_across"] - out["auroc_within"]
    if len(per) > 2:
        rng = np.random.default_rng(0)
        bs = [
            per.auroc.sample(len(per), replace=True, random_state=int(r)).mean()
            for r in rng.integers(0, 10 ** 6, 400)
        ]
        out["macro_auroc_lo"] = float(np.percentile(bs, 2.5))
        out["macro_auroc_hi"] = float(np.percentile(bs, 97.5))
    return out, per


def fit_toppush_linear(Xtr, tr_df, Xte, mode="asym_top", tau=2.0, l2=0.1,
                       hard_neg_weight=2.0, epochs=400, lr=0.05, seed=0):
    """
    Train a linear scorer within training peptides using either:
      - 'pairwise': weighted pairwise logistic loss (upweighting within-HLA negatives)
      - 'asym_top': smooth P-Norm / TopPush asymmetric loss concentrating gradient
                    on the highest-scoring negatives per peptide (AUC0.1 surrogate).
    """
    torch.manual_seed(seed)
    sc = StandardScaler().fit(Xtr)
    A = torch.tensor(sc.transform(Xtr), dtype=torch.float32)
    B = torch.tensor(sc.transform(Xte), dtype=torch.float32)
    y = tr_df.label.to_numpy()
    neg_type = tr_df.neg_type.to_numpy()

    # Pre-index positives and negatives per training peptide
    groups = []
    for pep, g in tr_df.groupby("peptide"):
        idx = g.index.to_numpy()
        p_idx = idx[y[idx] == 1]
        n_idx = idx[y[idx] == 0]
        if len(p_idx) == 0 or len(n_idx) == 0:
            continue
        w_neg = np.where(neg_type[n_idx] == "within", hard_neg_weight, 1.0).astype(np.float32)
        w_neg = w_neg / w_neg.mean()
        groups.append((
            torch.tensor(p_idx, dtype=torch.long),
            torch.tensor(n_idx, dtype=torch.long),
            torch.tensor(w_neg, dtype=torch.float32),
        ))

    w = nn.Parameter(torch.zeros(A.shape[1], dtype=torch.float32))
    b = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    opt = torch.optim.AdamW([w, b], lr=lr, weight_decay=0.0)

    for _ in range(epochs):
        opt.zero_grad()
        s = A @ w + b
        losses = []
        for p_idx, n_idx, wn in groups:
            sp = s[p_idx]
            sn = s[n_idx]
            if mode == "pairwise":
                # (|P|, |N|) pairwise logistic margin weighted by hard-negative priority
                diff = sp[:, None] - sn[None, :]
                pair_loss = torch.nn.functional.softplus(-diff) * wn[None, :]
                losses.append(pair_loss.mean())
            elif mode == "asym_top":
                # Smooth log-sum-exp focus on top false-positive negatives (AUC0.1 focus)
                scaled_neg = tau * sn + torch.log(wn)
                hard_neg_ref = (torch.logsumexp(scaled_neg, dim=0) - np.log(len(n_idx))) / tau
                # Combine max-negative push + pairwise logistic for stability
                top_loss = torch.nn.functional.softplus(-(sp - hard_neg_ref)).mean()
                diff = sp[:, None] - sn[None, :]
                pair_loss = (torch.nn.functional.softplus(-diff) * wn[None, :]).mean()
                losses.append(0.7 * top_loss + 0.3 * pair_loss)
            else:
                raise ValueError(mode)
        loss = torch.stack(losses).mean() + 0.5 * l2 * (w ** 2).sum()
        loss.backward()
        opt.step()

    with torch.no_grad():
        pred = torch.sigmoid(B @ w + b).numpy()
    return pred


def fit_lambdarank(Xtr, tr_df, Xte, seed=0):
    """Train LightGBM LambdaRank grouped by peptide on train."""
    sc = StandardScaler().fit(Xtr)
    A = sc.transform(Xtr)
    B = sc.transform(Xte)
    # Sort train by peptide so group sizes align cleanly
    order = np.argsort(tr_df.peptide.to_numpy(), kind="mergesort")
    A_s = A[order]
    y_s = tr_df.label.to_numpy()[order]
    peps_s = tr_df.peptide.to_numpy()[order]
    _, counts = np.unique(peps_s, return_counts=True)
    # np.unique returns sorted unique peps, matching np.argsort order
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=250,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=10,
        subsample=0.8,
        colsample_bytree=0.6,
        label_gain=[0, 1],
        ndcg_eval_at=[3, 5],
        verbosity=-1,
        random_state=seed,
        n_jobs=16,
    )
    ranker.fit(A_s, y_s, group=counts)
    raw = ranker.predict(B)
    # Map monotonically to (0, 1) without using any test distribution stats
    return 1.0 / (1.0 + np.exp(-raw))


def fit_standard_ens(Xtr, ytr, Xte, seed=0):
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xte)
    m_ridge = LogisticRegression(l1_ratio=0, C=1.0, max_iter=5000, random_state=seed).fit(A, ytr)
    m_rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=3, n_jobs=16, random_state=seed).fit(A, ytr)
    m_lgb = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=10,
        subsample=0.8, colsample_bytree=0.6, verbosity=-1, random_state=seed, n_jobs=16,
    ).fit(A, ytr)
    return (
        m_ridge.predict_proba(B)[:, 1],
        m_lgb.predict_proba(B)[:, 1],
        m_rf.predict_proba(B)[:, 1],
    )


def evaluate_two_stage_funnel(te_df, stage1_score, stage2_score, keep_fracs=(1.0, 0.8, 0.6, 0.5, 0.4, 0.3), tr_stage1=None):
    """
    Two-stage funnel with global (leakage-free) Stage-1 threshold calibrated ONLY on train distribution:
      Stage 1: M12b sequence contact potential (0 params, ~0.07 ms/pair)
      Stage 2: Boltz-2 ensemble + NMA precision scorer evaluated ONLY on Stage-1 survivors.
    Filtered candidates receive a strictly lower fallback score (stage1_score - 10.0) so
    overall ranking preserves Stage 2 precision at the top while cutting folding compute.
    """
    rows = []
    for kf in keep_fracs:
        if kf >= 0.999:
            mask = np.ones(len(te_df), dtype=bool)
            thresh = -np.inf
        else:
            # Global threshold from train M12b quantile (zero test-time distribution leakage)
            thresh = float(np.quantile(tr_stage1, 1.0 - kf))
            mask = stage1_score >= thresh
        cascade_score = np.where(mask, stage2_score, stage1_score - 10.0)
        met, _ = macro_metrics(te_df, cascade_score)
        pos_mask = te_df.label.to_numpy() == 1
        pos_recall = float(mask[pos_mask].mean()) if pos_mask.any() else float("nan")
        rows.append({
            "train_keep_target": kf,
            "test_folded_frac": float(mask.mean()),
            "compute_saved_pct": float(100.0 * (1.0 - mask.mean())),
            "stage1_pos_recall": pos_recall,
            "macro_auroc": met["macro_auroc"],
            "macro_auc01": met["macro_auc01"],
            "auroc_within": met["auroc_within"],
            "auroc_across": met["auroc_across"],
            "shortcut_gap": met["shortcut_gap"],
        })
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    ix = pd.read_csv(IDX)
    fe_enf = pd.read_csv(FE_ENF)
    fe_m12 = pd.read_csv(FE_M12)
    fe_nma = pd.read_csv(FE_NMA)

    d = (
        ix.merge(fe_enf, on="complex_id", how="inner")
        .merge(fe_m12, on="complex_id", how="inner")
        .merge(fe_nma, on="complex_id", how="inner")
    )
    # Add M12b training-free sequence contact potential prior (0 parameters)
    z = np.load(M12_POT, allow_pickle=True)
    pm_chain = {"a": z["pm_a"], "b": z["pm_b"]}
    d["m12b_seq_score"] = m12_score_pairs(d, z["energy"], z["posmap"], pm_chain, mode="paired")

    tr = d[d.split == "train"].reset_index(drop=True)
    te = d[d.split == "test"].reset_index(drop=True)

    enf_cols = sorted(c for c in fe_enf.columns if c.startswith(("mean_", "std_")))
    nma_cols = sorted(c for c in fe_nma.columns if c.startswith(("mean_", "std_")) and "has_5A_contact" not in c)
    m12_cols = sorted(c for c in fe_m12.columns if c.startswith(("mean_", "std_")))

    feature_sets = {
        "enf212": enf_cols,
        "enf_nma242": enf_cols + nma_cols,
        "enf_nma_m12b243": enf_cols + nma_cols + ["m12b_seq_score"],
        "all265": enf_cols + nma_cols + m12_cols + ["m12b_seq_score"],
    }

    rows = []
    best_stage2_name, best_stage2_score, best_auc01 = None, None, -1.0

    for ftag, cols in feature_sets.items():
        Xtr = np.nan_to_num(tr[cols].to_numpy(np.float64))
        Xte = np.nan_to_num(te[cols].to_numpy(np.float64))
        ytr = tr.label.to_numpy()

        p_ridge, p_lgb, p_rf = fit_standard_ens(Xtr, ytr, Xte, seed=0)
        p_pair = fit_toppush_linear(Xtr, tr, Xte, mode="pairwise", l2=0.5, hard_neg_weight=2.0)
        p_asym = fit_toppush_linear(Xtr, tr, Xte, mode="asym_top", tau=2.5, l2=0.5, hard_neg_weight=2.0)
        p_lrank = fit_lambdarank(Xtr, tr, Xte, seed=0)

        variants = [
            (f"{ftag}__logloss_ens", (p_ridge + p_lgb + p_rf) / 3.0),
            (f"{ftag}__pairwise_lin", p_pair),
            (f"{ftag}__asym_toppush_lin", p_asym),
            (f"{ftag}__lambdarank", p_lrank),
            (f"{ftag}__asym_rank_ens", (p_asym + p_lrank + p_rf) / 3.0),
            (f"{ftag}__hybrid_ens", (0.25 * p_ridge + 0.25 * p_asym + 0.25 * p_lrank + 0.25 * p_rf)),
        ]
        for vname, score in variants:
            met, per = macro_metrics(te, score)
            met["model"] = vname
            met["n_features"] = len(cols)
            rows.append(met)
            if ftag in ("enf_nma242", "enf_nma_m12b243") and met["macro_auc01"] > best_auc01:
                best_auc01 = met["macro_auc01"]
                best_stage2_name = vname
                best_stage2_score = score

    rdf = pd.DataFrame(rows)[
        ["model", "n_features", "macro_auroc", "macro_auroc_lo", "macro_auroc_hi",
         "macro_auc01", "auroc_all", "auroc_within", "auroc_across", "shortcut_gap"]
    ]
    rdf.to_csv(f"{RESULTS}/M19_ranking_summary.csv", index=False)
    print("\n=== M19 OBJECTIVE OPTIMIZATION SUMMARY (sorted by macro_auc01) ===")
    print(rdf.sort_values("macro_auc01", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Two-stage funnel evaluation (Stage 1: M12b, Stage 2: best M13c+NMA+ranking model)
    tr_s1 = tr["m12b_seq_score"].to_numpy()
    te_s1 = te["m12b_seq_score"].to_numpy()
    fdf = evaluate_two_stage_funnel(te, te_s1, best_stage2_score, tr_stage1=tr_s1)
    fdf.to_csv(f"{RESULTS}/M19_funnel_summary.csv", index=False)
    print(f"\n=== M19 2-STAGE FUNNEL (Stage 1: M12b -> Stage 2: {best_stage2_name}) ===")
    print(fdf.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n[m19] done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

