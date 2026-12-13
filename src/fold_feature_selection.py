"""Vectorized equivalent of within-peptide AUROC feature selection."""
import numpy as np
from scipy.stats import rankdata


def select_compact_within_features(df_fit, candidate_cols, k=30):
    sub = df_fit[(df_fit.label == 1) | (df_fit.neg_type == 'within')]
    if not candidate_cols:
        return [], []
    raw = df_fit[candidate_cols].to_numpy(np.float64)
    usable = ~(np.std(raw, axis=0) < 1e-9) & (np.isnan(raw).mean(axis=0) <= .05)
    vals = np.nan_to_num(raw)
    sums = np.zeros(len(candidate_cols)); counts = np.zeros(len(candidate_cols))
    for _, group in sub.groupby('peptide'):
        if group.label.nunique() != 2 or len(group) < 8:
            continue
        x = vals[group.index.to_numpy()]
        valid = np.std(x, axis=0) >= 1e-9
        pos = group.label.to_numpy() == 1
        npos, nneg = pos.sum(), (~pos).sum()
        ranks = rankdata(x, axis=0, method='average')
        auc = (ranks[pos].sum(axis=0) - npos * (npos + 1) / 2) / (npos * nneg)
        sums[valid] += auc[valid]; counts[valid] += 1
    scored = []
    for j, c in enumerate(candidate_cols):
        if usable[j] and counts[j]:
            mean = float(sums[j] / counts[j])
            scored.append((abs(mean - .5), mean, c))
    scored.sort(reverse=True)
    # Recompute the shortlist with the original ROC implementation, preserving
    # floating-point tie ordering at the selection boundary exactly.
    if not scored or k <= 0:
        return [], []
    cutoff = scored[min(k, len(scored)) - 1][0]
    shortlist = [c for score, _, c in scored if score >= cutoff - 1e-12]
    from m30_roadmap3_diff_compact import select_compact_within_features as original
    return original(df_fit, shortlist, k=k)
