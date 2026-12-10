"""
Post-hoc analysis, not a new model.

In this benchmark -- and in IMMREP, and in the challenge -- the same TCR is
scored against several peptides. A raw score therefore mixes two things:
"does this TCR look like a binder at all" and "does it prefer THIS peptide".
Only the second is being asked for. Subtracting each TCR's own mean score
removes the first.

The same for the peptide axis: some epitopes attract high scores from every
TCR, which inflates nothing useful once AUROC is computed per peptide, but
matters for the pooled number.

This re-scores every saved prediction file three ways and reports whether the
correction recovers any signal.
"""
import glob, json, os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import sys
sys.path.insert(0, "/data/work/dream/src")
from common import auc01

R = "/data/work/dream/results"


def macro(df, col):
    v = []
    for _, g in df.groupby("peptide"):
        if g.label.nunique() > 1 and g.label.sum() >= 5:
            v.append(roc_auc_score(g.label, g[col]))
    return float(np.mean(v)) if v else np.nan


def macro01(df, col):
    v = []
    for _, g in df.groupby("peptide"):
        if g.label.nunique() > 1 and g.label.sum() >= 5:
            v.append(auc01(g.label.to_numpy(), g[col].to_numpy()))
    return float(np.nanmean(v)) if v else np.nan


rows = []
for f in sorted(glob.glob(f"{R}/*_predictions.csv.gz")):
    name = os.path.basename(f).replace("_predictions.csv.gz", "")
    d = pd.read_csv(f)
    d["tcr"] = d.cdr3a.fillna("") + "|" + d.cdr3b
    d["raw"] = d.score
    d["tcr_centred"] = d.score - d.groupby("tcr").score.transform("mean")
    d["tcr_rank"] = d.groupby("tcr").score.rank(pct=True)
    d["double"] = d.tcr_centred - d.groupby("peptide").tcr_centred.transform("mean")
    r = {"model": name}
    for c in ["raw", "tcr_centred", "tcr_rank", "double"]:
        r[f"macro_auroc_{c}"] = macro(d, c)
    r["macro_auc01_best"] = macro01(d, max(
        ["raw", "tcr_centred", "tcr_rank", "double"],
        key=lambda c: (r[f"macro_auroc_{c}"] if not np.isnan(r[f"macro_auroc_{c}"]) else -1)))
    r["n_scored_per_tcr"] = float(d.groupby("tcr").size().mean())
    rows.append(r)

out = pd.DataFrame(rows)
out.to_csv(f"{R}/ANALYSIS_normalization.csv", index=False)
print(out.round(3).to_string(index=False))
print(f"\nwrote {R}/ANALYSIS_normalization.csv")
