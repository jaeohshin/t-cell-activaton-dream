"""Shared data loading, HLA pseudosequences, and the evaluation protocol."""
import json, os, re
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROC = "/data/work/dream/data/processed"
RESULTS = "/data/work/dream/results"
AA = "ACDEFGHIKLMNPQRSTVWY"

# NetMHCpan-style pseudosequence positions (1-based, mature class I heavy chain).
# These 34 positions line the peptide-binding groove.
PSEUDO_POS = [7, 9, 24, 45, 59, 62, 63, 66, 67, 69, 70, 73, 74, 76, 77, 80, 81,
              84, 95, 97, 99, 114, 116, 118, 143, 147, 150, 152, 156, 158, 159,
              163, 167, 171]


def build_hla_pseudo(fasta="/data/work/dream/data/raw/hla_prot.fasta"):
    """allele (HLA-A*02:01) -> 34-residue groove pseudosequence."""
    cache = f"{PROC}/hla_pseudo.json"
    if os.path.exists(cache):
        return json.load(open(cache))
    seqs = {}
    name, buf = None, []
    def flush():
        if name and buf:
            seqs.setdefault(name, "".join(buf))
    with open(fasta) as f:
        for line in f:
            if line.startswith(">"):
                flush()
                parts = line[1:].split()
                allele = parts[1] if len(parts) > 1 else parts[0]
                m = re.match(r"([ABC])\*(\d+):(\d+)", allele)
                name = f"HLA-{m.group(1)}*{m.group(2)}:{m.group(3)}" if m else None
                buf = []
            else:
                buf.append(line.strip())
    flush()
    out = {}
    for allele, s in seqs.items():
        i = s.find("GSHSMRYF")          # mature class I heavy chain starts here
        if i < 0:
            i = s.find("SHSMRYF") - 1
        if i < 0:
            continue
        mature = s[i:]
        if len(mature) < 180:
            continue
        ps = "".join(mature[p - 1] if p - 1 < len(mature) else "X" for p in PSEUDO_POS)
        out[allele] = ps
    os.makedirs(PROC, exist_ok=True)
    json.dump(out, open(cache, "w"))
    return out


def load_data():
    D = pd.read_csv(f"{PROC}/tap_benchmark.csv")
    D["cdr3a"] = D.cdr3a.fillna("")
    pseudo = build_hla_pseudo()
    # fall back to the most common allele of the same gene if a rare one is missing
    fallback = {"A": pseudo.get("HLA-A*02:01", "X" * 34),
                "B": pseudo.get("HLA-B*07:02", "X" * 34),
                "C": pseudo.get("HLA-C*07:01", "X" * 34)}
    D["hla_pseudo"] = [pseudo.get(h, fallback.get(h[4], "X" * 34)) for h in D.hla]
    miss = sum(h not in pseudo for h in D.hla.unique())
    print(f"[data] {len(D)} rows, {D.hla.nunique()} alleles ({miss} without pseudoseq)")
    tr = D[D.split == "train"].reset_index(drop=True)
    te = D[D.split == "test"].reset_index(drop=True)
    return tr, te


# ---------------------------------------------------------------- evaluation
def auc01(y, s):
    """Partial AUROC up to FPR=0.1, normalised to [0,1] -- the IMMREP metric."""
    y = np.asarray(y); s = np.asarray(s)
    if y.min() == y.max():
        return np.nan
    order = np.argsort(-s)
    y = y[order]
    P, N = y.sum(), (1 - y).sum()
    tp = np.cumsum(y) / P
    fp = np.cumsum(1 - y) / N
    k = np.searchsorted(fp, 0.1, side="right")
    if k == 0:
        return 0.0
    x = np.concatenate([[0], fp[:k], [0.1]])
    yv = np.concatenate([[0], tp[:k], [tp[k - 1] if k else 0]])
    # np.trapz was removed in NumPy 2.0 in favour of np.trapezoid
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(yv, x) / 0.1)


def evaluate(te, scores, name, notes="", extra=None):
    """Scores the test split the way the challenge/IMMREP would."""
    df = te.copy()
    df["score"] = np.asarray(scores, dtype=float)

    def safe(fn, y, s):
        try:
            return float(fn(y, s)) if len(set(y)) > 1 else np.nan
        except Exception:
            return np.nan

    res = {"model": name, "notes": notes}
    res["auroc_all"] = safe(roc_auc_score, df.label, df.score)
    res["auc01_all"] = safe(auc01, df.label, df.score)

    # per-peptide, then macro -- stops one abundant epitope dominating
    per = []
    for pep, g in df.groupby("peptide"):
        if g.label.nunique() < 2 or g.label.sum() < 5:
            continue
        per.append({"peptide": pep, "n": len(g), "n_pos": int(g.label.sum()),
                    "auroc": safe(roc_auc_score, g.label, g.score),
                    "auc01": safe(auc01, g.label, g.score)})
    per = pd.DataFrame(per)
    res["macro_auroc"] = float(np.nanmean(per.auroc)) if len(per) else np.nan
    res["macro_auc01"] = float(np.nanmean(per.auc01)) if len(per) else np.nan
    res["n_eval_peptides"] = int(len(per))

    # the shortcut check: within-HLA vs across-HLA negatives, scored separately
    for kind in ["within", "across"]:
        sub = df[(df.label == 1) | (df.neg_type == kind)]
        res[f"auroc_{kind}"] = safe(roc_auc_score, sub.label, sub.score)
    res["shortcut_gap"] = (res["auroc_across"] - res["auroc_within"]
                           if not (np.isnan(res["auroc_across"]) or np.isnan(res["auroc_within"]))
                           else np.nan)

    if extra:
        res.update(extra)

    os.makedirs(RESULTS, exist_ok=True)
    per.to_csv(f"{RESULTS}/{name}_per_peptide.csv", index=False)
    df[["peptide", "hla", "cdr3a", "cdr3b", "label", "neg_type", "score"]].to_csv(
        f"{RESULTS}/{name}_predictions.csv.gz", index=False, compression="gzip")
    with open(f"{RESULTS}/{name}_metrics.json", "w") as f:
        json.dump(res, f, indent=2)

    print(f"\n=== {name} ===")
    for k, v in res.items():
        print(f"  {k:18s} {v}")
    return res


def seen_val_split(tr, frac=0.12, seed=0):
    """Hold out whole TCR clones, keeping peptides shared with the fit set.

    This is the 'seen peptide' setting that most published numbers come from:
    the TCR is new, the epitope is not. Comparing it with the unseen-peptide
    test split is the whole point of the exercise.
    """
    rng = np.random.RandomState(seed)
    clones = tr.clone_id.unique()
    val_clones = set(rng.choice(clones, size=int(len(clones) * frac), replace=False))
    vm = tr.clone_id.isin(val_clones).to_numpy()
    return ~vm, vm


def quick_metrics(df, scores):
    """AUROC / macro-AUROC on an arbitrary frame, for the seen-peptide report."""
    d = df.copy(); d["score"] = np.asarray(scores, dtype=float)
    try:
        a = float(roc_auc_score(d.label, d.score))
    except Exception:
        a = np.nan
    per = [roc_auc_score(g.label, g.score) for _, g in d.groupby("peptide")
           if g.label.nunique() > 1 and g.label.sum() >= 5]
    return {"seen_auroc": a,
            "seen_macro_auroc": float(np.mean(per)) if per else np.nan,
            "seen_n_peptides": len(per)}


def seq_pad(s, L, pad="-"):
    s = s[:L]
    return s + pad * (L - len(s))
