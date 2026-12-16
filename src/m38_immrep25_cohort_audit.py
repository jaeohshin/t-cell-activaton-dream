"""Audit the full IMMREP25 cohort before folding: composition, pilot coverage,
VDJdb overlap, and the MSA work still required.

Writes results/M38_immrep25_cohort_audit.json. Reads only; folds nothing.
"""
import itertools
import json
import os

import pandas as pd

ROOT = "/data/work/dream"
RAW = f"{ROOT}/data/immrep25/raw/immrep2025_for_release.tsv"
PILOT = f"{ROOT}/data/immrep25/immrep25_pilot1k.csv"
BENCH = f"{ROOT}/data/processed/tap_benchmark.csv"
OUT = f"{ROOT}/results/M38_immrep25_cohort_audit.json"

PILOT_FEATURES = {
    "af3_mmseqs": f"{ROOT}/immrep25/results/immrep25_af3_mmseqs_pilot1k_features.csv",
    "pt2_mmseqs": f"{ROOT}/immrep25/results/immrep25_pt2_pilot1k_features.csv",
    "af3_msafree": f"{ROOT}/immrep25/results/pilot1k_af3_features.csv",
}


def lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def key(d):
    return (
        d.tcra_cdr3.astype(str)
        + "|"
        + d.tcrb_cdr3.astype(str)
        + "|"
        + d.peptide.astype(str)
        + "|"
        + d.hla.astype(str)
    )


def chains(d):
    return (
        set(d.tcra_trimmed) | set(d.tcrb_trimmed) | set(d.peptide) | set(d.hla_trimmed)
    )


def main():
    im = pd.read_csv(RAW, sep="\t")
    pi = pd.read_csv(PILOT)
    bench = pd.read_csv(BENCH)

    rep = {}

    # --- 1. composition -------------------------------------------------
    rep["composition"] = {
        "rows": int(len(im)),
        "positives": int((im.label == 1).sum()),
        "negatives": int((im.label == 0).sum()),
        "n_peptides": int(im.peptide.nunique()),
        "n_unique_tcr": int((im.tcra_cdr3 + "|" + im.tcrb_cdr3).nunique()),
        "peptide_lengths": sorted({len(p) for p in im.peptide.unique()}),
        "hla": {h: int(g.peptide.nunique()) for h, g in im.groupby("hla")},
        "rows_per_peptide": sorted(im.groupby("peptide").size().unique().tolist()),
        "positives_per_peptide": sorted(
            im.groupby("peptide").label.sum().unique().tolist()
        ),
    }
    # every negative shares its HLA with the TCR's positive -> all within-HLA
    tcr_hla = im.groupby(im.tcra_cdr3 + "|" + im.tcrb_cdr3).hla.nunique()
    rep["composition"]["all_negatives_within_hla"] = bool((tcr_hla == 1).all())

    # --- 2. pilot coverage ----------------------------------------------
    im["_k"], pi["_k"] = key(im), key(pi)
    pilot_peps = sorted(pi.peptide.unique())
    sealed = sorted(set(im.peptide.unique()) - set(pilot_peps))
    rep["pilot_coverage"] = {
        "pilot_rows": int(len(pi)),
        "pilot_is_subset_of_full": bool(pi._k.isin(set(im._k)).all()),
        "pilot_unique_tcr": int((pi.tcra_cdr3 + "|" + pi.tcrb_cdr3).nunique()),
        "consumed_peptides": pilot_peps,
        "sealed_peptides": sealed,
        "rows_unfolded_total": int(len(im) - len(pi)),
        "rows_sealed_16": int(im.peptide.isin(sealed).sum()),
        "rows_consumed_4_remaining": int(
            im.peptide.isin(pilot_peps).sum() - len(pi)
        ),
        "pilot_feature_rows": {
            k: (int(len(pd.read_csv(v))) if os.path.exists(v) else None)
            for k, v in PILOT_FEATURES.items()
        },
    }

    # --- 3. VDJdb overlap -------------------------------------------------
    bench["_tcr"] = bench.cdr3a.astype(str) + "|" + bench.cdr3b.astype(str)
    im["_tcr"] = im.tcra_cdr3.astype(str) + "|" + im.tcrb_cdr3.astype(str)
    train_p = set(bench[bench.split == "train"].peptide.unique())
    test_p = set(bench[bench.split == "test"].peptide.unique())
    im_p = set(im.peptide.unique())

    dist = {}
    for p in sorted(im_p):
        d, q = min((lev(p, r), r) for r in train_p)
        dist[p] = {"min_edit_to_vdjdb_train": int(d), "nearest": q}

    shared = im.merge(
        bench[["_tcr", "peptide", "label"]],
        on=["_tcr", "peptide"],
        suffixes=("_im", "_vd"),
    )
    rep["vdjdb_overlap"] = {
        "shared_peptides_with_train": sorted(im_p & train_p),
        "shared_peptides_with_test": sorted(im_p & test_p),
        "shared_tcr_alpha_beta": int(len(set(im._tcr) & set(bench._tcr))),
        "shared_cdr3b_only": int(
            len(set(im.tcrb_cdr3.astype(str)) & set(bench.cdr3b.astype(str)))
        ),
        "shared_tcr_peptide_pairs": int(len(shared)),
        "min_edit_distance_overall": int(
            min(v["min_edit_to_vdjdb_train"] for v in dist.values())
        ),
        "peptides_at_edit_distance_4": [
            p for p, v in dist.items() if v["min_edit_to_vdjdb_train"] == 4
        ],
        "per_peptide": dist,
    }

    # --- 4. MSA work remaining -------------------------------------------
    full_c, pilot_c = chains(im), chains(pi)
    rep["msa_remaining"] = {
        "unique_chains_full": int(len(full_c)),
        "unique_chains_pilot": int(len(pilot_c)),
        "new_chains_needed": int(len(full_c - pilot_c)),
        "new_tcra": int(len(set(im.tcra_trimmed) - pilot_c)),
        "new_tcrb": int(len(set(im.tcrb_trimmed) - pilot_c)),
        "new_peptides": int(len(set(im.peptide) - pilot_c)),
        "new_hla": int(len(set(im.hla_trimmed) - pilot_c)),
    }

    # --- 5. cross-reactivity floor in VDJdb (context for assumed negatives)
    pos = bench[bench.label == 1]
    g = pos.groupby("_tcr").peptide.nunique()
    sub = pos.groupby("_tcr").filter(lambda x: x.peptide.nunique() >= 2)
    same = diff = 0
    for _, grp in sub.groupby("_tcr"):
        u = grp.drop_duplicates(["peptide", "hla"])[["peptide", "hla"]].values.tolist()
        for (p1, h1), (p2, h2) in itertools.combinations(u, 2):
            if p1 == p2:
                continue
            same, diff = (same + 1, diff) if h1 == h2 else (same, diff + 1)
    rep["vdjdb_crossreactivity_floor"] = {
        "unique_tcr_positive": int(len(g)),
        "tcr_with_2plus_peptides": int((g >= 2).sum()),
        "fraction": round(float((g >= 2).mean()), 4),
        "max_peptides_per_tcr": int(g.max()),
        "crossreactive_target_pairs_same_hla": same,
        "crossreactive_target_pairs_diff_hla": diff,
        "note": "floor only: VDJdb records tested pairs, not untested non-binders",
    }

    with open(OUT, "w") as fh:
        json.dump(rep, fh, indent=2, ensure_ascii=False)
    print(f"wrote {OUT}")
    print(json.dumps(rep["pilot_coverage"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
