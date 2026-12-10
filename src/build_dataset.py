"""
CASP-DREAM TAP: build a public-data benchmark that mimics the challenge setting.

Source: VDJdb 2026-11-06 release (records.tsv.gz + chains.tsv.gz).
Output: a TCR(alpha,beta) x peptide x HLA table with binary labels and a
        STRICT UNSEEN-PEPTIDE split (train/test epitopes >= LEV_MIN edit distance apart).

Negatives are generated in two flavours, as in the challenge doc (Fig. 5):
  - within-HLA : same TCR, different peptide presented by the SAME HLA
  - across-HLA : same TCR, peptide from a DIFFERENT HLA
They are tagged so that validation can report them separately -- a big gap means
the model learned "can this peptide be presented" instead of "does this TCR see it".
"""
import gzip, json, random, sys
from collections import defaultdict
import numpy as np
import pandas as pd

RAW = "/data/work/dream/data/raw/vdjdb/vdjdb-2026-11-06"
OUT = "/data/work/dream/data/processed"
SEED = 0
LEV_MIN = 4           # challenge: test peptides >= 4 edits from anything seen
NEG_PER_POS = 3       # 1 within-HLA + 2 across-HLA (approximately)
MIN_EPI_RECORDS = 20  # epitopes with too little data are dropped

random.seed(SEED); np.random.seed(SEED)


def lev(a, b, cap=10):
    """Levenshtein distance, early-exit above cap."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > cap:
            return cap + 1
        prev = cur
    return prev[-1]


def main():
    print("[1] loading VDJdb ...", flush=True)
    rec = pd.read_csv(f"{RAW}/records.tsv.gz", sep="\t", low_memory=False,
                      usecols=["record_id", "species", "mhc_a", "mhc_b", "mhc_class",
                               "antigen_epitope", "antigen_species", "antigen_gene",
                               "vdjdb_score", "reference_id"])
    ch = pd.read_csv(f"{RAW}/chains.tsv.gz", sep="\t", low_memory=False,
                     usecols=["record_id", "gene", "clone_id", "cdr3", "v_segm", "j_segm"])
    print("   records", rec.shape, "chains", ch.shape, flush=True)

    # --- filter to the challenge's setting: human, MHC class I, 8-11mer peptides
    rec = rec[(rec.species == "HomoSapiens") & (rec.mhc_class == "MHCI")]
    rec = rec[rec.antigen_epitope.str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]{8,11}", na=False)]
    rec = rec[rec.mhc_a.str.startswith(("HLA-A", "HLA-B", "HLA-C"), na=False)]
    # keep 4-digit allele resolution only (HLA-A*02:01)
    rec = rec[rec.mhc_a.str.contains(r"\*\d+:\d+", na=False)]
    rec["hla"] = rec.mhc_a.str.extract(r"(HLA-[ABC]\*\d+:\d+)")[0]
    rec = rec.dropna(subset=["hla"])
    print("   after filter:", rec.shape, flush=True)

    # --- join chains, build paired alpha/beta per clone
    ch = ch[ch.gene.isin(["TRA", "TRB"])]
    ch = ch[ch.cdr3.str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]{6,30}", na=False)]
    m = ch.merge(rec, on="record_id", how="inner")
    print("   joined:", m.shape, flush=True)

    key = ["clone_id", "antigen_epitope", "hla"]
    rows = []
    for (clone, epi, hla), g in m.groupby(key, sort=False):
        a = g[g.gene == "TRA"]
        b = g[g.gene == "TRB"]
        rows.append(dict(
            clone_id=clone, peptide=epi, hla=hla,
            cdr3a=a.cdr3.iloc[0] if len(a) else "",
            cdr3b=b.cdr3.iloc[0] if len(b) else "",
            va=a.v_segm.iloc[0] if len(a) else "",
            ja=a.j_segm.iloc[0] if len(a) else "",
            vb=b.v_segm.iloc[0] if len(b) else "",
            jb=b.j_segm.iloc[0] if len(b) else "",
            antigen_species=g.antigen_species.iloc[0],
            antigen_gene=g.antigen_gene.iloc[0],
            vdjdb_score=int(g.vdjdb_score.max()),
            n_ref=g.reference_id.nunique(),
        ))
    pos = pd.DataFrame(rows).drop_duplicates(subset=["cdr3a", "cdr3b", "peptide", "hla"])
    pos = pos[(pos.cdr3b != "")]                       # beta is mandatory
    pos["paired"] = (pos.cdr3a != "").astype(int)
    print("[2] positives:", pos.shape, " paired:", int(pos.paired.sum()), flush=True)

    # drop epitopes with too few TCRs -- they cannot support a split
    cnt = pos.peptide.value_counts()
    keep = cnt[cnt >= MIN_EPI_RECORDS].index
    pos = pos[pos.peptide.isin(keep)].reset_index(drop=True)
    print("   epitopes kept:", pos.peptide.nunique(), " positives:", len(pos), flush=True)

    # --- cluster epitopes so that train/test are >= LEV_MIN apart (single linkage)
    eps = sorted(pos.peptide.unique())
    parent = {e: e for e in eps}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for i in range(len(eps)):
        for j in range(i + 1, len(eps)):
            if lev(eps[i], eps[j], cap=LEV_MIN - 1) < LEV_MIN:
                union(eps[i], eps[j])
    clus = {e: find(e) for e in eps}
    pos["epi_cluster"] = pos.peptide.map(clus)
    print("   epitope clusters:", pos.epi_cluster.nunique(), flush=True)

    # --- split clusters into train / test, holding out ~20% of positives
    rng = random.Random(SEED)
    cl_sizes = pos.groupby("epi_cluster").size().sort_values(ascending=False)
    # greedy: assign largest clusters alternately so neither side is dominated by one epitope
    test_clusters, train_clusters, t_tot, r_tot = set(), set(), 0, 0
    order = list(cl_sizes.items())
    rng.shuffle(order)
    target_test = 0.25 * len(pos)
    for c, n in sorted(order, key=lambda kv: -kv[1]):
        if t_tot < target_test and n < 0.5 * target_test:
            test_clusters.add(c); t_tot += n
        else:
            train_clusters.add(c); r_tot += n
    pos["split"] = np.where(pos.epi_cluster.isin(test_clusters), "test", "train")
    print("   split positives:", pos.split.value_counts().to_dict(), flush=True)
    print("   test epitopes:", pos[pos.split == 'test'].peptide.nunique(),
          " train epitopes:", pos[pos.split == 'train'].peptide.nunique(), flush=True)

    # --- negative sampling, within split (never cross the split boundary)
    out = []
    for sp in ["train", "test"]:
        P = pos[pos.split == sp].reset_index(drop=True)
        # peptide -> set of HLAs it was seen on ; and hla -> peptides
        pep_hla = P.groupby("peptide").hla.agg(lambda s: s.value_counts().index[0]).to_dict()
        by_hla = defaultdict(list)
        for p, h in pep_hla.items():
            by_hla[h].append(p)
        all_peps = list(pep_hla)
        # true partner sets, so a sampled negative is never a known positive
        true_pairs = set(zip(P.cdr3b, P.peptide))
        for r in P.itertuples(index=False):
            d = r._asdict()
            d["label"] = 1; d["neg_type"] = "pos"
            out.append(d)
            same = [p for p in by_hla[r.hla] if p != r.peptide]
            other = [p for p in all_peps if pep_hla[p] != r.hla]
            picks = []
            if same:
                picks += [(p, "within") for p in rng.sample(same, min(1, len(same)))]
            k = NEG_PER_POS - len(picks)
            if other and k > 0:
                picks += [(p, "across") for p in rng.sample(other, min(k, len(other)))]
            for p, kind in picks:
                if (r.cdr3b, p) in true_pairs:
                    continue
                d2 = dict(d)
                d2["peptide"] = p
                d2["hla"] = pep_hla[p]
                d2["label"] = 0
                d2["neg_type"] = kind
                out.append(d2)

    D = pd.DataFrame(out)
    D = D.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    import os
    os.makedirs(OUT, exist_ok=True)
    D.to_csv(f"{OUT}/tap_benchmark.csv", index=False)

    meta = dict(
        source="VDJdb 2026-11-06",
        lev_min=LEV_MIN, neg_per_pos=NEG_PER_POS, min_epi_records=MIN_EPI_RECORDS,
        n_rows=len(D),
        split_counts={k: int(v) for k, v in D.split.value_counts().items()},
        label_counts=D.groupby(["split", "label"]).size().unstack().to_dict(),
        neg_type_counts={k: int(v) for k, v in D.neg_type.value_counts().items()},
        n_peptides_train=int(D[D.split == "train"].peptide.nunique()),
        n_peptides_test=int(D[D.split == "test"].peptide.nunique()),
        n_hla=int(D.hla.nunique()),
        paired_fraction=float(D.paired.mean()),
    )
    with open(f"{OUT}/dataset_meta.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print("[3] wrote", f"{OUT}/tap_benchmark.csv", D.shape, flush=True)
    print(json.dumps(meta, indent=2, default=str), flush=True)

    # sanity: verify the split really is unseen-peptide
    tr = set(D[D.split == "train"].peptide); te = set(D[D.split == "test"].peptide)
    worst = min((lev(a, b, cap=LEV_MIN - 1) for a in te for b in tr), default=99)
    print("   min edit distance test<->train peptide:", worst, "(must be >=", LEV_MIN, ")", flush=True)


if __name__ == "__main__":
    main()
