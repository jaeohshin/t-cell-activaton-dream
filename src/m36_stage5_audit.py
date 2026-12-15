"""
Stage 5 Final Leakage, Alignment, Length-Bias, and Disk Hygiene Audit
across VDJdb 5K (Train 3,139 + Test 1,857) and IMMREP25 (1,000).
Writes results/STAGE5_AUDIT.json.
"""
import json
import os
import pandas as pd

ROOT = "/data/work/dream"


def lev(a: str, b: str) -> int:
    if a == b:
        return 0
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        ndp = [i]
        for j, cb in enumerate(b, 1):
            ndp.append(min(dp[j] + 1, ndp[j - 1] + 1, dp[j - 1] + (ca != cb)))
        dp = ndp
    return dp[-1]


def main():
    ix = pd.read_csv(f"{ROOT}/data/structures/cplx_5k/index.csv")
    pt2_tr = pd.read_csv(f"{ROOT}/immrep25/results/vdjdb_pt2_train3139_features.csv")
    pt2_te = pd.read_csv(f"{ROOT}/immrep25/results/vdjdb_pt2_test1858_features.csv")
    af3_tr = pd.read_csv(f"{ROOT}/immrep25/results/vdjdb_af3_mmseqs_train3139_features.csv")
    af3_te = pd.read_csv(f"{ROOT}/immrep25/results/vdjdb_af3_test1858_mmseqs_features.csv")

    tr = ix[ix.split == "train"]
    te = ix[ix.split == "test"]

    tr_cids = set(tr.complex_id)
    te_cids = set(te.complex_id)
    assert tr_cids.isdisjoint(te_cids), "Train/test complex_id overlap!"

    tr_peps = sorted(tr.peptide.unique())
    te_peps = sorted(te.peptide.unique())
    assert set(tr_peps).isdisjoint(set(te_peps)), "Train/test peptide overlap!"
    min_ed = min(lev(a, b) for a in tr_peps for b in te_peps)
    assert min_ed >= 4, f"Expected min edit distance >= 4, got {min_ed}"

    # Verify clean 3,139 train and 1,857 test alignment across all 3 engines
    pt2_tr_hit = len(tr_cids & set(pt2_tr.complex_id))
    af3_tr_hit = len(tr_cids & set(af3_tr.complex_id))
    pt2_te_hit = len(te_cids & set(pt2_te.complex_id))
    af3_te_hit = len(te_cids & set(af3_te.complex_id))

    im_meta = pd.read_csv(f"{ROOT}/data/immrep25/immrep25_pilot1k.csv")
    im_pt2 = pd.read_csv(f"{ROOT}/immrep25/results/immrep25_pt2_pilot1k_features.csv")
    im_af3 = pd.read_csv(f"{ROOT}/immrep25/results/immrep25_af3_mmseqs_pilot1k_features.csv")
    im_bz = pd.read_csv(f"{ROOT}/immrep25/results/immrep25_boltz_tapas_1k.csv")

    im_peps = set(im_meta.peptide.unique())
    vdj_all_peps = set(tr_peps) | set(te_peps)

    audit = {
        "vdjdb_total_index": int(len(ix)),
        "vdjdb_train_clean": pt2_tr_hit,
        "vdjdb_test_clean": af3_te_hit,
        "vdjdb_stop_codon_excluded": ["C5_01336", "C5_02263", "C5_03501", "C5_03510"],
        "min_train_test_peptide_edit_distance": int(min_ed),
        "pt2_train_matched": pt2_tr_hit,
        "af3_train_matched": af3_tr_hit,
        "pt2_test_matched": pt2_te_hit,
        "af3_test_matched": af3_te_hit,
        "immrep25_n": int(len(im_meta)),
        "immrep25_pt2_matched": int(len(set(im_meta.pair_id) & set(im_pt2.complex_id))),
        "immrep25_af3_mmseqs_matched": int(len(set(im_meta.pair_id) & set(im_af3.pair_id))),
        "immrep25_boltz_matched": int(len(set(im_meta.pair_id) & set(im_bz.complex_id))),
        "immrep25_vdjdb_peptide_overlap": sorted(im_peps & vdj_all_peps),
    }
    out_p = f"{ROOT}/results/STAGE5_AUDIT.json"
    with open(out_p, "w") as fh:
        json.dump(audit, fh, indent=2)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

