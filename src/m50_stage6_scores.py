"""
Stage 6 part A -- compute every score on the 7,900 sealed complexes.

THIS SCRIPT READS NO IMMREP25 LABEL. It writes the scores to disk and hashes
them, so the record shows the scores were frozen before the seal was opened.
Scoring against labels is part B (m51).

Recipe is docs/08 section 8.5, unchanged:
  Boltz-2  : M32b_PlusMD5 131d LinearRank, fit on the VDJdb train split (3,139)
             and applied here. Reproduction of that fit was verified first --
             Spearman 1.0000 against the pilot's saved predictions.
  AF3      : zero-shot, equal-weight rank average of 4 metrics (playbook 5.3)
  Protenix : zero-shot, equal-weight rank average of 4 metrics (playbook 5.4)
  fusion   : equal-weight rank average, ranked over ALL 7,900 rows as one batch
             (section 8.5: never re-rank inside the 14-peptide gate set)

Also writes the two secondary arms declared in section 8.11 on 2026-12-17
(AF3+PT2) and the CDR3-length control. The secondary arms MUST NOT change this
round's verdict.
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = "/data/work/dream"
sys.path.insert(0, f"{ROOT}/src")

from m23_stage1_eval import FE_EXT, FE_NMA, IDX_5K                      # noqa: E402
from m32_tabpfn_md_nonlinear import engineer_md_asymmetry_features      # noqa: E402
from m35_final_3engine_pipeline import FE_M27, FE_M28, FE_TAPAS, fit_boltz_lin_and_tpf  # noqa: E402

FEAT = f"{ROOT}/data/immrep25/stage3/features"
META = f"{ROOT}/data/immrep25/stage3/stage4_meta.csv"
RAW = f"{ROOT}/data/immrep25/stage3/stage3_7900.csv"
COLS_JSON = f"{ROOT}/runs/final_3engine/M32b_BoltzOnly_features.json"
NETTCR = f"{ROOT}/results/M48_stage5_nettcr_scores.csv"
OUT = f"{ROOT}/results/M50_stage6_scores.csv"
JSN = f"{ROOT}/results/M50_stage6_scores_manifest.json"
N = 7900

AF3_4 = [("af3_mean_iptm_tcrpmhc_mean", +1), ("af3_mean_pae_min_tcrpep", -1),
         ("af3_mean_pdockq2_pmhc", +1), ("af3_mean_tcr_pmhc_hbonds_35a", +1)]
PT2_4 = [("pt2_mean_iptm_tcrpmhc", +1), ("pt2_mean_pae_min_tcrpep", -1),
         ("pt2_mean_gpde_tcrpmhc", -1), ("pt2_mean_tcr_pmhc_hbonds_35a", +1)]


def rank_norm(x):
    return rankdata(np.asarray(x, float), method="average") / (len(x) + 1.0)


def zs(df, spec):
    """Equal-weight rank average of the given signed metrics."""
    return np.mean([rank_norm(s * df[c].to_numpy(float)) for c, s in spec], axis=0)


def main():
    meta = pd.read_csv(META)
    assert len(meta) == N and meta.pair_id.is_unique

    # ---- VDJdb train split, for the Boltz scorer -------------------------
    d = (pd.read_csv(IDX_5K)
         .merge(pd.read_csv(FE_EXT), on="complex_id")
         .merge(pd.read_csv(FE_M27), on="complex_id")
         .merge(pd.read_csv(FE_M28), on="complex_id")
         .merge(pd.read_csv(FE_NMA), on="complex_id")
         .merge(pd.read_csv(FE_TAPAS), on="complex_id"))
    d, _ = engineer_md_asymmetry_features(d)
    tr = d[d.split == "train"].reset_index(drop=True)
    print(f"[m50] VDJdb train {len(tr)}")

    cols = json.load(open(COLS_JSON))["full_train"]
    assert len(cols) == 131

    # ---- IMMREP25 Boltz features ----------------------------------------
    im = meta[["pair_id"]].rename(columns={"pair_id": "complex_id"})
    for f in ("extra_3d", "m27", "m28", "nma", "tapas"):
        im = im.merge(pd.read_csv(f"{FEAT}/stage4_boltz_{f}.csv"), on="complex_id", how="left")
    im, _ = engineer_md_asymmetry_features(im)
    missing = [c for c in cols if c not in im.columns]
    assert not missing, f"missing Boltz columns: {missing[:5]}"
    assert len(im) == N

    boltz, _ = fit_boltz_lin_and_tpf(tr, im, cols, None)
    print(f"[m50] Boltz M32b applied: {len(boltz)} scores")

    # ---- AF3 / Protenix zero-shot ---------------------------------------
    af3 = meta[["pair_id"]].merge(pd.read_csv(f"{FEAT}/stage4_af3_features.csv"), on="pair_id", how="left")
    pt2 = meta[["pair_id"]].rename(columns={"pair_id": "complex_id"}).merge(
        pd.read_csv(f"{FEAT}/stage4_pt2_features.csv"), on="complex_id", how="left")
    assert len(af3) == N and len(pt2) == N
    s_af3, s_pt2 = zs(af3, AF3_4), zs(pt2, PT2_4)

    # ---- length control (section 8.5 baseline 3) -------------------------
    raw = pd.read_csv(RAW, usecols=["pair_id", "tcra_cdr3", "tcrb_cdr3"])
    raw = meta[["pair_id"]].merge(raw, on="pair_id")
    s_len = rank_norm(raw.tcra_cdr3.str.len() + raw.tcrb_cdr3.str.len())

    # ---- fusions, ranked over all 7,900 as ONE batch ---------------------
    r_b, r_a, r_p = rank_norm(boltz), rank_norm(s_af3), rank_norm(s_pt2)
    out = pd.DataFrame({
        "pair_id": meta.pair_id, "peptide": meta.peptide, "hla": meta.hla,
        "s_boltz_m32b": boltz, "s_af3_zs": s_af3, "s_pt2_zs": s_pt2,
        "s_fuse3": (r_b + r_a + r_p) / 3.0,            # primary
        "s_fuse_af3_pt2": (r_a + r_p) / 2.0,           # secondary, 8.11
        "s_len_control": s_len,
    })
    nt = pd.read_csv(NETTCR)[["pair_id", "nettcr_score"]]
    out = out.merge(nt, on="pair_id", how="left")
    assert len(out) == N and out.nettcr_score.notna().all()

    for bad in ("label", "binder"):
        assert bad not in out.columns

    out.to_csv(OUT, index=False)
    h = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
    cs = [c for c in out.columns if c.startswith(("s_", "nettcr"))]
    man = {"rows": N, "sha256": h, "recipe": "docs/08 8.5",
           "boltz_features": len(cols), "vdjdb_train_rows": int(len(tr)),
           "secondary_arms": ["s_fuse_af3_pt2", "s_len_control"],
           "note": "scores frozen before unsealing; no IMMREP25 label read",
           "score_stats": {c: {"min": float(out[c].min()), "max": float(out[c].max()),
                               "mean": float(out[c].mean()), "nan": int(out[c].isna().sum())}
                           for c in cs}}
    json.dump(man, open(JSN, "w"), indent=2)

    print(f"\n{'score':18s} {'min':>8s} {'max':>8s} {'mean':>8s} {'nan':>4s}")
    for c in cs:
        print(f"{c:18s} {out[c].min():8.4f} {out[c].max():8.4f} {out[c].mean():8.4f} {int(out[c].isna().sum()):4d}")
    print(f"\n[m50] sha256 {h[:16]}  -> {OUT}")
    print("[m50] STAGE6A_OK -- 점수 동결 완료, 라벨 미접촉")


if __name__ == "__main__":
    main()
