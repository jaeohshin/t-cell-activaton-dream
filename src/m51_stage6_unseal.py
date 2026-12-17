"""
Stage 6 part B -- THE UNSEALING. Run once (docs/08 section 8.3 rule 2).

Reads the labels of the 14 gate peptides for the first time and fills the
section 8.6 table. The scores it reads were frozen and committed beforehand
(results/M50_stage6_scores.csv, sha256 recorded in its manifest); this script
verifies that hash before doing anything, so the scores cannot have moved.

Metric: macro AUC_0.1, one per peptide then averaged. sklearn's
roc_auc_score(max_fpr=0.1) is McClish-standardised, so random = 0.500 and it is
directly comparable to the published leaderboard (section 8.6).

Secondary arms (declared 2026-12-17, section 8.11) are reported but MUST NOT
change the verdict.
"""
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = "/data/work/dream"
SCORES = f"{ROOT}/results/M50_stage6_scores.csv"
MANIFEST = f"{ROOT}/results/M50_stage6_scores_manifest.json"
RAW = f"{ROOT}/data/immrep25/stage3/stage3_7900.csv"
OUT = f"{ROOT}/results/M51_stage6_gate.json"
PERPEP = f"{ROOT}/results/M51_stage6_per_peptide.csv"
BOOT = 10000
SEED = 20261217

ARMS = {
    "3엔진 융합 (주 게이트)": "s_fuse3",
    "AF3 단독": "s_af3_zs",
    "Protenix 단독": "s_pt2_zs",
    "Boltz M32b 단독": "s_boltz_m32b",
    "NetTCR 재학습": "nettcr_score",
    "[보조] AF3+PT2": "s_fuse_af3_pt2",
    "[보조] CDR3 길이 대조": "s_len_control",
}


def macro(df, col):
    """AUC_0.1 per peptide, then the mean. Peptides with one class are skipped."""
    v = []
    for _, g in df.groupby("peptide"):
        if g.label.nunique() == 2:
            v.append(roc_auc_score(g.label, g[col], max_fpr=0.1))
    return float(np.mean(v)), v


def boot_diff(df, a, b, rng):
    """Peptide-level paired bootstrap of macro(a) - macro(b)."""
    peps = df.peptide.unique()
    per = {p: (roc_auc_score(g.label, g[a], max_fpr=0.1),
               roc_auc_score(g.label, g[b], max_fpr=0.1))
           for p, g in df.groupby("peptide") if g.label.nunique() == 2}
    d = np.array([per[p][0] - per[p][1] for p in peps if p in per])
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(BOOT)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def verdict(x):
    if x >= 0.60: return "최상 — 공개 1위(0.601) 수준"
    if x >= 0.55: return "통과 — 제출물 상위 10.3% 구간"
    if x >= 0.52: return "조건부 — 중위권"
    return "실패 — 제출물 절반이 있는 구간"


def main():
    man = json.load(open(MANIFEST))
    h = hashlib.sha256(open(SCORES, "rb").read()).hexdigest()
    if h != man["sha256"]:
        sys.exit(f"[m51] score file changed since it was frozen\n  frozen {man['sha256']}\n  now    {h}")
    print(f"[m51] score hash verified {h[:16]}")

    s = pd.read_csv(SCORES)
    raw = pd.read_csv(RAW, usecols=["pair_id", "label", "gate_set"])
    df = s.merge(raw, on="pair_id")
    g = df[df.gate_set].reset_index(drop=True)      # <-- the seal opens here
    print(f"[m51] gate set: {len(g)} rows, {g.peptide.nunique()} peptides, "
          f"{int(g.label.sum())} positives\n")

    rng = np.random.default_rng(SEED)
    res, rows = {}, []
    print(f"{'팔':26s} {'macro AUC0.1':>13s}")
    print("-" * 42)
    for name, col in ARMS.items():
        m, per = macro(g, col)
        res[name] = m
        print(f"{name:26s} {m:13.4f}")
        for (p, gg), v in zip(g.groupby("peptide"), per):
            rows.append({"peptide": p, "hla": gg.hla.iloc[0], "arm": name, "auc01": v,
                         "n": len(gg), "n_pos": int(gg.label.sum())})
    pd.DataFrame(rows).to_csv(PERPEP, index=False)

    main_v = res["3엔진 융합 (주 게이트)"]
    print(f"\n{'='*58}\n주 게이트: {main_v:.4f}  ->  {verdict(main_v)}\n{'='*58}")

    print("\n부 게이트 (펩타이드 paired bootstrap 95% CI)")
    subs = [("다엔진 > AF3 단독", "s_fuse3", "s_af3_zs", 0.02),
            ("서열 모델을 이김", "s_fuse3", "nettcr_score", 0.03)]
    out_sub = {}
    for label, a, b, thr in subs:
        d, lo, hi = boot_diff(g, a, b, rng)
        ok = "통과" if d >= thr else "미달"
        sig = "구분 불가 (CI가 0 포함)" if lo <= 0 <= hi else "유의"
        print(f"  {label:20s} {d:+.4f} [{lo:+.4f}, {hi:+.4f}]  기준 +{thr:.2f} -> {ok} / {sig}")
        out_sub[label] = {"diff": d, "ci": [lo, hi], "threshold": thr,
                          "pass": bool(d >= thr), "ci_excludes_zero": bool(not (lo <= 0 <= hi))}
    lc = res["[보조] CDR3 길이 대조"]
    print(f"  {'길이 대조 <= 0.53':20s} {lc:.4f} -> {'통과' if lc <= 0.53 else '경고: 설계 결함 신호'}")

    print("\n[보조 — 판정에 사용하지 않음, docs/08 8.11]")
    for label, a, b in [("(AF3+PT2) - AF3", "s_fuse_af3_pt2", "s_af3_zs"),
                        ("3엔진 - (AF3+PT2)", "s_fuse3", "s_fuse_af3_pt2")]:
        d, lo, hi = boot_diff(g, a, b, rng)
        print(f"  {label:20s} {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        out_sub[f"[보조] {label}"] = {"diff": d, "ci": [lo, hi], "verdict_use": False}

    print("\nHLA별 분리 (주 게이트 팔)")
    by_hla = {}
    for hla, gg in g.groupby("hla"):
        m, _ = macro(gg, "s_fuse3")
        by_hla[hla] = m
        print(f"  {hla:10s} {m:.4f}  ({gg.peptide.nunique()}종)")

    json.dump({"gate_rows": int(len(g)), "peptides": int(g.peptide.nunique()),
               "arms": res, "main_gate": main_v, "verdict": verdict(main_v),
               "sub_gates": out_sub, "by_hla": by_hla,
               "score_sha256": h, "bootstrap": BOOT, "seed": SEED},
              open(OUT, "w"), indent=2, ensure_ascii=False)
    print(f"\n-> {OUT}\n-> {PERPEP}")


if __name__ == "__main__":
    main()
