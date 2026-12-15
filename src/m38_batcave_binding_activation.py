#!/usr/bin/env python3
"""M38 — BATCAVE: 활성화 중 결합이 설명하는 몫, 그리고 MHC 앵커 교란.

구조 예측을 전혀 쓰지 않고, 실측 K_d와 실측 활성화가 함께 있는 BATCAVE
부분집합만으로 "붙는 것이 켜지는 것을 얼마나 설명하는가"를 측정한다.
보고서 §5.7의 수치가 이 스크립트에서 나온다.

수행하는 검정
  1. 결합이 활성화의 필요조건인가 / 충분조건인가
  2. '강하게 붙는데 안 켜지는' 변이가 MHC 앵커 위치에 몰려 있는가
  3. 앵커 변이를 제외하면 결합-활성 관계가 얼마나 깨끗해지는가

선행성 (중요)
  이 현상 자체는 BATMAN 원논문이 이미 보고했다 — "there are exceptions;
  for example, for TCR 868Z11, which binds the disulfide-stabilized
  HLA-A02:01 molecule, we found that strong TCR-pMHC binding of many
  mutants is not sufficient for TCR activation" (Banerjee et al.,
  Cell Systems 2025, doi:10.1016/j.cels.2025.101345). 저자들은 앵커도
  전반에서 다루며, 151개 TCR 중 50개는 비앵커 변이만 수집하도록 데이터셋을
  설계했다. 아래 정량화 형태는 논문에서 찾지 못했으나, 방법론적 차이는
  측정 K_d로 강한 결합군을 먼저 조건 지은 것뿐이다.

주의
  - 깨끗한 코호트는 TCR 2개뿐이며, 868Z11은 bispecific TCR + 이황화결합
    고정 HLA(DS-A*02:01)라는 특이 구성이다. 일반 αβ TCR 신호전달로
    일반화하지 않는다.
  - TIL1383I의 K_d는 그림 ΔΔG에서 298 K 가정으로 복원한 값이며 직접
    측정값이 아니다. 또한 이 실험은 앵커 위치를 스캔하지 않았으므로
    앵커 가설의 교차 검증에 쓸 수 없다.
  - 앵커 위치는 HLA-A*02:01의 교과서적 P2/P9를 가정했다. NetMHCpan 등
    제시 예측으로 확인한 것이 아니다.
  - 활성값에 바닥값(검출 한계)이 섞여 있다.
  - 저자들의 전역 NetMHCpan 분석은 제시-활성화 관계가 약하다고 보고한다
    (강한 활성화 비율 0.18 -> 0.23 -> 0.29). 아래 결과와 어느 쪽이
    옳은지 현 데이터로는 가릴 수 없다.

실행:  env/tabpfn/bin/python -I src/m38_batcave_binding_activation.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN_CSV = f"{ROOT}/results/batcave/kd_matched_activation.csv"
OUT_JSON = f"{ROOT}/results/batcave/M38_binding_activation.json"
OUT_CSV = f"{ROOT}/results/batcave/M38_per_position.csv"

# 깨끗한 코호트. anchors = 해당 MHC의 교과서적 앵커 위치 (1-indexed).
COHORTS = {
    "868Z11": {"anchors": {2, 9}, "kd_direct": True},
    "TIL1383I": {"anchors": {2, 9}, "kd_direct": False},
}
DEAD_FRAC = 0.10   # WT 대비 이 비율 이하 = 활성 소실
ALIVE_FRAC = 0.50  # WT 대비 이 비율 이상 = 활성 유지


def single_mut_position(peptide: str, index: str):
    """단일 아미노산 치환이면 그 위치(1-indexed), 아니면 None."""
    if not isinstance(peptide, str) or len(peptide) != len(index):
        return None
    diff = [i + 1 for i, (a, b) in enumerate(zip(peptide, index)) if a != b]
    return diff[0] if len(diff) == 1 else None


def load_clean() -> pd.DataFrame:
    d = pd.read_csv(IN_CSV)
    # 하한 검열값과 중복 기록을 제외한다.
    return d[(d.kd_is_greater != True) & (d.kd_uncensored_unique == True)]  # noqa: E712


def analyze(g: pd.DataFrame, anchors: set) -> dict:
    index = g["index_peptide"].iloc[0]
    g = g.copy()
    g["bind"] = -np.log10(g["kd_value_source_units"].to_numpy(float))  # 클수록 강함
    g["act"] = g["peptide_activity"].to_numpy(float)
    wt = g[g.peptide == index]
    wt_act = float(wt["act"].iloc[0]) if len(wt) else float(g["act"].max())

    out: dict = {
        "assay": str(g["assay"].iloc[0]),
        "mhc": str(g["mhc"].iloc[0]),
        "kd_provenance": str(g["kd_provenance"].iloc[0]),
        "index_peptide": index,
        "n_rows": int(len(g)),
        "wt_activity": wt_act,
        "spearman_bind_act_all": float(spearmanr(g.bind, g.act).statistic),
    }

    # (1) 필요조건 / 충분조건
    med = g["bind"].median()
    strong, weak = g[g.bind >= med], g[g.bind < med]
    dead_strong = strong[strong.act <= DEAD_FRAC * wt_act]
    alive_weak = weak[weak.act >= ALIVE_FRAC * wt_act]
    out["necessity_sufficiency"] = {
        "strong_binders": int(len(strong)),
        "strong_but_dead": int(len(dead_strong)),
        "weak_binders": int(len(weak)),
        "weak_but_active": int(len(alive_weak)),
        "note": "weak_but_active == 0 이면 결합은 필요조건",
    }

    # (2) 단일 변이로 한정해 위치별 분해
    g["pos"] = g["peptide"].map(lambda p: single_mut_position(p, index))
    s = g[g.pos.notna()].copy()
    s["pos"] = s["pos"].astype(int)
    s["is_anchor"] = s.pos.isin(anchors)
    s["dead"] = s.act <= DEAD_FRAC * wt_act
    s["strong"] = s.bind >= s.bind.median()

    per_pos = []
    for p, gg in s.groupby("pos"):
        per_pos.append({
            "position": int(p), "is_anchor": bool(p in anchors), "n": int(len(gg)),
            "median_bind": float(gg.bind.median()), "median_act": float(gg.act.median()),
            "n_dead": int(gg.dead.sum()),
        })
    out["per_position"] = per_pos

    # (3) 강한 결합군 안에서 앵커 여부 x 활성 소실
    sd = s[s.strong]
    a = int(((sd.is_anchor) & (sd.dead)).sum())
    b = int(((sd.is_anchor) & (~sd.dead)).sum())
    c = int(((~sd.is_anchor) & (sd.dead)).sum())
    e = int(((~sd.is_anchor) & (~sd.dead)).sum())
    tbl = {"anchor_dead": a, "anchor_alive": b, "nonanchor_dead": c, "nonanchor_alive": e}
    if min(a + b, c + e) > 0 and min(a + c, b + e) > 0:
        orr, pv = fisher_exact([[a, b], [c, e]])
        tbl["odds_ratio"] = float(orr)
        tbl["fisher_p"] = float(pv)
    out["anchor_vs_death_among_strong_binders"] = tbl

    # (4) 앵커 변이를 빼면 관계가 깨끗해지는가
    strat = {}
    for name, sub in (("all_single_mut", s), ("excluding_anchor", s[~s.is_anchor]),
                      ("anchor_only", s[s.is_anchor])):
        if len(sub) > 5:
            strat[name] = {"spearman": float(spearmanr(sub.bind, sub.act).statistic),
                           "n": int(len(sub))}
    out["spearman_by_anchor_stratum"] = strat
    return out, s


def main() -> None:
    d = load_clean()
    results: dict = {
        "source": "BATCAVE / BATMAN-paper commit 37d8d1ba23921d90736418b7b6cd62a5cdf68a91",
        "citation": "Banerjee et al., Cell Systems 16(8):101345 (2025), doi:10.1016/j.cels.2025.101345",
        "thresholds": {"dead_fraction_of_wt": DEAD_FRAC, "alive_fraction_of_wt": ALIVE_FRAC},
        "caveats": [
            "깨끗한 코호트는 TCR 2개뿐이며 868Z11은 bispecific TCR + DS-HLA라는 특이 구성이다.",
            "TIL1383I의 K_d는 그림에서 복원한 값이고, 이 실험은 앵커 위치를 스캔하지 않았다.",
            "앵커 위치는 A*02:01의 교과서적 P2/P9 가정이며 제시 예측으로 확인하지 않았다.",
            "현상 자체는 BATMAN 원논문이 DS-HLA 단서와 함께 이미 보고했다.",
            "저자들의 전역 NetMHCpan 분석은 제시-활성화 관계가 약하다고 본다(0.18/0.23/0.29).",
        ],
        "cohorts": {},
    }
    frames = []
    for tcr, cfg in COHORTS.items():
        g = d[d.tcr == tcr]
        if g.empty:
            continue
        res, s = analyze(g, cfg["anchors"])
        res["kd_is_directly_measured"] = cfg["kd_direct"]
        res["assumed_anchor_positions"] = sorted(cfg["anchors"])
        results["cohorts"][tcr] = res
        frames.append(s.assign(tcr_name=tcr)[
            ["tcr_name", "peptide", "pos", "is_anchor", "bind", "act", "dead", "strong"]])

    if frames:
        pd.concat(frames, ignore_index=True).to_csv(OUT_CSV, index=False)
    with open(OUT_JSON, "w") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    for tcr, r in results["cohorts"].items():
        print("=" * 72)
        kd = "직접 측정" if r["kd_is_directly_measured"] else "그림에서 복원"
        print("%s | %s | %s | n=%d | 기준 %s | K_d: %s"
              % (tcr, r["assay"], r["mhc"], r["n_rows"], r["index_peptide"], kd))
        ns = r["necessity_sufficiency"]
        print("  Spearman(결합, 활성) 전체 = %.3f" % r["spearman_bind_act_all"])
        print("  결합 상위 50%% 중 활성 소실 : %d / %d" % (ns["strong_but_dead"], ns["strong_binders"]))
        print("  결합 하위 50%% 중 활성 유지 : %d / %d" % (ns["weak_but_active"], ns["weak_binders"]))
        print("\n  위치별 (앵커 표시):")
        for p in r["per_position"]:
            print("    P%-2d n=%2d bind=%.2f act=%9.1f dead=%2d/%-2d%s"
                  % (p["position"], p["n"], p["median_bind"], p["median_act"],
                     p["n_dead"], p["n"], "  <-앵커" if p["is_anchor"] else ""))
        t = r["anchor_vs_death_among_strong_binders"]
        print("\n  강한 결합군: 앵커 %d사망/%d생존, 비앵커 %d사망/%d생존"
              % (t["anchor_dead"], t["anchor_alive"], t["nonanchor_dead"], t["nonanchor_alive"]))
        if "odds_ratio" in t:
            print("    Fisher exact: odds ratio=%.2f  p=%.3g" % (t["odds_ratio"], t["fisher_p"]))
        print("\n  앵커 층별 Spearman:")
        for k, v in r["spearman_by_anchor_stratum"].items():
            print("    %-18s %.3f  (n=%d)" % (k, v["spearman"], v["n"]))
    print("\n기록: %s\n      %s" % (OUT_JSON, OUT_CSV))


if __name__ == "__main__":
    main()
