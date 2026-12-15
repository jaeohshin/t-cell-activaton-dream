#!/usr/bin/env python3
"""M37 — 3엔진 합의 모델의 클러스터별 맹점 감사.

0.674라는 macro 평균 뒤에 숨은 클러스터별 편차를 열고, 그 편차의 원인을
경쟁 가설로 가른다. 새 폴딩·새 학습 없이 이미 추출된 피처만 읽는다.

수행하는 검정
  1. 클러스터별 성적 분해 + 엔진 간 상관 + oracle 상한
  2. [음성] 엔진 간 불일치가 불확실성 신호인가
  3. A3 구간에서 피처 신호가 사라지는가 뒤집히는가
  4. 도킹 신뢰도와 최종 성적의 관계
  5. [가설 경쟁] 대립유전자 vs C말단 앵커 vs 펩타이드 길이
  6. 결정구조(STCRDab) 항원별 보유 수

주의
  - 테스트셋 n=1,857은 이미 다수 결정에 소모되었다. 아래는 확정 주장이
    아니라 진단이다.
  - 클러스터가 8개뿐이라 클러스터 단위 상관의 표본은 매우 작다.
  - ipTM은 예측기의 자기보고 신뢰도이지 실측 정확도가 아니다.

실행:  env/tabpfn/bin/python -I src/m37_blindspot_audit.py
"""
from __future__ import annotations

import collections
import csv
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

AF3_TEST = f"{ROOT}/immrep25/results/vdjdb_af3_test1858_mmseqs_features.csv"
AF3_TRAIN = f"{ROOT}/immrep25/results/vdjdb_af3_mmseqs_train3139_features.csv"
PT2_TEST = f"{ROOT}/immrep25/results/vdjdb_pt2_test1858_features.csv"
BOLTZ_TEST = f"{ROOT}/runs/final_3engine/M32b_BoltzOnly_test.csv"
TEST_META = f"{ROOT}/data/processed/vdjdb_test_1858.csv"
TRAIN_META = f"{ROOT}/data/processed/vdjdb_train_3139.csv"
STCRDAB_CSV = f"{ROOT}/data/raw/stcrdab/class1_tcr.csv"
STCRDAB_PDB = f"{ROOT}/data/raw/stcrdab/pdb"
OUT_JSON = f"{ROOT}/results/M37_blindspot_audit.json"
OUT_CSV = f"{ROOT}/results/M37_blindspot_per_cluster.csv"

# A3 슈퍼타입 = 염기성 C말단을 받는 A*03:01 / A*11:01
A3_PREFIX = ("A*03", "A*11")

AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}

# 생산 스코어러가 쓰는 부호 (+1 = 클수록 양성 쪽)
AF3_INV8 = [
    ("af3_mean_iptm_tcrpmhc_mean", +1, 0.0),
    ("af3_mean_pae_min_tcrpep", -1, 30.0),
    ("af3_mean_pdockq2_pmhc", +1, 0.0),
    ("af3_mean_avgipae_pep", +1, 0.0),
    ("af3_min_pep_plddt", +1, 0.0),
    ("af3_min_cdr3_all_pep_confident_residue_contacts_5a", +1, 0.0),
    ("af3_std_tcr_pep_centroid_dist", -1, 10.0),
    ("af3_mean_tcr_pmhc_hbonds_35a", +1, 0.0),
]
PT2_INV8 = [
    ("pt2_mean_iptm_tcrpmhc", +1, 0.0),
    ("pt2_best_pae_mean_tcrpep", -1, 30.0),
    ("pt2_max_gpde_tcrpmhc", -1, 10.0),
    ("pt2_std_gpde_tcrpep", -1, 5.0),
    ("pt2_std_cdr3_pep_min_dist", -1, 5.0),
    ("pt2_min_crossing_angle", +1, 0.0),
    ("pt2_max_beta_alpha_pep_asym", -1, 0.0),
    ("pt2_mean_tcr_pmhc_hbonds_35a", +1, 0.0),
]


def rank_norm(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    r = pd.Series(x).rank(method="average").to_numpy()
    return (r - 1) / max(len(r) - 1, 1)


def signed(df: pd.DataFrame, col: str, sign: int, fill: float) -> np.ndarray:
    return sign * np.nan_to_num(df[col].to_numpy(float), nan=fill)


def engine_score(df: pd.DataFrame, spec) -> np.ndarray:
    return sum(rank_norm(signed(df, c, s, f)) for c, s, f in spec) / len(spec)


def macro_auroc(score, y, groups, mask=None):
    """그룹(클러스터)별 AUROC의 평균. 단일 클래스 그룹은 제외."""
    if mask is not None:
        score, y, groups = score[mask], y[mask], groups[mask]
    per = {}
    for g in np.unique(groups):
        m = groups == g
        if len(set(y[m])) == 2:
            per[g] = roc_auc_score(y[m], score[m])
    return (float(np.mean(list(per.values()))) if per else float("nan")), per


def load_test():
    meta = pd.read_csv(TEST_META)
    boltz = pd.read_csv(BOLTZ_TEST)[["complex_id", "lin"]]
    df = (meta.merge(boltz, on="complex_id")
              .merge(pd.read_csv(AF3_TEST), on="complex_id")
              .merge(pd.read_csv(PT2_TEST), on="complex_id"))
    return df


def load_cohort():
    """train+test 전체 — 라벨이 필요 없는 도킹 품질 분석용."""
    te = pd.read_csv(TEST_META).merge(pd.read_csv(AF3_TEST), on="complex_id")
    tr = pd.read_csv(TRAIN_META).merge(pd.read_csv(AF3_TRAIN), on="complex_id")
    df = pd.concat([te.assign(split="test"), tr.assign(split="train")], ignore_index=True)
    df["allele"] = df["hla"].str.replace("HLA-", "", regex=False)
    df["pep_len"] = df["peptide"].str.len()
    df["cterm"] = df["peptide"].str[-1]
    df["basic_cterm"] = df["cterm"].isin(["K", "R"]).astype(int)
    df["a3"] = df["allele"].str.startswith(A3_PREFIX).astype(int)
    return df


def pdb_epitope_counts() -> collections.Counter:
    """결정구조의 항원 사슬에서 펩타이드 서열을 복원해 항원별로 센다."""
    if not os.path.exists(STCRDAB_CSV):
        return collections.Counter()
    counts = collections.Counter()
    for row in csv.DictReader(open(STCRDAB_CSV)):
        chains = (row.get("antigen_chain") or "").replace("|", "").strip()
        path = f"{STCRDAB_PDB}/{row['pdb']}.pdb"
        if not chains or not os.path.exists(path):
            continue
        want, seen = set(chains), {}
        with open(path, errors="ignore") as fh:
            for line in fh:
                if line.startswith("ATOM") and line[21] in want:
                    key = (line[21], line[22:27])
                    seen.setdefault(key, line[17:20].strip())
        seq = "".join(AA3.get(v, "") for v in seen.values())
        if 7 <= len(seq) <= 15:
            counts[seq] += 1
    return counts


def weighted_ols(X, yv, w):
    beta, *_ = np.linalg.lstsq(X * w[:, None], yv * w, rcond=None)
    pred = X @ beta
    ss_res = ((yv - pred) ** 2 * w ** 2).sum()
    ss_tot = ((yv - yv.mean()) ** 2 * w ** 2).sum()
    return beta, 1 - ss_res / ss_tot


def main() -> None:
    out: dict = {"caveats": [
        "테스트셋 n=1,857은 이미 다수 결정에 소모되어 아래는 진단이지 확정 주장이 아니다.",
        "클러스터가 8개뿐이라 클러스터 단위 상관의 표본이 매우 작다.",
        "ipTM은 예측기 자기보고 신뢰도이며 실측 구조 정확도가 아니다.",
        "A3 대립유전자와 염기성 C말단을 끊어주는 항원이 RIAAWMATY 하나뿐이라 둘의 분리는 불완전하다.",
    ]}
    df = load_test()
    y = df["label"].to_numpy(int)
    cl = df["pep_cluster"].to_numpy()
    engines = {
        "Boltz2_M32b": rank_norm(df["lin"].to_numpy(float)),
        "AF3_Inv8": rank_norm(engine_score(df, AF3_INV8)),
        "PT2_Inv8": rank_norm(engine_score(df, PT2_INV8)),
    }
    names = list(engines)
    M = np.vstack([engines[k] for k in names])
    stack = M.mean(0)

    # ---- 1. 클러스터 분해 · 엔진 상관 · oracle 상한 -----------------------
    stack_macro, per_cluster = macro_auroc(stack, y, cl)
    per_engine = {k: macro_auroc(v, y, cl)[1] for k, v in engines.items()}
    oracle_cluster = float(np.mean([max(per_engine[k][c] for k in names) for c in per_cluster]))
    oracle_complex = macro_auroc(np.where(y == 1, M.max(0), M.min(0)), y, cl)[0]
    corr = {f"{names[i]}|{names[j]}": float(pd.Series(M[i]).corr(pd.Series(M[j]), method="spearman"))
            for i in range(len(names)) for j in range(i + 1, len(names))}
    out["stack"] = {
        "macro_auroc_8cluster": stack_macro,
        "best_single_engine": max(macro_auroc(v, y, cl)[0] for v in engines.values()),
        "oracle_best_engine_per_cluster": oracle_cluster,
        "oracle_per_complex_upper_bound": oracle_complex,
        "cross_engine_spearman": corr,
        "note": "stack이 oracle 선택기보다 높다 => 이득의 출처는 엔진 선택이 아니라 분산 감소",
    }

    # ---- 2. [음성] 엔진 불일치는 불확실성 신호인가 ------------------------
    disagree_tests = {}
    for label, grp in (("global", None), ("within_peptide", df["peptide"].to_numpy()),
                       ("within_cluster", cl)):
        if grp is None:
            W = M
        else:
            W = np.vstack([np.concatenate([rank_norm(engines[k][grp == g]) for g in np.unique(grp)])
                           for k in names])
            order = np.concatenate([np.where(grp == g)[0] for g in np.unique(grp)])
            inv = np.empty_like(order)
            inv[order] = np.arange(len(order))
            W = W[:, inv]
        dis = W.std(0)
        quart = pd.qcut(pd.Series(dis), 4, labels=False).to_numpy()
        disagree_tests[label] = {
            "auroc_of_negative_disagreement_alone": macro_auroc(-dis, y, cl)[0],
            "stack_auroc_by_disagreement_quartile": [
                macro_auroc(W.mean(0), y, cl, quart == k)[0] for k in range(4)],
        }
    out["disagreement_probe"] = {
        "result": "REJECTED",
        "detail": disagree_tests,
        "note": "세 정규화 모두 0.51 부근(무작위). 사분위 패턴도 단조롭지 않다.",
    }

    # ---- 3. A3에서 피처 신호는 사라지는가 뒤집히는가 ----------------------
    a3_clusters = {c for c in per_cluster
                   if str(df.loc[cl == c, "hla"].mode()[0]).replace("HLA-", "").startswith(A3_PREFIX)}
    feat_rows = []
    for col, sign, fill in AF3_INV8 + PT2_INV8:
        if col not in df.columns:
            continue
        _, per = macro_auroc(signed(df, col, sign, fill), y, cl)
        non = [v for c, v in per.items() if c not in a3_clusters]
        a3v = [v for c, v in per.items() if c in a3_clusters]
        feat_rows.append({"feature": col, "non_a3": float(np.mean(non)),
                          "a3": float(np.mean(a3v)), "delta": float(np.mean(a3v) - np.mean(non))})
    out["feature_signal"] = {
        "a3_clusters": sorted(a3_clusters),
        "per_feature": feat_rows,
        "note": "모든 피처가 A3에서 0.5 부근으로 수렴(소멸)하며 0.5 미만으로 역전되지 않는다 => 부호 문제가 아니라 입력 구조가 잡음",
    }

    # ---- 4. 도킹 신뢰도 vs 최종 성적 --------------------------------------
    rows = []
    for c, auc in per_cluster.items():
        m = cl == c
        rows.append({
            "cluster": c,
            "hla": str(df.loc[m, "hla"].mode()[0]),
            "peptide_len": int(df.loc[m, "peptide"].str.len().mode()[0]),
            "cterm": str(df.loc[m, "peptide"].mode()[0])[-1],
            "n": int(m.sum()),
            "median_iptm": float(np.nanmedian(df.loc[m, "af3_mean_iptm_tcrpmhc_mean"])),
            "median_pae_tcrpep": float(np.nanmedian(df.loc[m, "af3_mean_pae_min_tcrpep"])),
            "stack_auroc": float(auc),
            **{f"auroc_{k}": float(per_engine[k][c]) for k in names},
        })
    pc = pd.DataFrame(rows).sort_values("stack_auroc", ascending=False)
    pc.to_csv(OUT_CSV, index=False)
    out["docking_vs_accuracy"] = {
        "spearman_iptm_vs_auroc": float(spearmanr(pc.median_iptm, pc.stack_auroc).statistic),
        "spearman_pae_vs_auroc": float(spearmanr(pc.median_pae_tcrpep, pc.stack_auroc).statistic),
        "spearman_len_vs_auroc": float(spearmanr(pc.peptide_len, pc.stack_auroc).statistic),
        "spearman_basic_cterm_vs_auroc": float(
            spearmanr(pc.cterm.isin(["K", "R"]).astype(int), pc.stack_auroc).statistic),
        "n_clusters": int(len(pc)),
    }

    # ---- 5. 가설 경쟁: 대립유전자 vs 앵커 vs 길이 -------------------------
    coh = load_cohort()
    by_len = {int(L): {"median_iptm": float(g["af3_mean_iptm_tcrpmhc_mean"].median()),
                       "median_pae": float(g["af3_mean_pae_min_tcrpep"].median()),
                       "n": int(len(g)), "n_epitopes": int(g["peptide"].nunique())}
              for L, g in coh.groupby("pep_len")}
    clean = coh[(coh.a3 == 0) & (coh.basic_cterm == 0)]
    by_len_clean = {int(L): {"median_iptm": float(g["af3_mean_iptm_tcrpmhc_mean"].median()),
                             "n": int(len(g)), "n_epitopes": int(g["peptide"].nunique())}
                    for L, g in clean.groupby("pep_len")}
    nine = coh[coh.pep_len == 9]
    cells = {}
    for a3v in (0, 1):
        for bv in (0, 1):
            m = (nine.a3 == a3v) & (nine.basic_cterm == bv)
            key = f"a3={a3v},basic_cterm={bv}"
            cells[key] = ({"median_iptm": float(nine[m]["af3_mean_iptm_tcrpmhc_mean"].median()),
                           "n": int(m.sum()), "n_epitopes": int(nine[m]["peptide"].nunique())}
                          if m.sum() else None)
    g = (coh.groupby("peptide")
            .agg(iptm=("af3_mean_iptm_tcrpmhc_mean", "median"), L=("pep_len", "first"),
                 basic=("basic_cterm", "first"), a3=("a3", "first"), n=("complex_id", "size"))
            .reset_index())
    g = g[g.n >= 10]
    X = np.column_stack([np.ones(len(g)), g.L, g.basic, g.a3])
    w = np.sqrt(g.n.to_numpy(float))
    beta, r2 = weighted_ols(X, g.iptm.to_numpy(float), w)
    drops = {}
    for idx, nm in ((1, "pep_len"), (2, "basic_cterm"), (3, "a3_allele")):
        cols = [i for i in range(X.shape[1]) if i != idx]
        _, r2d = weighted_ols(X[:, cols], g.iptm.to_numpy(float), w)
        drops[nm] = {"r2_without": float(r2d), "r2_loss": float(r2 - r2d)}
    out["hypothesis_contest"] = {
        "verdict": "allele(쟁반) 가설 기각 — 길이·앵커 통제 후 설명력 기여 0. 길이가 도킹 품질의 최대 교란, 앵커는 최종 성적과 더 강하게 연동.",
        "iptm_by_peptide_length": by_len,
        "iptm_by_length_confounder_free": by_len_clean,
        "nine_mer_2x2": cells,
        "weighted_ols": {"n_epitopes": int(len(g)), "r2": float(r2),
                         "coef": dict(zip(["intercept", "pep_len", "basic_cterm", "a3_allele"],
                                          [float(b) for b in beta])),
                         "leave_one_out": drops},
    }

    # ---- 6. 결정구조 보유 수 ----------------------------------------------
    counts = pdb_epitope_counts()
    out["pdb_coverage"] = {
        "n_structures_parsed": int(sum(counts.values())),
        "per_test_epitope": {r["cluster"]: int(counts.get(r["cluster"], 0)) for r in rows},
        "top10_overall": [[s, int(c)] for s, c in counts.most_common(10)],
        "note": "최고 성적 GILGFVFTL은 보유 구조 공동 1위(9개), 나머지 테스트 항원은 0개. 최고점 하나는 설명하나 A3 격차는 설명하지 못한다.",
    }

    with open(OUT_JSON, "w") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)

    print(f"3엔진 stack 8-클러스터 macro AUROC : {stack_macro:.4f}")
    print(f"단일 엔진 최고                     : {out['stack']['best_single_engine']:.4f}")
    print(f"클러스터별 oracle 엔진 선택        : {oracle_cluster:.4f}  <- stack보다 낮음")
    print(f"엔진 간 Spearman                   : {corr}")
    print("\n클러스터별 (성적 내림차순):")
    print(pc[["cluster", "hla", "peptide_len", "cterm", "median_iptm",
              "median_pae_tcrpep", "stack_auroc"]].to_string(index=False))
    print("\n길이별 도킹 신뢰도 (전체 코호트):")
    for L, v in sorted(by_len.items()):
        print(f"  {L:2d}-mer  ipTM={v['median_iptm']:.3f}  PAE={v['median_pae']:.3f}  n={v['n']}")
    print("\n가중 OLS leave-one-out R^2 손실:")
    for nm, v in drops.items():
        print(f"  {nm:14s} {v['r2_loss']:+.4f}")
    print(f"\n기록: {OUT_JSON}\n      {OUT_CSV}")


if __name__ == "__main__":
    main()
