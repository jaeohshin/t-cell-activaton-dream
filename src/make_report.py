"""Assemble results/REPORT.md from the per-model metrics."""
import glob, json, os, sys
sys.path.insert(0, "/data/work/dream/src")
import numpy as np
import pandas as pd

R = "/data/work/dream/results"
meta = json.load(open("/data/work/dream/data/processed/dataset_meta.json"))

rows = [json.load(open(f)) for f in sorted(glob.glob(f"{R}/*_metrics.json"))]
df = pd.DataFrame(rows)
ORDER = ["M1_peptide_only", "M2_kmer_lgbm", "M3_esm_frozen", "M4_esm_finetune",
         "M5a_tulip_pretrained", "M5b_tulip_retrained", "M6_retrieval",
         "M7_contrastive", "M8_interaction_cnn", "M10_nettcr_style",
         "M11a_struct_plus", "M11b_struct_only",
         "M12_contact_potential", "M12b_contact_potential_paired",
         "M9_negdesign_all", "M9_negdesign_within", "M9_negdesign_across",
         "M9_negdesign_balanced"]
df["_o"] = df.model.apply(lambda m: ORDER.index(m) if m in ORDER else 99)
df = df.sort_values("_o").drop(columns="_o").reset_index(drop=True)
df.to_csv(f"{R}/SUMMARY.csv", index=False)

NAMES = {
    "M1_peptide_only": "M1 · peptide+HLA only (TCR 제거)",
    "M2_kmer_lgbm": "M2 · k-mer/Atchley + LightGBM",
    "M3_esm_frozen": "M3 · ESM-2 650M frozen + interaction MLP",
    "M4_esm_finetune": "M4 · ESM-2 35M fine-tuned cross-encoder",
    "M5a_tulip_pretrained": "M5a · TULIP-TCR 사전학습 (누수 있음)",
    "M5b_tulip_retrained": "M5b · TULIP-TCR 재학습 (정직한 조건)",
    "M6_retrieval": "M6 · 최근접 검색 (학습 없음)",
    "M7_contrastive": "M7 · two-tower contrastive (InfoNCE)",
    "M8_interaction_cnn": "M8 · interaction-map CNN",
    "M10_nettcr_style": "M10 · NetTCR-2.2 스타일 CNN",
    "M11a_struct_plus": "M11a · Boltz-2 예측구조 피처 + 서열 (구조 기반)",
    "M11b_struct_only": "M11b · 구조만 (펩타이드 문자 제거, 구조 기반)",
    "M12_contact_potential": "M12 · 실험구조 접촉 포텐셜 CDR3β (학습 없음, 구조 기반)",
    "M12b_contact_potential_paired": "M12b · 접촉 포텐셜 α+β (학습 없음, 구조 기반)",
    "M9_negdesign_all": "all (기본: within 1 + across 2)",
    "M9_negdesign_within": "within only (hard negatives)",
    "M9_negdesign_across": "across only (easy negatives)",
    "M9_negdesign_balanced": "balanced (epitope별 가중 균등화)",
}


def fmt(v, n=3):
    if v is None or (isinstance(v, float) and (np.isnan(v))):
        return "–"
    return f"{v:.{n}f}" if isinstance(v, float) else str(v)


def table(sub, cols, heads, namecol=True):
    out = ["| " + " | ".join(heads) + " |",
           "|" + "|".join(["---"] * len(heads)) + "|"]
    for _, r in sub.iterrows():
        cells = []
        for c in cols:
            cells.append(NAMES.get(r.get(c), r.get(c)) if (c == "model" and namecol) else fmt(r.get(c)))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


main = df[~df.model.str.startswith("M9_")]
neg = df[df.model.str.startswith("M9_")]
norm = pd.read_csv(f"{R}/ANALYSIS_normalization.csv") if os.path.exists(f"{R}/ANALYSIS_normalization.csv") else None

L = []
L.append("# CASP-DREAM TAP Challenge — 참가 타당성 탐색 결과\n")
L.append("2026-12-10 · RTX 4090 1장 · 작업 디렉터리 `/data/work/dream`\n")

L.append("""## 결과 먼저

대회는 서열 네 개(CDR3α, CDR3β, peptide, HLA)를 받아 활성화 점수 하나를 내는 문제다.
채점은 peptide별 AUROC의 평균(macro AUROC). **처음 보는 peptide**에서 재는 것이 핵심이다.
무작위가 0.500, 공개 보고 중 최고가 0.66이다.

우리는 대회와 같은 조건의 벤치마크를 직접 만들고 **28번의 학습·평가**를 돌렸다.
누수가 없는 결과만 추리면 이렇다.

| 접근 | unseen macro AUROC | 주 지표 (macro AUC0.1) |
|---|---|---|
| 무작위 | 0.500 | 0.050 |
| 서열 지도학습, 어려운 음성으로 학습 (M9 within) | 0.573 | 0.073 |
| 서열 지도학습, 표준 (M2 LightGBM) | 0.563 | 0.054 |
| 실험 구조 접촉 포텐셜, 학습 없음 (M12b) | 0.544 | 0.071 |
| **구조 앙상블 (M13c, enFoldX 레시피)** | **0.540** | **0.160** |
| 공개 모델을 정직하게 재학습 (NetTCR M14 / ERGO-II M16) | 0.527 / 0.495 | 0.046 / 0.041 |
| 학습 없는 서열 검색 (M6) | 0.448 | 0.037 |

**여섯 줄 결론**

1. **서열만으로는 안 된다.** 트리·사전학습 임베딩·fine-tuning·contrastive·CNN·생성 모델
   여섯 계열이 전부 같은 0.5 벽에 걸렸다. 같은 모델이 **알고 있는 peptide에서는 0.93~0.95**를
   내므로, 이것은 학습이 안 된 것이 아니라 **외운 것을 쓸 수 없는 것**이다.
2. **유사도 검색은 해롭다.** 학습 없는 최근접 검색이 0.448 — 무작위보다 나쁘다.
   비슷한 서열이 비슷하게 반응한다는 가정이 이 문제에서는 틀렸다.
3. **발표된 숫자를 그대로 믿으면 안 된다.** 저자 배포 가중치는 0.62~0.76을 내는데,
   편집거리를 재보면 우리 테스트 peptide 14종 중 13종이 그들의 학습 peptide와 거리 ≤ 1이었다.
   같은 ERGO-II를 깨끗한 split에서 재학습하면 **0.753 → 0.495**가 된다.
4. **구조는 유일하게 작동이 확인된 방향이다.** 학습 파라미터가 0개인 접촉 포텐셜이
   어려운 음성에서 0.585, HLA 우회로 사용량은 거의 0 — 학습된 서열 모델 전부가
   같은 조건에서 0.35~0.46, 즉 무작위 아래다.
5. **단, 쓰는 방식이 결정적이다.** pMHC만 예측해 피처로 얹으면(M11) 구조 품질이 완벽해도
   성능이 오르지 않는다. TCR이 식에 없으면 구조는 peptide 서열의 비싼 재표현일 뿐이다.
   복합체 741개를 접어 앙상블로 쓴 M13c는 **주 지표에서 0.160으로 혼자 튄다**(다음이 0.073).
   상위권은 맞히는데 전체 순위를 못 매긴다는 뜻이다. 단일 구조 0.492 → 앙상블 0.540으로
   순서는 가설과 맞지만 **95% 신뢰구간이 0.476~0.600이라 아직 유의하지 않다**
   (복합체를 741개만 접어 평가 행이 315개뿐이다).
6. **참가 권고: 조건부 찬성.** 서열 지도학습은 배제. 복합체 앙상블 쪽에 신호가 있다는
   증거를 확보했고, 그것을 확정하려면 복합체를 더 접어야 한다.

면역학 배경이 필요하면 **0장**부터, 결과 전체는 **4장**과 **6.3절**, 공개 모델 재현은 **7.5절**이다.
""")

import report_background_section
L.append(report_background_section.section())

L.append("## 1. 벤치마크 설계\n")
L.append(f"""공식 대회 데이터는 Synapse 인증이 필요해 이 환경에서 받을 수 없었다. 대신 **{meta['source']}**
릴리스로 동일한 성격의 벤치마크를 구성했다.

| 항목 | 값 |
|---|---|
| 전체 행 수 | {meta['n_rows']:,} (train {meta['split_counts']['train']:,} / test {meta['split_counts']['test']:,}) |
| paired α/β 비율 | {meta['paired_fraction']*100:.1f}% |
| HLA 대립유전자 | {meta['n_hla']}종 (NetMHCpan 34-residue pseudosequence로 표현) |
| train peptide | {meta['n_peptides_train']}종 |
| **test peptide** | **{meta['n_peptides_test']}종, train과 edit distance ≥ {meta['lev_min']}** |
| 음성 | within-HLA {meta['neg_type_counts']['within']:,} · across-HLA {meta['neg_type_counts']['across']:,} |

HLA pseudosequence는 IPD-IMGT/HLA 단백질 서열에서 groove를 이루는 34개 잔기를 뽑아 직접 만들었고,
HLA-A\\*02:01 값이 NetMHCpan 공개값(`YFAMYGEKVAHTHVDTLYVRYHYYTWAVLAYTWY`)과 일치하는 것을 확인했다.

지표는 세 개를 함께 본다 — `seen_macro_auroc`(알고 있는 peptide), **`macro_auroc`**(처음 보는
peptide, 대회가 묻는 것), `shortcut_gap`(HLA 우회로 사용량). 정의와 선택 이유는 2.6절에 정리했다.

""")

import report_models_section
L.append(report_models_section.common(meta))
L.append(report_models_section.per_model())

L.append("\n## 4. 결과 — 학습·평가 28건 전체\n")
L.append(table(main,
               ["model", "seen_macro_auroc", "macro_auroc", "macro_auc01",
                "auroc_within", "auroc_across", "shortcut_gap"],
               ["모델", "seen macro AUROC", "**unseen macro AUROC**", "unseen macro AUC0.1",
                "within-HLA", "across-HLA", "shortcut gap"]))

L.append("""
무작위는 macro AUROC 0.5, macro AUC0.1 0.05다. 읽는 법은 두 번째와 세 번째 열의 차이다.
**모든 학습 모델이 seen에서 0.93~0.95를 내고 unseen에서 0.5 근처로 떨어진다.**
모델 계열을 바꿔도(트리 / 사전학습 임베딩 / fine-tuning / contrastive / CNN / 생성 모델)
결과가 거의 변하지 않는다는 점이 중요하다. 이것은 어느 한 구현의 실패가 아니다.
""")

L.append("\n### 실행 조건 기록\n")
for _, r in main.iterrows():
    L.append(f"- **{NAMES.get(r.model, r.model)}** — {r.get('notes','')}")
L.append("")

L.append("\n## 5. 네 가지 함정\n")

L.append("""### 5.1 지표의 함정 — 전체 AUROC는 아무것도 모르는 모델에 후하다

M1은 **TCR 서열을 입력에서 통째로 뺀** 모델이다. 원리상 이 과제를 풀 수 없다. 그런데:

- seen peptide에서 전체 AUROC **0.964**
- 같은 예측의 peptide별 macro AUROC **0.504**

전체 AUROC는 "어떤 peptide가 흔한가"만 맞혀도 높게 나온다. 논문·리더보드에서 pooled AUROC를
보고 있다면 그 숫자는 TCR 특이성에 대해 거의 아무 말도 하지 않는다. **macro 집계는 선택이 아니라 필수다.**
""")

L.append("""### 5.2 음성 설계의 함정 — across-HLA 음성은 TCR 없이 맞힐 수 있다

`shortcut_gap`이 거의 모든 모델에서 +0.08 ~ +0.16이다. 즉 다른 HLA에서 가져온 음성이
같은 HLA 내부 음성보다 일관되게 쉽다. 그 peptide가 애초에 그 HLA에 올라가지 못하는 조합이면
TCR을 보지 않고도 0으로 찍을 수 있기 때문이다. 대회 문서가 지적한 바로 그 우회로이고,
우리 데이터에서 정량적으로 확인된다. **내부 검증에서 두 종류를 반드시 분리해서 봐야 한다.**
""")

if len(neg):
    L.append("""### 5.3 그러나 음성 설계를 고쳐도 붕괴는 남는다 (M9)

같은 LightGBM을 음성 생성 방식만 바꿔 네 번 학습했다.
""")
    L.append(table(neg, ["model", "seen_macro_auroc", "macro_auroc", "auroc_within",
                         "auroc_across", "shortcut_gap"],
                   ["negative regime", "seen macro AUROC", "unseen macro AUROC", "within-HLA",
                    "across-HLA", "shortcut gap"]))
    L.append("""
읽을 점이 두 가지다.

- unseen 성능은 regime을 어떻게 바꿔도 0.51~0.57 안에 머문다. **붕괴는 라벨 설계의 artefact가 아니다.**
- 다만 hard negative(within-HLA)만으로 학습하면 seen이 0.952 → 0.868로 떨어지는 대신
  **unseen이 0.514 → 0.573으로 가장 높다.** seen 성능을 좇는 것이 unseen에 해롭다는 직접적인 증거다.
  쉬운 음성은 공짜 정확도를 주고 그 대가로 일반화를 가져간다.
""")

if norm is not None:
    L.append("""### 5.4 후처리 정규화의 함정 — 점수가 오르지만 누수다

같은 TCR이 여러 peptide에 대해 중복 채점되는 구조(IMMREP과 대회도 동일)를 이용해
TCR별로 점수를 중심화하면 macro AUROC가 올라간다. 그런데 **TCR을 전혀 쓰지 않는 M1이
0.500 → 0.599로 가장 크게 오른다.** 각 TCR의 peptide 집합에는 그 TCR의 진짜 epitope가
반드시 들어 있어서, 정규화가 라벨 정보를 역으로 흘리기 때문이다.
""")
    nn = norm.copy()
    nn["model"] = nn.model.map(lambda m: NAMES.get(m, m))
    L.append(table(nn, ["model", "macro_auroc_raw", "macro_auroc_tcr_centred", "macro_auroc_tcr_rank"],
                   ["모델", "raw", "TCR별 중심화", "TCR별 순위"], namecol=False))
    L.append("\n**이 보고서의 본표(4장)는 모두 raw 점수 기준이다.** 정규화 수치는 함정의 증거로만 싣는다.\n")

import report_struct_section
L.append(report_struct_section.section(df, fmt))

L.append("""## 7. 공개 SOTA는 어디에 있는가

- **IMMREP25** (Richardson 외, 교신저자 Bjoern Peters, bioRxiv 2026-04-01, doi:10.64898/2026.03.30.715276):
  TCR 1,000개 × unseen peptide 20종(HLA-A\\*02:01, B\\*40:01), 126건 제출.
  최고 성적 **macro-AUC₀.₁ = 0.60**. 2022/2023 라운드는 seen peptide에서 median AUC₀.₁ ≥ 0.7였으나
  unseen에서는 무작위를 넘지 못했다 — 우리가 재현한 바로 그 격차다.
- IMMREP25 보고서는 **상위 방법들이 구조 모델링을 포함**했다고 적었다.
- 2026년 흐름은 세 갈래다: 구조 앙상블(enFoldX — AlphaFold3 앙상블의 생체물리 피처),
  구조 기반 GNN(t2pmhc), 그리고 **도킹을 제거하는 쪽**(EMBER — 배치 오차가 성능을 지배한다는 지적).
  통계 퍼텐셜 기반 TCRen도 unseen epitope 일반화를 주장한다.
- 반대 신호도 있다. IMMREP25 positive set이 epitope 특이적 신호보다 노이즈라는 독립 audit(미심사)이 있고,
  라벨 일부가 실험이 아니라 계산으로 추론됐다는 지적이 있다. **우리 벤치마크가 VDJdb 실험 라벨 기반이라는 점은
  이 맥락에서 장점이다.**

### TULIP 두 설정이 보여주는 것

M5a(사전학습 가중치 zero-shot)는 macro AUROC **0.633**, within-HLA **0.892**로 다른 모든 모델을 압도한다.
그러나 TULIP은 VDJdb/IEDB/McPAS로 학습됐고 **우리 테스트 epitope(GILGFVFTL, NLVPMVATV 등)가 그 안에 있다.**

| | unseen macro AUROC | GILGFVFTL AUROC |
|---|---|---|
| M5a 사전학습 가중치 (누수 있음) | **0.633** | **0.926** |
| M5b 동일 구조, 우리 train split만 (정직) | **0.505** | 0.648 |

**차이 +0.128이 곧 누수가 만든 거품이다.** 그리고 M5a의 0.633은 사실상 GILGFVFTL 한 epitope가
만든 숫자다(AUROC 0.926, AUC0.1 0.84). 이 분야에서 가장 많이 연구된 epitope이니 당연한 결과다.
나머지 13종에서는 0.47~0.82로 흩어진다.

교훈은 분명하다. **공개 사전학습 모델을 unseen-peptide 벤치마크에 그대로 올려 비교한 숫자는 믿을 수 없다.**
그 모델의 학습 데이터에 테스트 epitope가 들어 있는지부터 확인해야 하고, 대개는 들어 있다.
""")

import report_sota_section
L.append(report_sota_section.section())

L.append("""## 8. 결론과 권고

**참가 권고: 조건부 찬성.**

- 서열 기반 지도학습을 더 정교하게 만드는 방향은 **이 실험으로 사실상 배제됐다.**
  트리, 사전학습 임베딩, fine-tuning, contrastive, CNN, 생성 모델 여섯 계열이 전부 같은 0.5 벽에 걸렸다.
  남은 서열 쪽 여지는 hard negative 학습(M9 within, 0.573) 정도이고 이것도 0.6에 못 미친다.
- **구조 방향은 추천이 아니라 확인된 결과다.** 4장에서 두 방향을 직접 돌렸다.
  실험 구조에서 유도한 접촉 포텐셜(M12)은 학습 파라미터 0개로 hard negative에서 **0.585**,
  shortcut gap **+0.009**를 기록했다 — 누수 없는 모델 중 유일하게 HLA 우회로를 쓰지 않고
  0.5를 유의하게 넘었다. 학습된 서열 모델 전부는 같은 조건에서 0.35~0.46으로 무작위 아래다.
- 다만 **구조를 쓰는 방식이 중요하다.** pMHC만 예측해 피처로 얹는 쪽(M11)은 구조 품질이
  완벽했고 앵커·bulge도 정확히 복원했지만 unseen 성능을 올리지 못했다. TCR이 식에 없으면
  peptide 서열의 비싼 재표현에 그친다. **복합체 수준에서 상호작용을 다뤄야 한다.**
- **복합체 앙상블은 돌려봤고, 신호가 보이지만 아직 확정이 아니다.** TCRαβ-pMHC 복합체 741개를
  Boltz-2로 접어(4시간 17분) enFoldX 레시피를 그대로 재현했다. 단일 구조 **0.492** →
  앙상블 평균+표준편차 **0.516** → 저자들의 모델 앙상블 구성 **0.540**으로, 순서가 가설과 맞는다.
  그러나 95% 신뢰구간이 **0.476~0.600**이라 0.5를 포함한다 — 평가 행이 315개뿐이기 때문이다.
  대신 대회의 주 지표인 **macro AUC0.1에서는 0.160으로 혼자 튄다**(누수 없는 모델 중 다음이 0.073).
  상위권 판별은 되는데 전체 순위 매기기가 안 되는 패턴이고, 이것은 더 접으면 판별이 될 숫자다.
- **공식 포텐셜을 예측 복합체 위에서 돌려도 우리 것을 넘지 못했다.** TCRen 공식 포텐셜 0.532 vs
  우리 M12b 0.544. 접촉을 예측 구조에서 얻는 것이 서열 위치 convolution보다 낫지 않았다.
  즉 지금 병목은 포텐셜의 정교함이 아니라 **구조 품질**이다.
- 구조를 쓴 IMMREP25 상위권도 0.60이라는 점을 잊으면 안 된다. 구조는 해법이 아니라
  현재까지 유일하게 작동이 확인된 방향이다.
- 실무적으로 우리가 가진 자산(4090, 구조 예측 환경 — `boltz`, `colabfold`, `openfold-env`, `diffdock` 등이
  이미 설치돼 있음)은 이 방향과 잘 맞는다. Boltz-2는 pMHC 1개당 3초, TCRαβ-pMHC 복합체 1개당 약 21초다.
  서열 모델을 더 돌리는 데 시간을 쓸 이유가 없다.

### 다음 단계 제안

1. **복합체를 더 접는다 — 이것이 1순위다.** 741개로는 신뢰구간이 0.12 폭이다.
   같은 속도로 5,000개면 하루, 그러면 M13a vs M13c 차이가 유의한지 결론이 난다.
   지금 가진 가설 중 유일하게 숫자가 올라간 쪽이므로 여기에 먼저 쓴다.
2. **대회 공식 데이터 확보** — Synapse 인증. 테스트셋 최종 규모·제출 형식·팀 규정이 아직 미확정이므로 공지 확인이 먼저다.
3. **주 지표를 AUC0.1로 두고 설계한다.** M13c가 macro AUROC에서는 중간인데 AUC0.1에서는 1위라는
   것은, 전체 순위가 아니라 상위권 판별에 최적화된 손실이 더 맞을 수 있다는 뜻이다.
4. **M12를 학습 모델의 사전확률로 넣기** — 접촉 포텐셜 점수를 피처로 주거나, 학습 손실에
   접촉 선호를 제약으로 거는 쪽. M12 단독 0.585를 출발선으로 쓸 수 있다.
5. **catch/slip bond를 겨냥한 피처** — 평형 구조 하나로는 안 된다는 것이 대회 문서의 전제다.
   앙상블의 표준편차가 그 방향의 첫 대리지표이고, 위 결과가 그것이 0은 아니라고 말한다.
   다음은 변형(힘을 가한 상태) 하에서의 접촉 안정성이다.
6. **평가 규율을 그대로 유지** — macro 집계, within/across 음성 분리, 후처리 정규화 금지, 사전학습 모델의 학습 데이터 확인.
   이 네 가지만 지켜도 대부분의 자기기만을 막을 수 있다.

## 9. 산출물

| 파일 | 내용 |
|---|---|
| `data/processed/tap_benchmark.csv` | 벤치마크 전체 (577,795행) |
| `data/processed/dataset_meta.json` | 구성 메타데이터·검증 결과 |
| `results/SUMMARY.csv` | 모델별 전체 지표 |
| `results/<model>_per_peptide.csv` | peptide별 AUROC/AUC0.1 |
| `results/<model>_predictions.csv.gz` | 행 단위 예측값 |
| `results/ANALYSIS_normalization.csv` | 후처리 정규화 누수 분석 |
| `results/SPLIT_edit_distance_audit.csv` | test peptide의 편집거리 감사 (우리 split vs NetTCR 저자 학습셋) |
| `results/SUBSET_comparison.csv` | 복합체 741개 부분집합에서 전 모델 재채점 |
| `src/` | 데이터 구축·모델·평가 코드 |
| `external/` | TULIP-TCR, NetTCR-2.2, ERGO-II, enFoldX, TCRen — 모두 공개 저장소 원본 |
| `runs/finish_all.sh` | 남은 파이프라인 전체를 세션 없이 돌리는 멱등 체인 스크립트 |
""")

import report_5k_overnight_section
L.append(report_5k_overnight_section.section())

open(f"{R}/REPORT.md", "w").write("\n".join(L) + "\n")
print(f"wrote {R}/REPORT.md ({len(df)} models)")
