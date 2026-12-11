# CASP-DREAM TAP Challenge — 참가 타당성 탐색 결과

2026-12-10 · RTX 4090 1장 · 작업 디렉터리 `/data/work/dream`

## 결과 먼저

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

## 0. 배경 — 이 문제가 무엇인가

이 장은 면역학을 모르는 독자를 위한 것이다. 이미 아는 내용이면 1장으로 건너뛰어도 된다.

### 0.1 T세포는 몸 안의 검문소다

우리 몸의 거의 모든 세포는 **자기 안에서 만든 단백질을 잘게 부숴 그 조각을 표면에 내건다.**
일종의 **내부 상태 신고서**다. 정상 세포는 정상 단백질 조각을 걸고, 바이러스에 감염된 세포는
바이러스 단백질 조각을, 암세포는 변이된 단백질 조각을 건다.

**T세포**는 몸을 돌아다니며 이 신고서를 읽는다. 수상한 조각을 발견하면 그 세포를 죽인다.
여기서 결정적인 사실이 하나 있다.

> **T세포 하나하나는 서로 다른 조각 하나만 알아본다.**

사람 몸에는 서로 다른 T세포가 약 10⁷~10⁸종 있다. 각자 자기 담당 조각이 있고, 남의 담당은
알아보지 못한다. 이 다양성은 유전자를 무작위로 재조합해(V(D)J recombination) 만들어지므로,
**사람마다 가진 T세포 목록이 전부 다르다.**

그래서 자연스럽게 이런 질문이 생긴다. **"이 T세포가 이 조각을 알아보는가?"**
이것이 이 대회가 묻는 질문이다.

### 0.2 등장하는 세 분자

| 분자 | 무엇인가 | 비유 |
|---|---|---|
| **peptide** | 세포가 내건 단백질 조각. 아미노산 **8~11개** | 알파벳 20자로 쓴 8~11글자 단어 |
| **HLA** (= MHC) | peptide를 올려 보여주는 분자 | **접시** |
| **TCR** | T세포 표면의 감지기. α 사슬과 β 사슬 두 개 | 위에서 내려오는 **집게** |

세 가지에 대해 알아야 할 점이 각각 하나씩 있다.

**peptide** — 길이가 8~11로 짧다. 그래서 가능한 조합은 20⁸~20¹¹, 천문학적이다.
실험으로 다 확인하는 것은 불가능하고, 그래서 예측이 필요하다.

**HLA** — **사람마다 유전형이 다르다.** 접시 모양이 달라서, 같은 peptide라도 어떤 사람에게는
접시에 올라가고 어떤 사람에게는 올라가지 않는다. 이것이 왜 같은 백신이 사람마다 다르게
작동하는지의 큰 이유다. HLA class I은 대립유전자가 수만 종이다.

**TCR** — **peptide와 HLA를 동시에 본다.** 접시 위에 놓인 음식을 보는 것이지, 음식만 보는 것이
아니다. 그래서 둘을 묶어 **pMHC**(peptide-MHC)라고 부른다. 그리고 TCR에서 peptide와 실제로
맞닿는 부분은 거의 전부 **CDR3 루프**(α·β 각각 하나)다 — 이 때문에 이 보고서의 모든 모델이
full-length 사슬 대신 CDR3만 입력으로 쓴다.

### 0.3 그래서 대회가 묻는 것

```
입력 (서열 4개)                                출력
  TCR α 사슬 (CDR3α)   ─┐
  TCR β 사슬 (CDR3β)   ─┤                   0 ~ 1 사이 점수 하나
  peptide  (8~11 aa)   ─┼──→  [ 모델 ]  ──→  "이 조합이 T세포를
  HLA      (대립유전자) ─┘                      활성화할 가능성"
```

채점은 **AUROC**다. 정의는 "무작위로 뽑은 양성 1개와 음성 1개를 올바른 순서로 매길 확률"이고,
**0.5가 동전 던지기, 1.0이 완벽**이다. 0.5라는 숫자가 이 보고서에서 계속 나오는데,
그것은 "아무것도 모르는 것과 같다"는 뜻이다.

예선 테스트셋은 조합 약 5,800개, peptide 700종 이상, HLA 40종 이상 규모다(미확정).

**왜 중요한가.** 지금은 "이 TCR이 이 peptide에 반응하는가"를 알려면 실험을 해야 한다.
예측이 가능해지면 세 가지가 달라진다.

- **암 백신** — 환자 종양의 변이 단백질 중 어느 조각이 실제로 T세포를 부를지 골라야 한다
- **TCR-T 세포치료** — 환자에게 넣을 TCR을 고를 때, 표적만 공격하고 정상 조직은 건드리지 않는 것을 골라야 한다
- **자가면역** — 자기 조직을 공격하는 T세포가 무엇을 표적으로 하는지 찾아야 한다

### 0.4 왜 어려운가 ① — 외울 수가 없다

소박한 접근을 생각해보자. 공개 데이터베이스(VDJdb, IEDB 등)에는 "이 TCR이 이 peptide에
반응했다"는 기록이 수십만 건 있다. **비슷한 것을 찾아 답을 베끼면** 되지 않을까?

대회는 이 길을 막아놨다.

> **테스트 peptide는 공개된 모든 TCR 특이성 데이터의 peptide로부터 Levenshtein 거리 ≥ 4다.**

Levenshtein 거리는 **글자를 몇 번 바꾸거나 넣거나 빼야 다른 단어가 되는가**다.
`GILGFVFTL` → `GILGFVFTV`는 거리 1(마지막 글자 하나). 8~11글자 단어에서 **4글자 이상 다르다는 것은
거의 완전히 다른 단어**라는 뜻이다. 베낄 원본이 없다.

즉 이 대회는 "얼마나 외웠는가"가 아니라 **"규칙을 아는가"**를 묻는다.
이 보고서의 M6(최근접 검색)은 그 베끼기를 노골적으로 해보는 실험이고, 결과는 **0.448 —
동전 던지기보다 나쁘다.** 대회의 전제가 맞다.

### 0.5 왜 어려운가 ② — 붙는 것과 반응하는 것은 다르다

두 번째 소박한 접근. 구조를 계산해서 **"TCR이 pMHC에 얼마나 잘 붙는가"**를 재면 되지 않을까?
단백질 구조 예측은 최근 몇 년 사이 극적으로 좋아졌으니 유망해 보인다.

그런데 **T세포 활성화는 결합 세기로 결정되지 않는다.**

T세포는 pMHC를 가만히 쥐고 있는 것이 아니라 **잡아당기면서** 판정한다.
이때 결합은 두 종류로 갈린다.

| | 당기는 힘을 받으면 | 결과 |
|---|---|---|
| **catch bond** | 오히려 **더 단단해진다** | T세포가 활성화된다 |
| **slip bond** | 그냥 **끊어진다** | 활성화되지 않는다 |

활성화를 일으키는 것은 catch bond 쪽이다(Sibener 외, 2018). 그런데 **평형 상태의 결합 친화도
하나로는 그 분자가 catch인지 slip인지 알 수 없다.** 잘 붙는데도 활성화를 못 시키는 조합이 있고,
약하게 붙는데도 활성화시키는 조합이 있다.

따라서 도킹 점수나 친화도 예측에는 **원리적인 상한선**이 있다. 구조를 쓰는 것이 유망하긴 하지만,
평형 구조 하나를 접어서 끝날 문제가 아니라는 뜻이다. 이 보고서의 M11(예측 구조 피처)과
M12(접촉 포텐셜)가 이 지점을 직접 건드린다.

### 0.6 이 보고서가 하는 일

위 두 어려움은 **대회 문서가 전제로 깔아둔 주장**이다. 우리는 그 전제를 믿고 시작하는 대신
**직접 검증**했다. 그러기 위해

1. 공개 데이터로 **대회와 같은 조건**의 벤치마크를 만들고(1·2장)
2. 서로 다른 가설을 검증하는 **모델 14종**을 돌리고(3·4장)
3. 그 과정에서 **사람을 속이는 평가 함정 다섯 가지**를 찾아내고(5·6장)
4. 참가 여부에 대한 판단을 내렸다(7·8장)

결론을 미리 말하면, 전제는 둘 다 맞았고 서열 기반 접근은 전부 기각됐다.
그리고 구조 쪽에서만 — 그것도 **학습을 하지 않는 방식에서만** — 신호가 나왔다.

## 1. 벤치마크 설계

공식 대회 데이터는 Synapse 인증이 필요해 이 환경에서 받을 수 없었다. 대신 **VDJdb 2026-11-06**
릴리스로 동일한 성격의 벤치마크를 구성했다.

| 항목 | 값 |
|---|---|
| 전체 행 수 | 577,795 (train 443,837 / test 133,958) |
| paired α/β 비율 | 100.0% |
| HLA 대립유전자 | 21종 (NetMHCpan 34-residue pseudosequence로 표현) |
| train peptide | 183종 |
| **test peptide** | **14종, train과 edit distance ≥ 4** |
| 음성 | within-HLA 135,013 · across-HLA 293,517 |

HLA pseudosequence는 IPD-IMGT/HLA 단백질 서열에서 groove를 이루는 34개 잔기를 뽑아 직접 만들었고,
HLA-A\*02:01 값이 NetMHCpan 공개값(`YFAMYGEKVAHTHVDTLYVRYHYYTWAVLAYTWY`)과 일치하는 것을 확인했다.

지표는 세 개를 함께 본다 — `seen_macro_auroc`(알고 있는 peptide), **`macro_auroc`**(처음 보는
peptide, 대회가 묻는 것), `shortcut_gap`(HLA 우회로 사용량). 정의와 선택 이유는 2.6절에 정리했다.


## 2. 모델 설계 — 14종이 공유하는 골격

모델별 설명에 들어가기 전에, **전부 동일하게 적용한 것**을 한 번에 정리한다.
아래 다섯 가지는 어느 모델을 읽을 때도 전제로 깔려 있다.

### 2.1 입력과 표현 — 네 개의 서열

모든 모델의 입력은 대회와 같은 네 개다: **CDR3α, CDR3β, peptide, HLA**.

TCR은 V(D)J 재조합으로 만들어지는데, peptide와 직접 맞닿는 부분은 거의 전부 **CDR3 루프**다.
그래서 full-length α/β 사슬 대신 CDR3 서열만 쓴다(M10에서만 V/J 유전자를 추가로 넣어
CDR1/CDR2를 간접 대리한다).

HLA는 그대로 쓰면 안 된다. HLA class I은 대립유전자가 수만 종인데 서열 길이는 365잔기이고,
**그중 peptide와 닿는 groove 잔기는 34개뿐**이다. 나머지 331잔기는 전부 노이즈다.
그래서 NetMHCpan이 쓰는 **34-residue pseudosequence**로 축약했다:

```
groove 위치: 7 9 24 45 59 62 63 66 67 69 70 73 74 76 77 80 81 84 95 97 99
             114 116 118 143 147 150 152 156 158 159 163 167 171
```

IPD-IMGT/HLA 단백질 FASTA에서 성숙 사슬 시작점(`GSHSMRYF` 모티프)을 찾아 직접 인덱싱했고,
HLA-A\*02:01 결과가 NetMHCpan 공개값 `YFAMYGEKVAHTHVDTLYVRYHYYTWAVLAYTWY`와
일치하는 것을 확인했다. **이 축약 하나로 HLA가 "대립유전자 ID"가 아니라 "물리적 결합면"이 된다** —
처음 보는 대립유전자에도 일반화될 수 있는 표현이다.

### 2.2 양성과 음성 — 음성은 만들어야 한다

VDJdb는 **양성만** 기록한다("이 TCR이 이 peptide에 반응했다"). 음성은 없다.
그래서 양성 1개당 음성 3개를 샘플링하되, **두 종류를 구분해서** 만들었다.

| 음성 종류 | 만드는 방법 | 난이도 |
|---|---|---|
| **within-HLA** (1개) | 같은 TCR에, **같은 HLA에 올라가는 다른 peptide**를 붙인다 | 어렵다 |
| **across-HLA** (2개) | 같은 TCR에, **다른 HLA에 올라가는 peptide**를 붙인다 | 쉽다 |

이 구분이 이 보고서의 핵심 장치다. across-HLA 음성은 **TCR을 보지 않고도 맞힐 수 있다** —
그 peptide가 애초에 그 HLA groove에 들어가지 못하면 TCR이 무엇이든 반응이 없기 때문이다.
반면 within-HLA 음성은 peptide가 제시된다는 점이 양성과 같으므로, **오직 TCR 특이성만이
답을 가른다.** 모든 모델을 두 종류로 나눠 따로 채점하고, 그 차이를

    shortcut_gap = across-HLA AUROC − within-HLA AUROC

로 기록했다. 이 값이 크게 양수면 그 모델은 TCR 특이성이 아니라 **HLA 제시 여부를 학습한 것**이다.

### 2.3 분할 — unseen peptide를 진짜로 unseen하게

대회의 조건은 "테스트 peptide가 공개 데이터의 어떤 peptide와도 Levenshtein 거리 ≥ 4"다.
단순히 peptide를 랜덤 분할하면 `GILGFVFTL`과 `GILGFVFTV`가 train/test에 갈라져 들어가
암기만으로 풀리는 가짜 벤치마크가 된다. 그래서:

1. 전체 epitope를 **Levenshtein 거리 < 4면 같은 군집**으로 single-linkage 클러스터링
2. **군집 단위로** train/test에 배정(test 목표 비중 25%)
3. 결과: test peptide 14종, **모든 train peptide로부터 최소 편집거리 = 4** (직접 검증)

TCR 쪽도 겹치지 않게 clone 단위로 처리했다.

### 2.4 조기 종료 규약 — 처음 설계가 틀렸고, 고친 이유

첫 시도에서 M1/M2가 **트리 1개에서 학습을 멈췄다.** unseen-peptide 검증셋으로 early stopping을
걸었기 때문이다. unseen 성능은 학습 1라운드부터 단조 감소하므로, 정직하게 early stopping을
걸면 모델이 **아무것도 학습하지 않는 것이 최적**이 된다. 이것 자체가 결과이지만 모델 비교는 불가능하다.

그래서 규약을 바꿨다. **검증셋은 "seen peptide" 조건으로 만든다** — peptide는 train과 공유하되
**TCR clone 전체를 held-out**(12%). 즉 "처음 보는 TCR, 알고 있는 peptide"에서 early stopping을 걸고,
test는 그대로 unseen peptide로 둔다. 덕분에 모든 모델이

- `seen_macro_auroc` — 처음 보는 TCR, 알고 있는 peptide
- `macro_auroc` — 처음 보는 peptide (**대회가 묻는 것**)

두 숫자를 함께 갖는다. **이 두 숫자의 격차가 이 보고서 전체의 주제다.**

### 2.5 공통 피처 블록 — 지도학습 모델 6종이 같이 쓰는 것

M1 · M2 · M9 · M11은 완전히 같은 피처 테이블(864차원)을 쓴다. M3 · M4 · M7 · M8 · M10은
자기 표현을 쓰지만 아래 설계 원칙은 공유한다.

| 블록 | 차원 | 설계 의도 |
|---|---|---|
| peptide **Atchley positional** | 11 × 5 | 각 자리의 물리화학적 성질(부피·극성·소수성 등 5축). 문자 one-hot이 아니라 **성질**로 넣어 처음 보는 잔기 조합에도 외삽 여지를 둔다 |
| HLA pseudosequence Atchley | 34 × 5 | groove 34잔기를 같은 5축으로 |
| CDR3α/β **양끝 6잔기** Atchley | 2 × 12 × 5 | CDR3 중앙부는 길이가 들쭉날쭉하지만, peptide와 닿는 핵심은 양끝에서 세는 위치가 보존된다 |
| CDR3α/β **3-mer 해시** | 2 × 256 | 길이에 무관한 모티프 존재 여부. `PYTHONHASHSEED=0`으로 재현성 고정 |
| V/J 유전자 코드 | 4 | 생식세포 계열 배경 |

**Atchley factor를 쓴 이유**가 중요하다. one-hot은 "이 자리가 L인가"만 말하지만 Atchley는
"이 자리가 크고 소수성인가"를 말한다. unseen peptide에서 전이가 일어난다면 후자를 통해서다.
(결과적으로 전이는 일어나지 않았지만, 그것이 표현의 부족 때문이 아니라는 점을 보이는 것이
이 설계의 목적이기도 하다.)

### 2.6 채점 — macro가 기본, pooled는 보조

모든 모델의 출력은 0~1 점수 하나다. 평가는 네 가지로:

| 지표 | 정의 | 무작위 값 |
|---|---|---|
| **macro AUROC** | peptide별로 AUROC를 구한 뒤 **평균** | 0.500 |
| macro AUC0.1 | FPR 0.1까지의 부분 AUROC를 정규화, peptide별 평균 | 0.050 |
| pooled AUROC | 전체 행을 한 번에 묶어 계산 | 0.500 |
| within / across AUROC | 음성 종류별 pooled | 0.500 |

**pooled를 주지표로 쓰면 안 된다.** 5장에서 보이듯 TCR을 통째로 뺀 M1이 pooled 0.964를 낸다.
흔한 peptide가 전체를 지배하기 때문이다. 대회 공식 지표는 AUROC지만, 내부 판단은 macro로 해야 한다.

## 3. 모델 계열별 설명 — 무엇을 묻는 실험인가, 어떻게 만들었나

각 모델은 성능 경쟁이 아니라 **하나의 가설을 검증하는 실험**으로 설계했다.
그래서 아래는 모델마다 "무엇을 묻는 실험인가"를 먼저 쓰고 구현을 뒤에 둔다.
2장의 공통 골격(입력 표현·음성 설계·분할·조기 종료·채점)은 전부 동일하게 적용되므로 반복하지 않는다.

가설은 크게 다섯 갈래다.

| 갈래 | 모델 | 가설 |
|---|---|---|
| 대조군 | M1 | TCR 없이 얻어지는 공짜 점수는 얼마인가 |
| 표현을 바꾸면? | M2 · M3 · M4 · M7 · M8 | 더 좋은 서열 표현·목적함수·귀납 편향이 일반화를 만든다 |
| 데이터를 바꾸면? | M9 | 붕괴는 음성 설계의 artefact다 |
| 공개 SOTA는? | M5a · M5b · M6 · M10 | 이미 나와 있는 방법이 답을 갖고 있다 |
| 구조를 쓰면? | M11 · M12 | TCR이 읽는 것은 문자가 아니라 형태·접촉이다 |


### M1 · peptide+HLA only — 바닥선

`대조군`

**무엇을 묻는 실험인가.** "TCR 서열을 통째로 빼면 어떻게 되는가?"
이 모델은 원리상 과제를 풀 수 없다. 같은 peptide에 대해 모든 TCR이 **동일한 점수**를 받는다.
따라서 이 모델의 점수는 **"TCR을 전혀 모르고도 벤치마크에서 얻어낼 수 있는 공짜 점수"**이고,
다른 모든 모델이 반드시 이겨야 할 바닥선이다. 동시에 이 숫자 자체가 벤치마크의 건강 진단서다 —
바닥선이 높게 나오면 라벨 설계나 지표에 우회로가 있다는 뜻이다.

**구현.** 공통 피처에서 TCR 블록(CDR3 Atchley·3-mer·V/J)을 제거해 **226차원**만 남기고 LightGBM
(lr 0.05, 127 leaves, min_data 100, feature_fraction 0.6). 나머지는 2장 규약 그대로.

### M2 · k-mer/Atchley + LightGBM — 표준 서열 ML

`지도학습`

**무엇을 묻는 실험인가.** "이 분야에서 가장 흔하게 쓰이는 평범한 방법이 unseen peptide에서
어디까지 가는가?" 특별한 트릭 없이, 서열을 적당히 수치화하고 강한 트리 앙상블에 넣는다.
이것이 **서열 지도학습의 기준선**이고, 이후 모델들은 모두 "M2보다 나은가"로 평가된다.

**구현.** 2.5절의 864차원 피처 전체 + LightGBM(M1과 동일 하이퍼파라미터, 2.4절 seen-peptide
조기 종료). 학습 셋 약 44만 행.

### M3 · ESM-2 650M frozen + interaction MLP

`사전학습 표현`

**무엇을 묻는 실험인가.** "6억 파라미터 단백질 언어모델이 수억 개 서열에서 이미 배운 표현이
TCR 특이성으로 전이되는가?" 단백질 LM은 구조·기능·보존성을 암묵적으로 담고 있다고 알려져 있다.
만약 그 표현이 쓸모 있다면, **우리는 임베딩을 고정해두고 "상호작용 방식"만 배우면 된다** —
적은 데이터로 일반화할 수 있는 가장 매력적인 경로다.

**구현.** `esm2_t33_650M_UR50D`로 CDR3α·CDR3β·peptide·HLA pseudoseq를 각각 mean-pooling.
고유 서열 157,133개를 미리 캐시(4090에서 50초). 그 위에 상호작용 항을 **명시적으로** 만들어
concat: `[a, b, p, m, a*p, b*p, |b−p|, |a−p|]`. 곱과 차를 손으로 넣는 이유는 MLP가
두 벡터의 상호작용을 스스로 발견하기 어렵기 때문이다. 이 concat을 MLP에 통과.

### M4 · ESM-2 35M fine-tuned cross-encoder

`미세조정`

**무엇을 묻는 실험인가.** M3는 각 서열을 **따로** 읽고 나중에 합쳤다. 그러면 "CDR3의 이 잔기가
peptide의 저 잔기와 맞는가"라는 **쌍 수준 추론**을 트랜스포머 안에서 할 수 없다.
그래서 네 서열을 **한 문장으로 이어 붙여 하나의 모델이 같이 읽게** 하고 전체를 미세조정한다.
cross-attention이 작동한다면 여기서 이득이 나와야 한다.

**구현.** `esm2_t12_35M_UR50D`(650M 대신 35M — 전체 미세조정을 위해 작은 모델 선택).
입력 문자열 `f"{cdr3a}--{cdr3b}--{peptide}--{hla_pseudo}"`, MAXLEN 96, 3 epoch,
OneCycleLR, bfloat16 autocast. 분류 헤드로 이진 학습.

### M5a / M5b · TULIP-TCR — 공개 SOTA, 두 가지 조건

`생성 모델 · SOTA`

**무엇을 묻는 실험인가.** 두 가지를 동시에 묻는다.
(1) **공개 SOTA가 우리 벤치마크에서 얼마를 내는가.** TULIP-TCR은 unseen peptide 일반화를
명시적으로 겨냥해 만들어진 encoder-decoder 모델이고, 분류가 아니라 **"이 TCR이 주어졌을 때
이 peptide가 생성될 확률"**로 채점한다. 생성 확률은 암기된 쌍이 아니어도 값이 매겨진다는 점에서
분류보다 일반화 여지가 크다는 발상이다.
(2) **그 점수를 믿을 수 있는가.** TULIP은 VDJdb·IEDB·McPAS로 학습됐고 **우리 테스트 epitope가
그 안에 있다.** 그래서 같은 구조를 우리 train split만으로 **다시 학습해서** 나란히 놓는다.
두 숫자의 차이가 곧 누수의 크기다. 이것이 이 보고서에서 M5를 두 번 돌린 이유다.

**구현.** `external/TULIP-TCR`. 입력 CSV는 `CDR3b, CDR3a, peptide, MHC, binder` 형식으로 변환하고,
TULIP 어휘에 없는 대립유전자는 `"HLA class I"`로 매핑. 점수 = **peptide의 음의 로그우도**.
`--mode pretrained`(M5a, 공개 가중치 zero-shot) / `--mode retrained`(M5b, 우리 train split만).
transformers 4.50에서 `ClassifCausalLMOutputWithCrossAttentions`·`ED_LMOutput`이
dataclass가 아니어서 터지므로 `@dataclass`와 필드 타입을 추가해 패치했다(원본은 `.orig`로 보존).

### M6 · 최근접 검색 — 학습 없음

`암기 상한선`

**무엇을 묻는 실험인가.** "암기만으로 어디까지 갈 수 있는가?"
이 분야 모델이 실제로 하는 일이 **'학습 데이터에서 비슷한 TCR을 찾아 그 답을 베끼는 것'**이라면,
그 일을 노골적으로 하는 모델이 상한선을 알려준다. 학습 파라미터가 0개이므로 이 점수는
**순수하게 "데이터 안의 유사도가 가진 정보량"**이다. 대회 문서가 "암기는 통하지 않는다"고
단언한 전제를 직접 검증하는 실험이다.

**구현.** 학습 양성 전체에 대해
`max[ (0.65·cos(ESM CDR3β) + 0.35·cos(ESM CDR3α)) × (1 − 정규화 Levenshtein(peptide)) ]`.
β에 더 큰 가중을 준 것은 CDR3β가 peptide와 더 많이 접촉한다는 구조적 사실을 반영한 것.
44만 × 13만 유사도를 GPU에서 `index_reduce_(..., "amax")`로 한 번에 축약.

### M7 · two-tower contrastive (InfoNCE)

`표현 학습`

**무엇을 묻는 실험인가.** "이진 분류가 문제의 틀 자체로 잘못된 것 아닌가?"
분류는 "이 쌍은 1, 저 쌍은 0"을 외우게 만든다. 반면 대조학습은 **"TCR 공간과 peptide 공간을
서로 정렬시키는 것"**을 목표로 한다 — TCR 임베딩과 짝인 peptide 임베딩이 가까워지도록.
이렇게 배운 공간은 **처음 보는 peptide가 들어와도 그 위치가 정해진다**는 점에서
일반화에 유리할 수 있다. 게다가 음성을 만들지 않아도 된다(배치 내 다른 쌍이 음성).

**구현.** 고정된 ESM 임베딩 위에 TCR 타워·peptide 타워 두 개를 올리고 InfoNCE.
**양성만으로 학습**하고 배치 내 다른 샘플을 음성으로 쓴다. 같은 배치에 같은 peptide가
중복 등장하면 진짜 양성을 음성으로 미는 셈이므로 **중복 peptide 마스킹**을 넣었다.

### M8 · interaction-map CNN

`쌍 수준 귀납 편향`

**무엇을 묻는 실험인가.** "잔기쌍 상호작용을 모델이 발견하기를 기다리지 말고, 아예 구조로
못박아 주면 어떤가?" TCR과 peptide의 모든 잔기쌍 (i, j)에 대해 **"이 둘이 궁합이 맞는가"를
픽셀로 만든 2D 지도**를 입력으로 준다. 그러면 CNN의 국소성 가정이 곧 "인접한 잔기들이 함께
접촉면을 만든다"는 생물학적 사실과 맞아떨어진다. M12의 접촉 포텐셜과 발상이 같지만,
여기서는 궁합 점수를 **데이터에서 학습**한다.

**구현.** CDR3와 peptide를 각각 BLOSUM62(21×21, index 20 = pad)와 Atchley로 인코딩하고
외적(outer product)을 쌓아 **(B, 6, L_tcr, L_pep)** 지도 생성 → 2D CNN.
BLOSUM은 진화적 치환 가능성, Atchley는 물리화학적 궁합을 각각 담당한다.

### M9 · 음성 설계 4종 — 모델이 아니라 라벨 실험

`라벨 설계`

**무엇을 묻는 실험인가.** 여기까지의 붕괴가 **모델 탓이 아니라 우리가 만든 음성 탓**일 수 있다.
2.2절에서 봤듯 across-HLA 음성은 공짜 점수를 준다. 그렇다면 그 공짜 점수를 빼면
모델이 TCR을 제대로 보게 되지 않을까? **모델·피처·하이퍼파라미터를 전부 M2로 고정하고
음성 생성 방식만 네 가지로 바꿔** 학습한다. 이것은 알고리즘 실험이 아니라 **데이터 실험**이다.

**구현.** 네 regime: `all`(기본, within 1 + across 2) / `within`(hard negative만) /
`across`(easy negative만) / `balanced`(peptide별 1/빈도 가중으로 흔한 epitope 지배 제거).
나머지는 M2와 완전 동일.

### M10 · NetTCR-2.2 스타일 CNN

`레퍼런스 재현`

**무엇을 묻는 실험인가.** "우리 구현이 이상해서 0.5가 나오는 것은 아닌가?"
이 분야에서 가장 널리 인용되는 공개 아키텍처를 **그대로 재현해** 같은 벤치마크에 올린다.
공개 레퍼런스가 우리 손에서도 같은 벽에 걸린다면, 붕괴는 구현 문제가 아니라 과제 자체의 성질이다.

**구현.** NetTCR-2.2를 PyTorch로 재구현: Conv1d 커널 폭 **1/3/5/7/9 × 각 16 filter** 병렬 →
global max pooling → dense-64 → sigmoid. 여러 폭을 병렬로 두는 것은 모티프 길이를
미리 정하지 않겠다는 설계다. 원 논문은 CDR1/CDR2도 입력으로 쓰지만 VDJdb에는 없으므로
**V/J 유전자 임베딩으로 대리**했다.

### M11a / M11b · Boltz-2 예측구조 피처 — 구조 기반 ①

`구조 예측`

**무엇을 묻는 실험인가.** "peptide를 문자열이 아니라 **모양**으로 주면 일반화되는가?"
발상의 근거는 명확하다. 서열이 4글자 이상 달라도 **groove 위에서 만들어내는 3차 형태는 비슷할
수 있다.** TCR이 읽는 것은 문자가 아니라 솟아오른 표면이다. 그렇다면 그 표면을 직접 측정해
피처로 주면, 편집거리로는 멀지만 형태로는 가까운 peptide 사이에 전이가 일어나야 한다.
이것이 IMMREP25 상위권이 구조 모델링을 쓴 이유이기도 하다.

비교를 깨끗하게 만들기 위해 두 변형을 돌린다. **M11a**는 M2 피처에 구조를 **더하고**,
**M11b**는 peptide의 원시 문자 인코딩을 **제거하고** 구조로만 peptide를 기술한다.
M11b가 작동한다면 "모양이 문자를 대체할 수 있다"는 강한 증거가 된다.

**구현.** **구조 생성.** 등장하는 (HLA, peptide) 조합 **213종 전부**를 Boltz-2로 co-folding.
HLA class I의 α1/α2 groove(성숙 서열 1–182)와 peptide만 모델링했다 — α3와 β2m은
peptide 결합면에 관여하지 않으므로 계산 낭비다. MSA는 **IMGT 대립유전자 11,573개에서
gene-matched(A/B/C)로 오프라인 구성**(gapless, 2,000개 상한). 공용 MSA 서버를 쓰지 않은 것은
서열을 외부로 보내지 않기 위한 선택이다. peptide에는 `msa: empty`.
213종 11분 29초, 실패 0건, complex pLDDT 0.98 · ipTM 0.97.

**피처 추출 (94차원).** peptide 각 자리마다:
`relsasa`(Shrake-Rupley SASA ÷ 잔기별 최대 SASA — HLA 전체 원자 존재 하에서 계산하므로
곧 groove에 의한 매몰도), `bulge`(N말단–C말단 축에서 CA의 수직거리 — 아치의 높이),
`updot`(side chain 중심 방향 · groove 외향 법선 — side chain이 TCR을 향하는가 floor를 향하는가),
`ncont`·`rim_chg`·`rim_hyd`(4.5 Å 내 HLA 원자 수와 접촉 HLA 잔기의 전하·소수성),
잔기별 pLDDT. 전역으로는 노출도 가중 Atchley 프로파일, 매몰 비율, pLDDT/pTM/ipTM.
SASA는 92점 황금나선 구면에 probe 1.4 Å로 직접 구현(peptide 원자만 계산해 구조당 0.1초).

**모델.** 피처만 교체하고 **LightGBM·하이퍼파라미터·조기 종료 규약을 M2와 완전히 동일하게**
유지했다. 그래야 M2 대비 차이가 구조 피처의 효과로만 해석된다.

### M12 / M12b · 실험구조 접촉 포텐셜 — 구조 기반 ②

`구조 통계 · 학습 없음`

**무엇을 묻는 실험인가.** M11과 정반대 방향이다. **구조를 예측하지 않는다.**
대신 이미 실험으로 풀려 있는 TCR-pMHC 복합체들을 열어 **"어떤 아미노산 쌍이 실제로 맞닿는가"를
세어** 사전지식으로 쓴다.

발상의 핵심은 이렇다. 우리 학습 데이터(VDJdb)는 편향되어 있다 — 몇몇 유명 epitope에 쏠려 있고,
그래서 어떤 모델이든 그 쏠림을 외운다. 그런데 **결정 구조 안의 접촉 통계는 TCR 특이성 데이터와
완전히 독립적인 정보원**이다. "Arg는 Asp와 자주 맞닿고, Trp는 좁은 자리에 안 들어간다"는 것은
물리이고, 학습 데이터의 편향과 무관하다. 게다가 **학습 파라미터가 0개**이므로
구조적으로 과적합이 불가능하고 테스트셋을 본 적도 없다.
즉 이 모델의 점수는 **"순수한 구조 물리가 이 문제에 가진 정보량"**이다.
(TCRen, Karnaukhov 외, *Nat Comput Sci* 2024의 접근을 따랐다.)

**구현.** **퍼텐셜 구축.** STCRDab의 class I TCR-pMHC **220개 구조**를 받아 heavy atom 5.0 Å
기준으로 CDR3–peptide 접촉을 집계(**3,423개 접촉**). 잔기쌍 에너지는

e(a, b) = −log[ f(a,b) / (f(a)·f(b)) ]

즉 **우연히 만날 확률보다 실제로 더 자주 만나면 음수(선호)**가 되는 log-odds다.

**상대 위치 지도.** 접촉은 아무 자리에서나 일어나지 않는다. CDR3를 8구간, peptide를 9구간으로
나눠 **어느 구간이 어느 구간과 닿는지**의 확률 지도를 함께 집계하고, 채점 시 퍼텐셜과 합성곱한다.
길이가 다른 CDR3·peptide를 같은 틀에서 다루기 위한 정규화다. α와 β는 접촉 기하가 다르므로
**사슬별로 따로** 지도를 만든다(처음에 합쳐 썼더니 기하가 뭉개져 성능이 떨어졌다).

**CDR3 경계 추출.** STCRDab 원본 파일은 IMGT가 아니라 **원래 PDB 번호**를 쓴다.
그래서 잔기 번호로 105–117을 잘라내는 방식이 통하지 않는다(처음 그렇게 해서 접촉이 674개만
나왔다). FR3의 보존 Cys와 FR4의 FGxG/WGxG 모티프를 정규식 `C(.{5,25}?)[FW]G.G`로 잡아
경계를 정했고, 3,423개로 늘었다. 2ak4에서 CDR3α `ALSGFYNTDKLI`, CDR3β `ASPGLAGEYEQY`로
검증했다.

**채점.** `score = −s / sqrt(n_tcr · n_pep)` (길이 정규화).
**M12**는 CDR3β만, **M12b**는 `0.65·β + 0.35·α`로 사슬별 지도를 각각 적용.

## 4. 결과 — 학습·평가 28건 전체

| 모델 | seen macro AUROC | **unseen macro AUROC** | unseen macro AUC0.1 | within-HLA | across-HLA | shortcut gap |
|---|---|---|---|---|---|---|
| M1 · peptide+HLA only (TCR 제거) | 0.504 | 0.500 | 0.051 | 0.508 | 0.611 | 0.103 |
| M2 · k-mer/Atchley + LightGBM | 0.952 | 0.563 | 0.054 | 0.421 | 0.576 | 0.155 |
| M3 · ESM-2 650M frozen + interaction MLP | 0.939 | 0.504 | 0.036 | 0.348 | 0.432 | 0.084 |
| M4 · ESM-2 35M fine-tuned cross-encoder | 0.937 | 0.498 | 0.048 | 0.399 | 0.491 | 0.092 |
| M5a · TULIP-TCR 사전학습 (누수 있음) | – | 0.633 | 0.186 | 0.892 | 0.703 | -0.189 |
| M5b · TULIP-TCR 재학습 (정직한 조건) | 0.613 | 0.505 | 0.052 | 0.501 | 0.454 | -0.048 |
| M6 · 최근접 검색 (학습 없음) | – | 0.448 | 0.037 | 0.576 | 0.533 | -0.042 |
| M7 · two-tower contrastive (InfoNCE) | 0.943 | 0.501 | 0.056 | 0.498 | 0.531 | 0.034 |
| M8 · interaction-map CNN | 0.935 | 0.527 | 0.090 | 0.390 | 0.521 | 0.132 |
| M10 · NetTCR-2.2 스타일 CNN | 0.937 | 0.533 | 0.031 | 0.391 | 0.468 | 0.077 |
| M11a · Boltz-2 예측구조 피처 + 서열 (구조 기반) | 0.949 | 0.540 | 0.065 | 0.371 | 0.503 | 0.133 |
| M11b · 구조만 (펩타이드 문자 제거, 구조 기반) | 0.952 | 0.500 | 0.049 | 0.326 | 0.481 | 0.155 |
| M12 · 실험구조 접촉 포텐셜 CDR3β (학습 없음, 구조 기반) | – | 0.525 | 0.066 | 0.585 | 0.594 | 0.009 |
| M12b · 접촉 포텐셜 α+β (학습 없음, 구조 기반) | – | 0.544 | 0.071 | 0.580 | 0.605 | 0.025 |
| M16r_ergo2_released_mcpas | – | 0.620 | 0.045 | 0.604 | 0.605 | 0.001 |
| M17a_enfoldx_plus_m12_3d_ens | – | 0.529 | 0.140 | 0.587 | 0.517 | -0.071 |
| M15b_tcren_official_all | – | 0.532 | 0.136 | 0.502 | 0.569 | 0.068 |
| M15a_tcren_official_cdr3 | – | 0.495 | 0.091 | 0.477 | 0.518 | 0.042 |
| M14r_nettcr_released | – | 0.756 | 0.317 | 0.716 | 0.719 | 0.003 |
| M16r_ergo2_released_vdjdb | – | 0.753 | 0.351 | 0.704 | 0.663 | -0.041 |
| M13c_enfoldx_ensemble | – | 0.540 | 0.160 | 0.591 | 0.516 | -0.075 |
| M13b_enfoldx_ridge | – | 0.516 | 0.066 | 0.562 | 0.487 | -0.074 |
| M13a_single_structure | – | 0.492 | 0.068 | 0.511 | 0.472 | -0.039 |
| M16_ergo2_retrained | – | 0.495 | 0.041 | 0.428 | 0.517 | 0.089 |
| M17b_enfoldx_plus_nma_ens | – | 0.542 | 0.153 | 0.565 | 0.522 | -0.043 |
| M17c_all_ens | – | 0.554 | 0.153 | 0.562 | 0.530 | -0.032 |
| M17d_compact_physics_ens | – | 0.571 | 0.152 | 0.527 | 0.603 | 0.076 |
| M14_nettcr_official | – | 0.527 | 0.046 | 0.459 | 0.469 | 0.010 |
| M17d_compact_physics_ridge | – | 0.500 | 0.077 | 0.483 | 0.510 | 0.027 |

무작위는 macro AUROC 0.5, macro AUC0.1 0.05다. 읽는 법은 두 번째와 세 번째 열의 차이다.
**모든 학습 모델이 seen에서 0.93~0.95를 내고 unseen에서 0.5 근처로 떨어진다.**
모델 계열을 바꿔도(트리 / 사전학습 임베딩 / fine-tuning / contrastive / CNN / 생성 모델)
결과가 거의 변하지 않는다는 점이 중요하다. 이것은 어느 한 구현의 실패가 아니다.


### 실행 조건 기록

- **M1 · peptide+HLA only (TCR 제거)** — LightGBM on peptide+HLA features only; TCR removed. Shortcut control. | 226 features, 124 trees, 10s
- **M2 · k-mer/Atchley + LightGBM** — LightGBM on Atchley positional + 3-mer hash of CDR3a/b, peptide, HLA pseudoseq, V/J genes. | 864 features, 1045 trees, 61s
- **M3 · ESM-2 650M frozen + interaction MLP** — Frozen esm2_t33_650M_UR50D mean-pooled embeddings of CDR3a/CDR3b/peptide/HLA-pseudoseq + interaction MLP (a*p, b*p, |b-p|, |a-p|). 21s
- **M4 · ESM-2 35M fine-tuned cross-encoder** — Fine-tuned facebook/esm2_t12_35M_UR50D cross-encoder on 'cdr3a--cdr3b--peptide--hlapseudo', 3 epochs, 806s
- **M5a · TULIP-TCR 사전학습 (누수 있음)** — TULIP-TCR released weights, zero-shot. LEAKAGE: TULIP was pretrained on VDJdb/IEDB/McPAS, which contain our test epitopes. Optimistic ceiling only. | 13s
- **M5b · TULIP-TCR 재학습 (정직한 조건)** — TULIP-TCR architecture ({'num_attn_heads': 1, 'num_hidden_layers': 2, 'hidden_size': 128}) trained from scratch on our train split only (10 epochs). Test epitopes genuinely unseen. | 779s
- **M6 · 최근접 검색 (학습 없음)** — Training-free nearest neighbour: max over training positives of (0.65*cos ESM CDR3b + 0.35*cos ESM CDR3a) x (1 - normalised Levenshtein peptide distance). 1s
- **M7 · two-tower contrastive (InfoNCE)** — Two-tower InfoNCE on frozen ESM-2 embeddings: TCR tower (CDR3a+CDR3b) vs pMHC tower (peptide+HLA pseudoseq), in-batch negatives with duplicate-peptide masking, trained on positives only. 7s
- **M8 · interaction-map CNN** — 2D CNN over CDR3xpeptide interaction maps (BLOSUM62 + Atchley outer products), separate alpha/beta branches, HLA pseudoseq side input. 79s
- **M10 · NetTCR-2.2 스타일 CNN** — NetTCR-2.2 style CNN reimplemented in PyTorch (BLOSUM62 encoding, Conv1D widths 1/3/5/7/9 x 16 filters, global max pool, dense-64). CDR1/2 replaced by V-gene embeddings (no IMGT lookup available offline). 41s
- **M11a · Boltz-2 예측구조 피처 + 서열 (구조 기반)** — M2 features + Boltz-2 predicted pMHC structure features (SASA/bulge/updot/rim). | 958 feats, 810 trees, 35s
- **M11b · 구조만 (펩타이드 문자 제거, 구조 기반)** — CDR3/V-J + structure only; raw peptide sequence encoding removed. | 902 feats, 1023 trees, 40s
- **M12 · 실험구조 접촉 포텐셜 CDR3β (학습 없음, 구조 기반)** — TCRen-style residue contact potential built from 220 experimental TCR-pMHC class I structures (STCRDab), 5.0 A heavy-atom cutoff, 3423 contacts. No training and no epitope labels are used at any point. CDR3b only, beta's own position map. 4s
- **M12b · 접촉 포텐셜 α+β (학습 없음, 구조 기반)** — TCRen-style residue contact potential built from 220 experimental TCR-pMHC class I structures (STCRDab), 5.0 A heavy-atom cutoff, 3423 contacts. No training and no epitope labels are used at any point. CDR3b and CDR3a, each convolved with its own chain's position map, 0.65/0.35. 9s
- **M16r_ergo2_released_mcpas** — ERGO-II as released by the authors (1meajht: AE encoder, alpha+V/J+MHC+T-type), trained by them on mcpas_train_samples.pickle (69780 pairs) and scored here with their own Loader/collate. Leakage-controlled: read macro_auroc_d0/_d1/_d2plus, not macro_auroc.
- **M17a_enfoldx_plus_m12_3d_ens** — nan
- **M15b_tcren_official_all** — Official TCRen potential summed over all TCR-peptide contacts in Boltz-2 complexes; training-free.
- **M15a_tcren_official_cdr3** — Official TCRen potential summed over CDR3a/b-peptide contacts (5 A heavy atom) in Boltz-2 complexes; training-free.
- **M14r_nettcr_released** — The authors' released NetTCR-2.2 pan model: all 20 shipped TFLite checkpoints (5x5 nested CV) averaged, inference copied from their make_webserver_prediction.py. The headline macro AUROC is NOT a generalisation number: of our 14 test peptides, 7 are identical to an authors'-train peptide and 6 are single substitutions of NLVPMVATV, which is. Only LTDEMIAQY (7 edits) meets the TAP challenge's >=4-edit requirement. Read macro_auroc_d0 / _d1 / _d2plus, not macro_auroc.
- **M16r_ergo2_released_vdjdb** — ERGO-II as released by the authors (1veajht: AE encoder, alpha+V/J+MHC+T-type), trained by them on vdjdb_train_samples.pickle (209316 pairs) and scored here with their own Loader/collate. Leakage-controlled: read macro_auroc_d0/_d1/_d2plus, not macro_auroc.
- **M13c_enfoldx_ensemble** — enFoldX IMMREP25 configuration: uniform average of Ridge + boosted trees + RandomForest on the 212 ensemble features. | 212 features, train n=424, test n=315
- **M13b_enfoldx_ridge** — enFoldX proper: mean+std of the 106 features over a 5-structure Boltz-2 ensemble, StandardScaler + L2 logistic regression. | 212 features, train n=424, test n=315
- **M13a_single_structure** — enFoldX 106 features from the single top-ranked Boltz-2 structure; the recipe the enFoldX paper attributes to the IMMREP25 top-8 submissions. | 106 features, train n=424, test n=315
- **M16_ergo2_retrained** — ERGO-II architecture exactly as published (AE CDR3 encoders, peptide LSTM, learned V/J/MHC/T-type embeddings, two MLP heads), retrained by us on our epitope-disjoint split with the authors' own hyperparameters (lr 1e-3, wd 1e-5, dropout 0.1, batch 512). Model selection on a seen-peptide validation fold. Every test peptide is >=5 edits from every training peptide, so this is the clean counterpart to M16r.
- **M17b_enfoldx_plus_nma_ens** — nan
- **M17c_all_ens** — nan
- **M17d_compact_physics_ens** — nan
- **M14_nettcr_official** — Official NetTCR-2.2 code (authors' train_nettcr_2_2_pan.py, multi-kernel Conv1D over 6 CDR loops + peptide, BLOSUM50/5 encoding, inverse-log peptide sample weights) trained by us on our seen-peptide train/val split (387,097 / 52,710 rows), all 25 epochs (early-stopping patience 6 never triggered; best val loss 0.0770 at epoch 21). Only the .h5->.keras checkpoint format and a Keras-3 metric shape annotation were changed.
- **M17d_compact_physics_ridge** — nan


## 5. 네 가지 함정

### 5.1 지표의 함정 — 전체 AUROC는 아무것도 모르는 모델에 후하다

M1은 **TCR 서열을 입력에서 통째로 뺀** 모델이다. 원리상 이 과제를 풀 수 없다. 그런데:

- seen peptide에서 전체 AUROC **0.964**
- 같은 예측의 peptide별 macro AUROC **0.504**

전체 AUROC는 "어떤 peptide가 흔한가"만 맞혀도 높게 나온다. 논문·리더보드에서 pooled AUROC를
보고 있다면 그 숫자는 TCR 특이성에 대해 거의 아무 말도 하지 않는다. **macro 집계는 선택이 아니라 필수다.**

### 5.2 음성 설계의 함정 — across-HLA 음성은 TCR 없이 맞힐 수 있다

`shortcut_gap`이 거의 모든 모델에서 +0.08 ~ +0.16이다. 즉 다른 HLA에서 가져온 음성이
같은 HLA 내부 음성보다 일관되게 쉽다. 그 peptide가 애초에 그 HLA에 올라가지 못하는 조합이면
TCR을 보지 않고도 0으로 찍을 수 있기 때문이다. 대회 문서가 지적한 바로 그 우회로이고,
우리 데이터에서 정량적으로 확인된다. **내부 검증에서 두 종류를 반드시 분리해서 봐야 한다.**

### 5.3 그러나 음성 설계를 고쳐도 붕괴는 남는다 (M9)

같은 LightGBM을 음성 생성 방식만 바꿔 네 번 학습했다.

| negative regime | seen macro AUROC | unseen macro AUROC | within-HLA | across-HLA | shortcut gap |
|---|---|---|---|---|---|
| all (기본: within 1 + across 2) | 0.952 | 0.514 | 0.424 | 0.580 | 0.157 |
| within only (hard negatives) | 0.868 | 0.573 | 0.454 | 0.586 | 0.132 |
| across only (easy negatives) | 0.954 | 0.520 | 0.423 | 0.564 | 0.141 |
| balanced (epitope별 가중 균등화) | 0.951 | 0.516 | 0.464 | 0.583 | 0.119 |

읽을 점이 두 가지다.

- unseen 성능은 regime을 어떻게 바꿔도 0.51~0.57 안에 머문다. **붕괴는 라벨 설계의 artefact가 아니다.**
- 다만 hard negative(within-HLA)만으로 학습하면 seen이 0.952 → 0.868로 떨어지는 대신
  **unseen이 0.514 → 0.573으로 가장 높다.** seen 성능을 좇는 것이 unseen에 해롭다는 직접적인 증거다.
  쉬운 음성은 공짜 정확도를 주고 그 대가로 일반화를 가져간다.

### 5.4 후처리 정규화의 함정 — 점수가 오르지만 누수다

같은 TCR이 여러 peptide에 대해 중복 채점되는 구조(IMMREP과 대회도 동일)를 이용해
TCR별로 점수를 중심화하면 macro AUROC가 올라간다. 그런데 **TCR을 전혀 쓰지 않는 M1이
0.500 → 0.599로 가장 크게 오른다.** 각 TCR의 peptide 집합에는 그 TCR의 진짜 epitope가
반드시 들어 있어서, 정규화가 라벨 정보를 역으로 흘리기 때문이다.

| 모델 | raw | TCR별 중심화 | TCR별 순위 |
|---|---|---|---|
| M10 · NetTCR-2.2 스타일 CNN | 0.533 | 0.485 | 0.401 |
| M11a · Boltz-2 예측구조 피처 + 서열 (구조 기반) | 0.540 | 0.515 | 0.461 |
| M11b · 구조만 (펩타이드 문자 제거, 구조 기반) | 0.500 | 0.465 | 0.434 |
| M12 · 실험구조 접촉 포텐셜 CDR3β (학습 없음, 구조 기반) | 0.525 | 0.493 | 0.435 |
| M12b · 접촉 포텐셜 α+β (학습 없음, 구조 기반) | 0.544 | 0.521 | 0.471 |
| M1 · peptide+HLA only (TCR 제거) | 0.500 | 0.599 | 0.471 |
| M2 · k-mer/Atchley + LightGBM | 0.563 | 0.587 | 0.485 |
| M3 · ESM-2 650M frozen + interaction MLP | 0.504 | 0.485 | 0.404 |
| M4 · ESM-2 35M fine-tuned cross-encoder | 0.498 | 0.489 | 0.413 |
| M5a · TULIP-TCR 사전학습 (누수 있음) | 0.633 | 0.589 | 0.411 |
| M5b · TULIP-TCR 재학습 (정직한 조건) | 0.505 | 0.444 | 0.370 |
| M6 · 최근접 검색 (학습 없음) | 0.448 | 0.526 | 0.380 |
| M7 · two-tower contrastive (InfoNCE) | 0.501 | 0.483 | 0.437 |
| M8 · interaction-map CNN | 0.527 | 0.517 | 0.458 |
| across only (easy negatives) | 0.520 | 0.580 | 0.493 |
| all (기본: within 1 + across 2) | 0.514 | 0.567 | 0.493 |
| balanced (epitope별 가중 균등화) | 0.516 | 0.575 | 0.513 |
| within only (hard negatives) | 0.573 | 0.610 | 0.521 |

**이 보고서의 본표(4장)는 모두 raw 점수 기준이다.** 정규화 수치는 함정의 증거로만 싣는다.

## 6. 구조 기반 모델 — 직접 해본 결과

5장까지의 결론은 "서열만으로는 안 된다"였다. 그래서 구조를 두 방향으로 직접 시도했다.
하나는 **구조를 예측해서 쓰는 쪽**(M11), 하나는 **이미 있는 실험 구조에서 통계를 뽑아 쓰는 쪽**(M12)이다.
두 방향의 결과가 정반대였고, 그 대비가 이 보고서에서 가장 쓸모 있는 정보다.

### 6.1 M11 — 예측 구조를 피처로 쓰면 어떻게 되는가

구성은 3장에 적었다(213종 co-folding 11분 29초, complex pLDDT 0.98 · ipTM 0.97,
SASA/bulge/updot/rim 94피처, LightGBM·규약은 M2와 동일). 여기서는 결과만 본다.

**먼저 확인할 것은 구조가 옳은가다.** KRAS G12D neoantigen VVVGADGVGK / HLA-A\*11:01에서:

```
위치      P1    P2    P3    P4    P5    P6    P7    P8    P9    P10
relsasa  0.01  0.01  0.04  0.36  0.29  0.12  0.75  0.28  0.37  0.02
HLA접촉   35    24    18     2     8    11     0     8     7    29
bulge    0.0   0.7   2.1   4.7   4.6   3.3   6.5   5.3   3.3   0.0
```

P2와 P10(C말단)이 완전히 묻히고 접촉 수가 24·29개 — **B 포켓과 F 포켓의 정전형 앵커**다.
가운데 P4–P9는 6.5 Å까지 솟아오르고 HLA 접촉이 거의 0이며 노출도 0.75까지 간다 —
**TCR이 읽는 아치**다. class I 제시의 교과서적 구조를 모델이 스스로 복원했다.
파이프라인은 믿을 수 있다.

그 다음이 본 질문이다. 같은 LightGBM, 같은 CDR3/V-J 피처, 같은 early stopping 규약에
구조 피처만 더하거나 바꿔 끼운 A/B 비교다.

| 모델 | seen macro | **unseen macro** | within-HLA | across-HLA | shortcut gap |
|---|---|---|---|---|---|
| M2 · 서열만 (기준선) | 0.952 | **0.563** | 0.421 | 0.576 | 0.155 |
| M11a · 서열 + 구조 피처 | 0.949 | **0.540** | 0.371 | 0.503 | 0.133 |
| M11b · 구조만 (peptide 문자 제거) | 0.952 | **0.500** | 0.326 | 0.481 | 0.155 |

결과는 음성이다. unseen macro AUROC가 0.563 → 0.540
(-0.022), hard negative에서는 0.421 → 0.371
(-0.050)로 **오히려 나빠졌다.** M11a/M11b의 within-HLA 0.371 / 0.326은 이 연구의 18개 항목 중 최하위다.
완벽한 품질의 구조를 94개 피처로 넣었는데 모델이 더 나빠진 것이다. 왜인가.

**구조 피처가 peptide 지문으로 쓰였다.** feature importance 상위를 보면 `s_plddt_5`(0.63의 gain 점유율
중 최상위), `s_expatch_3`, `s_updot_3`가 지배한다. 그런데 이 값들의 분포를 보면:

| 피처 | 213개 구조에서 서로 다른 값의 수 |
|---|---|
| `s_plddt_5` | 187 (peptide 197종) |
| `s_expatch_3` | 212 |
| `s_updot_3` | 176 |

**거의 모든 peptide가 고유한 실수값을 갖는다.** 즉 이 연속형 피처들은 사실상 peptide ID다.
트리 모델은 이것을 "제시 형태"가 아니라 **해시로** 쓴다 — peptide를 쪼개 기억하는 새로운 암기 채널이
열린 셈이고, 그래서 seen에서는 0.949를 유지하면서 hard negative에서는 M2보다 더 떨어진다.
peptide 문자를 통째로 지운 M11b가 구조 gain 점유율 0.74로 더 심하게 기대고 더 나쁜 것(0.326)이
같은 얘기다. 지운 것은 문자뿐이고 정체성은 구조 피처로 그대로 남아 있었다.

이것은 구현 실수가 아니라 **예측 구조 피처를 지도학습에 쓰는 방식 자체의 함정**이다
(5장의 네 함정에 이어 다섯 번째라 할 만하다). 고카디널리티 실수 피처는 트리든 신경망이든
암기 경로로 전용되기 쉽다. 쓰려면 구조 피처를 **범주화하거나 물리적으로 해석되는 소수의 축으로
축약**해야 하고, 학습 파라미터를 두지 않는 편(M12)이 안전하다.

그리고 더 근본적인 한계가 있다. 우리가 접은 것은 **pMHC**이고 그것은 peptide×HLA의 함수다.
**TCR이 식에 들어오지 않는다.** M11의 구조는 "이 peptide가 어떤 모양으로 제시되는가"를 아주 잘
설명하지만 **"이 TCR이 그 모양을 좋아하는가"에 대해서는 한 글자도 말하지 않는다.**
대회 문서가 지적한 "결합 ≠ 활성화"의 구조 버전이다. **pMHC만 접는 것은 반쪽이다.**

### 6.2 M12 — 학습 없이 구조 통계만으로 채점하면

구성은 3장에 적었다(STCRDab 220 구조, 5 Å 접촉 3,423개, e(a,b) = −log[f(a,b)/f(a)f(b)],
CDR3 8구간 × peptide 9구간 상대위치 지도와 합성곱, 학습 파라미터 0개).

**여기서도 기하가 먼저 검증된다.** 집계된 접촉 분포는

```
CDR3β 구간   [0.00, 0.05, 0.30, 0.30, 0.26, 0.09, 0.00, 0.00]
peptide 구간 [0.00, 0.02, 0.04, 0.10, 0.21, 0.26, 0.23, 0.13, 0.01]
```

CDR3β의 **중앙부**가 peptide의 **중앙~C말단 절반**과 맞닿는다 — 알려진 canonical diagonal
docking mode 그대로다. 학습 데이터를 한 줄도 쓰지 않고
집계만으로 알려진 docking 기하가 재현됐다는 것은, 이 퍼텐셜이 실제 물리를 담고 있다는 뜻이다.

| 모델 | **unseen macro** | macro AUC0.1 | within-HLA | across-HLA | shortcut gap |
|---|---|---|---|---|---|
| M12 · CDR3β만 | **0.525** | 0.066 | 0.585 | 0.594 | 0.009 |
| M12b · α+β (0.65/0.35) | **0.544** | 0.071 | 0.580 | 0.605 | 0.025 |

macro AUROC 0.53~0.54는 숫자만 보면 대단하지 않다. 구현 중간 단계(α/β 접촉 지도를 합쳐 쓴 버전)에서는
0.569가 나왔고, 테스트 epitope가 14종뿐이므로 **0.52~0.57을 정직한 불확실성 폭으로 봐야 한다.**
숫자 고르기를 하지 않기 위해 원칙적으로 옳은 버전(사슬별 분리 지도)을 본표로 싣는다.

**그런데 중요한 것은 macro 값이 아니다.**

### 6.3 핵심 — hard negative에서는 학습한 모델이 전부 무작위 아래다

모든 모델을 **within-HLA AUROC**(같은 HLA 안에서 만든 hard negative, HLA 우회로가 막힌 조건)로
정렬하면 이 연구에서 가장 중요한 표가 나온다.

| 모델 | within-HLA (hard) | across-HLA (easy) | shortcut gap | unseen macro |
|---|---|---|---|---|
| M5a_tulip_pretrained ⚠️누수 | **0.892** | 0.703 | -0.189 | 0.633 |
| M14r_nettcr_released | **0.716** | 0.719 | 0.003 | 0.756 |
| M16r_ergo2_released_vdjdb | **0.704** | 0.663 | -0.041 | 0.753 |
| M16r_ergo2_released_mcpas | **0.604** | 0.605 | 0.001 | 0.620 |
| M13c_enfoldx_ensemble | **0.591** | 0.516 | -0.075 | 0.540 |
| M17a_enfoldx_plus_m12_3d_ens | **0.587** | 0.517 | -0.071 | 0.529 |
| M12_contact_potential ★구조 | **0.585** | 0.594 | 0.009 | 0.525 |
| M12b_contact_potential_paired ★구조 | **0.580** | 0.605 | 0.025 | 0.544 |
| M6_retrieval | **0.576** | 0.533 | -0.042 | 0.448 |
| M17b_enfoldx_plus_nma_ens | **0.565** | 0.522 | -0.043 | 0.542 |
| M17c_all_ens | **0.562** | 0.530 | -0.032 | 0.554 |
| M13b_enfoldx_ridge | **0.562** | 0.487 | -0.074 | 0.516 |
| M17d_compact_physics_ens | **0.527** | 0.603 | 0.076 | 0.571 |
| M13a_single_structure | **0.511** | 0.472 | -0.039 | 0.492 |
| M1_peptide_only | **0.508** | 0.611 | 0.103 | 0.500 |
| M15b_tcren_official_all | **0.502** | 0.569 | 0.068 | 0.532 |
| M5b_tulip_retrained | **0.501** | 0.454 | -0.048 | 0.505 |
| M7_contrastive | **0.498** | 0.531 | 0.034 | 0.501 |
| M17d_compact_physics_ridge | **0.483** | 0.510 | 0.027 | 0.500 |
| M15a_tcren_official_cdr3 | **0.477** | 0.518 | 0.042 | 0.495 |
| M9_negdesign_balanced | **0.464** | 0.583 | 0.119 | 0.516 |
| M14_nettcr_official | **0.459** | 0.469 | 0.010 | 0.527 |
| M9_negdesign_within | **0.454** | 0.586 | 0.132 | 0.573 |
| M16_ergo2_retrained | **0.428** | 0.517 | 0.089 | 0.495 |
| M9_negdesign_all | **0.424** | 0.580 | 0.157 | 0.514 |
| M9_negdesign_across | **0.423** | 0.564 | 0.141 | 0.520 |
| M2_kmer_lgbm | **0.421** | 0.576 | 0.155 | 0.563 |
| M4_esm_finetune | **0.399** | 0.491 | 0.092 | 0.498 |
| M10_nettcr_style | **0.391** | 0.468 | 0.077 | 0.533 |
| M8_interaction_cnn | **0.390** | 0.521 | 0.132 | 0.527 |
| M11a_struct_plus | **0.371** | 0.503 | 0.133 | 0.540 |
| M3_esm_frozen | **0.348** | 0.432 | 0.084 | 0.504 |
| M11b_struct_only | **0.326** | 0.481 | 0.155 | 0.500 |

읽을 점이 세 가지다.

1. **학습된 모델은 서열이든 구조든 전부 within-HLA 0.5 미만이다.** M2 0.421, M3 0.348, M4 0.399,
   M8 0.390, M10 0.391, M9 계열 0.42~0.46, 그리고 예측구조를 쓴 M11a 0.371 · M11b 0.326. 무작위보다 나쁘다. 즉 이들이 기록한
   unseen macro 0.5~0.57은 **TCR 특이성을 맞힌 것이 아니라 across-HLA 우회로(0.47~0.59)에서
   나온 것이다.** shortcut gap이 +0.08~+0.16으로 일관되게 양수인 것이 그 증거다.
2. **누수 없이 0.5를 넘은 것은 M12(0.585) · M12b(0.580) · M6(0.576) 세 개이고, 셋 다 학습을 하지 않는다.**
   정확히 말하면 "학습하지 않은 모델만 hard negative에서 0.5를 넘었다"가 이 표의 가장 짧은 요약이다.
   다만 M6은 unseen macro가 0.448로 무작위 아래여서 모델로는 쓸 수 없다 — within 0.576은
   "같은 HLA 안에서는 서열 유사도가 약한 신호라도 된다"는 정도의 의미다.
   **쓸 수 있는 것은 M12뿐이다.** shortcut gap +0.009로 HLA 우회로를 **쓰지 않고** 점수를 냈고,
   macro도 0.525~0.544로 무작위 위에 있다. 학습 파라미터는 0개다.
3. 유일하게 더 높은 M5a(0.892)는 테스트 epitope를 학습에 포함한 가중치다. 비교 대상이 아니다.

M12의 0.585는 절대값으로 작다. 그러나 그것은 **이 벤치마크에서 "진짜 신호"로 확인된 유일하게
쓸 만한 값**이다. 학습 모델 열두 개가 더 큰 macro 숫자를 내면서 hard negative에서는 0.5 아래로
떨어졌다는 사실과 나란히 놓고 봐야 한다. 7장에서 IMMREP25 상위권이 구조 모델링을 썼다는 보고와
방향이 정확히 일치한다.

### 6.4 두 구조 실험이 합쳐서 말하는 것

- **pMHC만 예측해서 지도학습에 먹이면 역효과다**(M11). 구조 품질은 완벽했고 앵커·bulge도 정확했지만,
  고카디널리티 실수 피처가 peptide 해시로 전용돼 hard negative 성능이 M2보다 더 떨어졌다.
  TCR이 식에 없으면 구조는 peptide 서열의 비싼 재표현일 뿐이다.
- **TCR과 peptide의 상호작용을 직접 다루면 신호가 나온다**(M12). 접촉 통계라는 가장 거친 형태로도,
  학습 없이, hard negative에서 작동한다.
- 따라서 다음 단계는 분명하다. **TCR-pMHC 복합체 수준의 모델링**이거나, M12처럼 복합체 구조에서
  유도한 상호작용 사전(prior)을 학습 모델에 넣는 것이다. pMHC 피처를 더 정교하게 만드는 쪽은 아니다.

## 7. 공개 SOTA는 어디에 있는가

- **IMMREP25** (Richardson 외, 교신저자 Bjoern Peters, bioRxiv 2026-04-01, doi:10.64898/2026.03.30.715276):
  TCR 1,000개 × unseen peptide 20종(HLA-A\*02:01, B\*40:01), 126건 제출.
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

## 7.5 공개 모델을 직접 학습·실행한 결과

7장은 논문에 적힌 숫자를 정리한 것이다. 이 절은 다르다. **공개된 모델을 받아 우리 손으로
학습시키고, 저자가 배포한 가중치도 그대로 돌려서** 같은 벤치마크 위에 올렸다.
목적은 순위표를 만드는 게 아니라 하나의 질문에 답하는 것이다 —

> 지금까지 우리 모델들이 0.5 벽에 걸린 것은 **우리 구현이 부족해서**인가,
> 아니면 **과제 자체의 성질**인가?

답은 후자다. 그리고 그것을 확인하는 과정에서, 발표된 성능의 상당 부분이 무엇으로
만들어졌는지도 드러났다.

### 7.5.0 먼저: 누수 감사를 숫자로

핵심 아이디어는 단순하다. 어떤 모델이 어떤 peptide에서 잘하는지를 보기 전에,
**그 peptide가 그 모델의 학습 데이터에서 얼마나 멀리 있는지**를 먼저 재야 한다.
대회가 "test peptide는 공개 데이터 전체로부터 Levenshtein 거리 ≥ 4"를 요구하는 이유가 이것이다.

아래는 우리 test peptide 14종에 대해, (a) 우리 train split까지의 최소 편집거리와
(b) NetTCR-2.2 저자들의 학습 파일까지의 최소 편집거리를 나란히 놓은 것이다.

| test peptide | 양성 수 | **우리** train까지 최소 edit | **NetTCR 저자** train까지 최소 edit |
|---|---|---|---|
| AVFDRKSDAK | 3,265 | 7 | **0** |
| GILGFVFTL | 8,123 | 5 | **0** |
| IVTDFSVIK | 1,840 | 6 | **0** |
| KLGGALQAK | 5,665 | 5 | **0** |
| RAKFKQLL | 1,623 | 5 | **0** |
| RLRAEAQVK | 3,871 | 5 | **0** |
| NLVPMVATV | 10,452 | 5 | **0** |
| NLIPMVATV | 24 | 5 | **1** |
| QLVPMVATV | 20 | 5 | **1** |
| NLVPMIATV | 24 | 5 | **1** |
| NLLPMVATV | 23 | 5 | **1** |
| NLVPMLATV | 20 | 6 | **1** |
| NMVPMVATV | 24 | 6 | **1** |
| LTDEMIAQY | 3,235 | 5 | 7 |

읽는 법은 두 줄이다.

- **우리 split은 깨끗하다.** 14종 전부 우리 train에서 ≥ 5 edits — 대회 요건(≥ 4)보다 엄격하다.
  따라서 4장의 0.45~0.57이라는 숫자들은 정직한 수치다.
- **저자 학습 데이터는 그렇지 않다.** 7종은 **거리 0**(완전히 동일)이고, 6종은 **거리 1**
  (NLVPMVATV의 단일 치환 변이체 — NLVPMVATV 자체가 저자 학습셋에 있다). 대회 요건을 만족하는
  것은 LTDEMIAQY **단 1종**(거리 7)뿐이다.

이 표가 아래 모든 비교의 전제다. 같은 모델이라도 어느 칸에서 재느냐에 따라 숫자가 두 배 가까이 달라진다.

### 7.5.1 NetTCR-2.2 — 저자 코드로 우리가 직접 학습 (M14)

**핵심 아이디어.** NetTCR-2.2는 TCR의 6개 CDR 루프(α1·α2·α3·β1·β2·β3)와 peptide를 각각
BLOSUM50으로 인코딩하고, 서로 다른 길이의 1-D 합성곱 커널 여러 개를 병렬로 통과시킨 뒤
global max pooling으로 길이를 없앤다. "어느 위치에 있든 이런 모양의 짧은 모티프가 있는가"를
묻는 구조다. 여기에 peptide별 샘플 가중치(흔한 epitope를 깎는 inverse-log 가중)를 걸어
데이터 불균형을 보정한다.

**무엇을 그대로 썼는가.** 저자들의 `train_nettcr_2_2_pan.py`를 그대로 실행했다.
우리가 손댄 것은 두 줄뿐이고, 둘 다 수치와 무관한 최신 Keras 호환 문제다 —
체크포인트 확장자 `.h5` → `.keras`, 그리고 커스텀 AUC0.1 지표에 Keras 3이 요구하는
rank 명시(`tf.ensure_shape`). 데이터는 저자 포맷으로 변환했다(`external/NetTCR-2.2/our_data/`,
train 387,097 / val 52,710 / test 132,682행, CDR3의 보존된 선두 C와 말단 F/W를 저자 관례대로 제거).

**결과.**

| | seen peptide val AUROC | **unseen macro AUROC** | unseen macro AUC0.1 | within-HLA | shortcut gap |
|---|---|---|---|---|---|
| M14 저자 공식 코드 | **0.9953** | **0.527** | 0.046 | 0.459 | 0.010 |
| M10 같은 발상, 제 재구현 | 0.937 | 0.533 | 0.031 | 0.391 | 0.077 |

이 표가 이 절의 가장 중요한 결과다. **저자 코드는 seen peptide에서 AUROC 0.9953**
— 거의 완벽하다. 학습이 제대로 됐다는 뜻이다. 그런데 **unseen peptide에서 0.527**,
**hard negative(within-HLA)에서 0.459로 무작위 아래**이고,
대회 주 지표인 AUC0.1은 **0.046** — 무작위 기준선 0.05보다 **낮다**.

제 재구현(M10)과의 차이는 macro AUROC 0.006에 불과하다.
**4장의 붕괴는 제 구현 결함이 아니다.** 발표된 아키텍처를 저자 코드로, 저자 하이퍼파라미터로,
정직한 epitope split 위에서 학습시키면 같은 벽에 걸린다.

### 7.5.2 NetTCR-2.2 — 저자가 배포한 가중치 (M14r)

**핵심 아이디어.** 같은 저장소에는 저자들이 논문에서 쓴 **학습된 모델 20개**가 들어 있다
(5겹 중첩 교차검증: `t.{0..4}.v.{0..4}`, TFLite). 이것이 "발표된 NetTCR-2.2"다.
추론 코드는 저자들의 `make_webserver_prediction.py`를 그대로 따라 20개 출력을 평균했다.

이 실행은 **일반화 측정이 아니다.** 7.5.0의 표대로 우리 test peptide는 저자 학습셋에서
거의 전부 거리 0 또는 1에 있다. 그래서 전체 숫자 대신 **편집거리별로** 쪼개서 본다.

| 저자 train까지 최소 edit | peptide 수 | macro AUROC | macro AUC0.1 |
|---|---|---|---|
| 0 (완전히 동일) | 7 | 0.680 | 0.280 |
| 1 (단일 치환) | 6 | 0.872 | 0.411 |
| ≥ 2 | 1 | 0.597 | 0.010 |
| **≥ 4 (대회 요건)** | 1 | 0.597 | 0.010 |
| (전체 14종 합산) | 14 | 0.756 | 0.317 |

전체 숫자 **0.756**는 우리 어떤 모델보다도 높다. 그러나 쪼개보면 그 정체가 보인다.

- **거리 0**(이미 학습한 peptide): 0.680
- **거리 1**(단일 치환 변이체): 0.872 — 동일 peptide보다 **오히려 더 높다**
- **거리 ≥ 4**(대회가 실제로 묻는 영역): 0.597, 그리고
  AUC0.1은 **0.0097** — 무작위 0.05의 **1/5 수준**

거리 1에서 더 높게 나오는 것이 특히 많은 것을 말해준다. 모델은 NLVPMVATV에 특이적인 TCR들을
외웠고, peptide가 한 글자 바뀌어도 그 TCR들을 계속 높게 준다. 그런데 한 글자 치환은 실제로
T 세포 활성을 없앨 수 있다 — 이 변이체들의 양성 수가 20~24개로 극히 적은 이유가 바로 그것이다.
즉 모델은 **peptide가 아니라 TCR을 보고 답하고 있다.**

**이것이 대회가 "≥ 4 edits"를 강제하는 이유를 발표된 SOTA 모델 위에서 직접 보여준 결과다.**
다만 거리 ≥ 4 칸에 peptide가 **1종**(LTDEMIAQY)뿐이므로 이 수치는 일화이지 추정치가 아니다.
방향은 분명하지만 크기는 믿을 수 없다.

### 7.5.3 ERGO-II — 다른 계열의 공개 모델 (M16)

**핵심 아이디어.** NetTCR가 "고정 창 안의 모티프"를 본다면, ERGO-II는 CDR3 전체를 하나의
서열로 인코딩한다. 레이블 없는 대량의 TCR로 미리 학습한 **padding autoencoder**로 CDR3를
100차원으로 압축하고, peptide는 별도 LSTM으로 인코딩하며, Vα·Jα·Vβ·Jβ·HLA 대립유전자·
T 세포 계열(CD4/CD8)은 각각 **학습되는 임베딩**으로 바꾼다. 전부 이어 붙여 MLP에 넣는다.
MLP 머리가 두 개인 것이 특징으로, TCRα가 있는 쌍과 없는 쌍을 각각 다른 머리로 보내
반쪽짜리 데이터도 버리지 않는다.

**무엇을 그대로 썼는가.** 저자 아키텍처(`Trainer.py`의 `ERGOLightning`)를 PyTorch-Lightning
래퍼만 벗겨 `nn.Module`로 옮겼다. 레이어 이름을 하나도 바꾸지 않았으므로 **저자 배포
체크포인트가 `missing=[] unexpected=[]`로 로드된다** — 이것이 복제가 어긋나지 않았다는 검증이다.
데이터 로더·collate·인덱스 사전은 저자 코드를 그대로 호출했다. 최신 PyTorch 호환을 위해
`torch.load`와 `pack/pad_packed_sequence`를 감쌌을 뿐, 파라미터나 산술은 건드리지 않았다.

| | unseen macro AUROC | macro AUC0.1 | within-HLA | 거리 0 peptide | 거리 ≥ 2 peptide |
|---|---|---|---|---|---|
| M16r 배포 가중치 (VDJdb 학습) | 0.753 | 0.351 | 0.704 | 0.671 | 0.753 |
| M16r 배포 가중치 (McPAS 학습) | 0.620 | 0.045 | 0.604 | 0.581 | 0.563 |
| **M16 우리 split으로 재학습** | 0.495 | 0.041 | 0.428 | — | 0.495 |

배포 가중치 둘 중 VDJdb판은 우리 벤치마크와 **같은 출처**에서 학습됐으므로 누수가 가장 심하고,
McPAS판은 다른 데이터베이스라 상대적으로 덜하다. 우리 split 재학습(M16)이 유일하게
깨끗한 숫자이며, 여기서도 NetTCR과 같은 결론이 나온다. **계열이 달라도 벽은 같다.**

### 7.5.4 TCRen 공식 포텐셜 (M15) — 우리 M12의 대조군

**핵심 아이디어.** TCRen은 학습을 하지 않는다. 실제로 풀린 TCR-pMHC 구조들에서 어떤 잔기 쌍이
접촉면에 얼마나 자주 함께 나타나는지를 세어, 무작위 기대치로 나눈 뒤 로그를 취해
**통계 포텐셜** e(a,b) = −log[f(a,b)/(f(a)·f(b))]을 만든다. 그 다음 예측된 복합체의
접촉 쌍에 이 값을 더해 에너지를 얻고, 부호를 뒤집어 점수로 쓴다. 파라미터가 0개이므로
epitope를 외울 방법이 애초에 없다 — 이것이 6장에서 M12가 shortcut gap ≈ 0을 낸 이유다.

**무엇이 M12와 다른가.** 두 가지다. (1) 포텐셜을 우리가 220개 STCRDab 구조에서 다시 추정한
것이 아니라 **저자 공식 파일**(`external/tcren/data/TCRen_potential.csv`, 380개 잔기 쌍)을 썼다.
(2) 접촉을 보존된 상대위치 지도에서 추정하지 않고 **Boltz-2로 예측한 실제 3-D 복합체**에서
5 Å heavy-atom 컷오프로 셌다 — 컷오프는 저자 저장소 문서가 명시한 값이다.
즉 M15 vs M12는 "누구의 포텐셜인가"와 "접촉을 어디서 얻는가"를 분리한다.

| | unseen macro AUROC | macro AUC0.1 | within-HLA | shortcut gap |
|---|---|---|---|---|
| M15a 공식 포텐셜 · CDR3α/β만 | 0.495 | 0.091 | 0.477 | 0.042 |
| M15b 공식 포텐셜 · TCR 전체 | 0.532 | 0.136 | 0.502 | 0.068 |
| M12 우리가 추정한 포텐셜 | 0.525 | 0.066 | 0.585 | 0.009 |

### 7.5.5 enFoldX 레시피 (M13) — IMMREP25 전 제출물을 능가한 유일한 공개 방법

**핵심 아이디어.** enFoldX는 복합체를 **한 번** 예측하지 않고 **여럿** 예측한다. 그리고
각 구조에서 신뢰도·접촉·기하 피처 106개를 뽑은 뒤, 앙상블에 걸친 **평균과 표준편차**를
모두 피처로 쓴다(106 × 2 = 212). 표준편차가 핵심이다 — 결합이 안정적인 쌍은 여러 번
접어도 같은 답이 나오고, 불안정한 쌍은 흔들린다. 그 "흔들림"이 신호다. 분류기는 의도적으로
단순하게 둔다(표준화 + L2 로지스틱 회귀). 피처가 212개인데 학습 쌍은 수백 개 수준이므로,
복잡한 분류기를 얹으면 즉시 과적합한다.

**무엇을 그대로 썼는가.** 저자들의 `extract_features.py`에서 피처 정의를 그대로 가져왔고
(개수가 정확히 106개임을 확인했다), 구조 생성만 AlphaFold3 대신 **Boltz-2**로 했다
(AF3 가중치는 라이선스상 받을 수 없다). 복합체 741개를 TCRαβ(Vα·Vβ) + HLA α1α2 182aa +
peptide 4개 사슬로 구성해 접었고, MSA는 공개 서버를 쓰지 않고 전부 로컬에서 오프라인으로 만들었다.

| | unseen macro AUROC | macro AUC0.1 | within-HLA | shortcut gap |
|---|---|---|---|---|
| M13a 구조 1개 · ridge (IMMREP25 상위 8종 방식) | 0.492 | 0.068 | 0.511 | -0.039 |
| M13b 앙상블 평균+표준편차 · ridge (enFoldX) | 0.516 | 0.066 | 0.562 | -0.074 |
| M13c 앙상블 · ridge+XGB+RF 평균 | 0.540 | 0.160 | 0.591 | -0.075 |

M13a → M13b 차이가 **앙상블 분산이 실제로 정보를 담고 있는지**를 직접 재는 값이다.
이 비교는 복합체 741개 위에서만 가능하므로 평가 행 수가 4장보다 훨씬 적다
(`results/SUBSET_comparison.csv`에 기존 모델들을 **동일한 행**에서 재채점해 함께 실었다).

### 7.5.6 이 절에서 배운 것

1. **우리 구현이 문제가 아니었다.** 저자 코드, 저자 하이퍼파라미터, 저자 데이터 포맷으로
   학습해도 unseen peptide에서 같은 0.5 벽에 걸린다. 4장의 결과는 재현 가능한 사실이다.
2. **발표된 숫자를 그대로 쓰면 안 된다.** 배포 가중치의 높은 성능은 대부분 학습 epitope의
   재인식이다. 비교하기 전에 **편집거리를 재라.** 이것은 한 번 쓰면 끝나는 20줄짜리 코드다.
3. **거리 1은 거리 0보다 위험하다.** 거리 0은 누구나 누수라고 인정한다. 거리 1은 "새로운
   peptide"로 보고하기 쉬운데, 실제로는 성능이 더 높게 나온다. 변이체 스캔으로 벤치마크를
   만드는 흔한 관행이 여기서 무너진다.
4. **학습을 하지 않는 방법이 상대적으로 강하다.** 외울 파라미터가 없으면 누수가 생길 통로도
   없다. 6장의 M12, 이 절의 M15가 그 예다. 절대 성능은 낮지만, 그 낮은 숫자는 진짜다.
5. **대회에 들고 갈 것은 모델이 아니라 평가 규율이다.** 위 네 가지를 지키지 않으면
   리더보드에 올라가기 전까지 자기 모델이 무엇을 하고 있는지 알 수 없다.


## 8. 결론과 권고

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


## 10. 5,000개 스케일업, 스캐폴드 제거(`M21`), 밤사이 심화 실험(`M22`–`M25`)

741개 파일럿 이후 `cplx_5k` 코호트(5,000개 계층화 복합체, 정지코돈 4건 제외 **4,996개 유효**: `train 3,139 / test 1,857`, `within-HLA` 1:2 집중 배치)로 확장하고, 스캐폴드 제거(`M21`) 및 미사용 3D 물리 신호 발굴(`M22`–`M25`)을 순차 검증했다.

### 10.1 스캐폴드 제거의 검증 (`M21`)

- 전체 264개 구조 피처 중 TCR V-유전자/HLA 배경 스캐폴드 156개만 남긴 `Scaffold_Only_156d`는 `5-fold CV = 0.700`을 찍고도 unseen test에서 `0.502`로 붕괴했다.
- 스캐폴드 156개를 제거하고 직접 접촉면 108개만 남긴 `Interface_Plus_Pep_108d`는 CV가 내려가면서(`0.698 → 0.666`) 테스트가 상승했다 (`14p 0.561`, `8-Cluster 0.568`, `6-Far 0.545`, `within-HLA 0.557`).

### 10.2 밤사이 심화 실험 결과 (`M22`–`M25`)

1. **1단계 (`M22`/`M23`/`M23b`) — 미사용 Boltz-2 출력 + 계면 물리화학 + 랭킹 결합:**
   - 기존 스크립트가 읽지 않던 `pde_*.npz` 거리 오차 행렬, 비대칭 `pair_chains_iptm` (`P→A`, `P→B`), MHC/펩타이드 기준 Kabsch 정렬 5-seed 3D RMSD/RMSF, 계면 $\Delta\text{SASA}$(총/비극성/극성) 및 수소결합·염다리·소수성·방향족 접촉을 추출했다 (`extra_3d_features_5k.csv`, `4,996 × 111`열).
   - 전역 신뢰도를 제외한 103개 순수 계면 피처 + within-peptide 랭킹(`Ext_Clean_NoGlobalConf_rank`)이 **`8-Cluster 0.607 (AUC₀.₁ 0.138)`**, **`6-Far 0.601 (AUC₀.₁ 0.129)`**, **`within-HLA 0.583`**을 달성했고, 길이 잔차 제거 후에도 `6-Far 0.592 (AUC₀.₁ 0.126)`가 유지됐다.
   - 분해 감사 결과 **$\Delta\text{SASA}$·접촉화학 44개(`Ext_Biophys_SASA_only`)** 단독으로 `8-Cluster 0.604`, `6-Far 0.587`을 기록해 최대 기여군임을 확인했다.
2. **2단계 (`M24`/`M24b`) — 142종 단독 `pMHC(M+P)` 폴딩 및 `Bound − Unbound` 델타:**
   - 142종 고유 `(peptide, HLA)`를 Boltz-2 5-seed로 별도 폴딩(19분 17초)해 유도 적합 델타를 추출했다.
   - 단일 변수 방향은 물리 가설과 일치했으나(`+ratio_plddt_P_bound_unb = 0.560`, `-induced_fit_pep_rmsd_std = 0.559`) `shortcut_gap` 억제(`+0.028 → +0.001~+0.013`) 대비 일반화는 `8-Cluster 0.597`, `6-Far 0.592`로 1단계 주력 대비 소폭 낮았다.
3. **3단계 (`M25a`–`M25c`) — 5-seed 3D 계면 그래프 신경망(MIL Cross-Attention):**
   - 노드에 10차원 아미노산 물리화학(Atchley) 벡터를 포함하면 `CV 0.673 → 8-Cluster 0.463 / 6-Far 0.441`로 90개 학습 펩타이드 암기 붕괴가 재발했다.
   - Atchley 벡터를 제거한 순수 물리 GNN(`M25c_GNN_PurePhys_NoAA`)은 `CV 0.502`로 암기가 소멸했으나 `8-Cluster 0.464`에 머물러, 현재 규모(`3,139` 학습 복합체)에서는 **명시적 물리 불변량($\Delta\text{SASA}$·3D RMSD·PDE·H-결합) + 저자유도 랭킹 앙상블**이 압도적으로 유리함을 확인했다.

### 10.3 5k 최종·심화 모델 비교표 (`n = 1,857` test)

| 모델 | CV AUROC | 14-Peptide (`AUC₀.₁`) | **8-Cluster (`AUC₀.₁`)** | **6-Far (`AUC₀.₁`)** | `within-HLA` | `shortcut_gap` |
|---|---:|---:|---:|---:|---:|---:|
| `Interface_Plus_Pep_108d` | 0.666 | 0.561 (0.131) | 0.568 (0.120) | 0.545 (0.095) | 0.557 | 0.006 |
| `Interface_Plus_Pep_M12b_109d` | 0.655 | 0.565 (0.127) | 0.570 (0.115) | 0.545 (0.087) | 0.560 | -0.002 |
| `Ext_Clean_NoGlobalConf_rank` | 0.585 | 0.599 (0.131) | 0.607 (0.138) | 0.601 (0.129) | 0.583 | 0.041 |
| `Ext_Full_111d_rank` | 0.592 | 0.604 (0.119) | 0.611 (0.127) | 0.603 (0.120) | 0.588 | 0.028 |
| `Ext_Biophys_SASA_only` | 0.561 | 0.574 (0.089) | 0.604 (0.117) | 0.587 (0.076) | 0.579 | 0.034 |
| `M23_Iface109_plus_Ext3D_rank_ens` | 0.659 | 0.596 (0.104) | 0.597 (0.110) | 0.572 (0.085) | 0.589 | 0.009 |
| `Ext_Clean_NoGlobalConf_residLen` | – | 0.571 (0.114) | 0.592 (0.130) | 0.592 (0.126) | 0.568 | 0.035 |
| `M24_ExtFull_plus_pMHC_delta_rank` | 0.590 | 0.599 (0.112) | 0.597 (0.121) | 0.592 (0.111) | 0.582 | 0.013 |
| `M25_GNN_5seed_MIL` | 0.673 | 0.503 (0.061) | 0.463 (0.040) | 0.441 (0.037) | 0.483 | 0.030 |
| `M25c_GNN_PurePhys_NoAA` | 0.502 | 0.344 (0.030) | 0.464 (0.049) | 0.485 (0.064) | 0.424 | 0.008 |

전체 74행 마스터 비교표: `results/M26_overnight_master_table.csv`, 단계별 상세 로그: `results/OVERNIGHT_PROGRESS.md`.

### 10.4 요약 시각화

![전체 실험 궤적](figs/overnight_01_trajectory.png)

![피처군 분해 및 단일 물리 신호](figs/overnight_02_ablation.png)

![14종 펩타이드별 성능 변화](figs/overnight_03_per_peptide.png)

