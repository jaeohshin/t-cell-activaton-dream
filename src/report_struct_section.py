"""Section 4 of REPORT.md -- the structure-based models. Imported by make_report."""


def section(df, fmt):
    g = {r.model: r for _, r in df.iterrows()}

    def v(m, k):
        return g[m][k] if m in g else float("nan")

    L = ["## 6. 구조 기반 모델 — 직접 해본 결과\n"]
    L.append("""5장까지의 결론은 "서열만으로는 안 된다"였다. 그래서 구조를 두 방향으로 직접 시도했다.
하나는 **구조를 예측해서 쓰는 쪽**(M11), 하나는 **이미 있는 실험 구조에서 통계를 뽑아 쓰는 쪽**(M12)이다.
두 방향의 결과가 정반대였고, 그 대비가 이 보고서에서 가장 쓸모 있는 정보다.
""")

    L.append("""### 6.1 M11 — 예측 구조를 피처로 쓰면 어떻게 되는가

구성은 3장에 적었다(213종 co-folding 11분 29초, complex pLDDT 0.98 · ipTM 0.97,
SASA/bulge/updot/rim 94피처, LightGBM·규약은 M2와 동일). 여기서는 결과만 본다.

**먼저 확인할 것은 구조가 옳은가다.** KRAS G12D neoantigen VVVGADGVGK / HLA-A\\*11:01에서:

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
""")

    if "M11a_struct_plus" in g:
        L.append("""그 다음이 본 질문이다. 같은 LightGBM, 같은 CDR3/V-J 피처, 같은 early stopping 규약에
구조 피처만 더하거나 바꿔 끼운 A/B 비교다.
""")
        rows = [("M2_kmer_lgbm", "M2 · 서열만 (기준선)"),
                ("M11a_struct_plus", "M11a · 서열 + 구조 피처"),
                ("M11b_struct_only", "M11b · 구조만 (peptide 문자 제거)")]
        L.append("| 모델 | seen macro | **unseen macro** | within-HLA | across-HLA | shortcut gap |")
        L.append("|---|---|---|---|---|---|")
        for m, nm in rows:
            if m not in g:
                continue
            L.append(f"| {nm} | {fmt(v(m,'seen_macro_auroc'))} | **{fmt(v(m,'macro_auroc'))}** | "
                     f"{fmt(v(m,'auroc_within'))} | {fmt(v(m,'auroc_across'))} | {fmt(v(m,'shortcut_gap'))} |")
        d = v("M11a_struct_plus", "macro_auroc") - v("M2_kmer_lgbm", "macro_auroc")
        dw = v("M11a_struct_plus", "auroc_within") - v("M2_kmer_lgbm", "auroc_within")
        L.append(f"""
결과는 음성이다. unseen macro AUROC가 {fmt(v('M2_kmer_lgbm','macro_auroc'))} → {fmt(v('M11a_struct_plus','macro_auroc'))}
({d:+.3f}), hard negative에서는 {fmt(v('M2_kmer_lgbm','auroc_within'))} → {fmt(v('M11a_struct_plus','auroc_within'))}
({dw:+.3f})로 **오히려 나빠졌다.** M11a/M11b의 within-HLA 0.371 / 0.326은 이 연구의 18개 항목 중 최하위다.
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
""")

    L.append("""### 6.2 M12 — 학습 없이 구조 통계만으로 채점하면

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
""")

    if "M12_contact_potential" in g:
        L.append("| 모델 | **unseen macro** | macro AUC0.1 | within-HLA | across-HLA | shortcut gap |")
        L.append("|---|---|---|---|---|---|")
        for m, nm in [("M12_contact_potential", "M12 · CDR3β만"),
                      ("M12b_contact_potential_paired", "M12b · α+β (0.65/0.35)")]:
            if m not in g:
                continue
            L.append(f"| {nm} | **{fmt(v(m,'macro_auroc'))}** | {fmt(v(m,'macro_auc01'))} | "
                     f"{fmt(v(m,'auroc_within'))} | {fmt(v(m,'auroc_across'))} | {fmt(v(m,'shortcut_gap'))} |")
        L.append("""
macro AUROC 0.53~0.54는 숫자만 보면 대단하지 않다. 구현 중간 단계(α/β 접촉 지도를 합쳐 쓴 버전)에서는
0.569가 나왔고, 테스트 epitope가 14종뿐이므로 **0.52~0.57을 정직한 불확실성 폭으로 봐야 한다.**
숫자 고르기를 하지 않기 위해 원칙적으로 옳은 버전(사슬별 분리 지도)을 본표로 싣는다.

**그런데 중요한 것은 macro 값이 아니다.**
""")

    L.append("""### 6.3 핵심 — hard negative에서는 학습한 모델이 전부 무작위 아래다

모든 모델을 **within-HLA AUROC**(같은 HLA 안에서 만든 hard negative, HLA 우회로가 막힌 조건)로
정렬하면 이 연구에서 가장 중요한 표가 나온다.
""")
    sub = df.sort_values("auroc_within", ascending=False)
    L.append("| 모델 | within-HLA (hard) | across-HLA (easy) | shortcut gap | unseen macro |")
    L.append("|---|---|---|---|---|")
    for _, r in sub.iterrows():
        tag = ""
        if r.model.startswith("M5a"):
            tag = " ⚠️누수"
        elif r.model.startswith("M12"):
            tag = " ★구조"
        L.append(f"| {r.model}{tag} | **{fmt(r.auroc_within)}** | {fmt(r.auroc_across)} | "
                 f"{fmt(r.shortcut_gap)} | {fmt(r.macro_auroc)} |")

    L.append("""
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
""")
    return "\n".join(L)
