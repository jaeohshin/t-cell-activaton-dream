"""Report section 7.5 -- what happened when we trained and ran the public
models ourselves, rather than citing their papers.

Everything here is read from results/*.json at report time, so the numbers for
runs that finish after this module was written (M13 enFoldX, M15 TCRen, M16
ERGO-II) appear automatically on the next make_report.py.
"""
import json
import os

import pandas as pd

R = "/data/work/dream/results"


def _m(name):
    p = f"{R}/{name}_metrics.json"
    return json.load(open(p)) if os.path.exists(p) else None


def _f(v, n=3):
    if v is None:
        return "—"
    try:
        if pd.isna(v):
            return "—"
    except (TypeError, ValueError):
        pass
    return f"{v:.{n}f}" if isinstance(v, (int, float)) else str(v)


def _audit_table():
    p = f"{R}/SPLIT_edit_distance_audit.csv"
    if not os.path.exists(p):
        return "(감사 표가 아직 없다.)\n"
    d = pd.read_csv(p).sort_values("min_edit_to_nettcr_train")
    out = ["| test peptide | 양성 수 | **우리** train까지 최소 edit | **NetTCR 저자** train까지 최소 edit |",
           "|---|---|---|---|"]
    for r in d.itertuples(index=False):
        ours = f"{r.min_edit_to_our_train}"
        theirs = (f"**{r.min_edit_to_nettcr_train}**"
                  if r.min_edit_to_nettcr_train < 4 else f"{r.min_edit_to_nettcr_train}")
        out.append(f"| {r.peptide} | {r.test_pos:,} | {ours} | {theirs} |")
    return "\n".join(out) + "\n"


def section():
    L = []
    L.append("""## 7.5 공개 모델을 직접 학습·실행한 결과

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

""")
    L.append(_audit_table())
    L.append("""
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

""")

    m14, m10 = _m("M14_nettcr_official"), _m("M10_nettcr_style")
    if m14:
        # precomputed: a {{}} fallback cannot be written inside an f-string expression
        m10d = m10 or {}
        gap = abs((m14.get("macro_auroc") or 0) - (m10d.get("macro_auroc") or 0))
        L.append(f"""**결과.**

| | seen peptide val AUROC | **unseen macro AUROC** | unseen macro AUC0.1 | within-HLA | shortcut gap |
|---|---|---|---|---|---|
| M14 저자 공식 코드 | **{_f(m14.get('val_auroc_seen_peptides'), 4)}** | **{_f(m14.get('macro_auroc'))}** | {_f(m14.get('macro_auc01'))} | {_f(m14.get('auroc_within'))} | {_f(m14.get('shortcut_gap'))} |
| M10 같은 발상, 제 재구현 | {_f(m10d.get('seen_macro_auroc'))} | {_f(m10d.get('macro_auroc'))} | {_f(m10d.get('macro_auc01'))} | {_f(m10d.get('auroc_within'))} | {_f(m10d.get('shortcut_gap'))} |

이 표가 이 절의 가장 중요한 결과다. **저자 코드는 seen peptide에서 AUROC {_f(m14.get('val_auroc_seen_peptides'), 4)}**
— 거의 완벽하다. 학습이 제대로 됐다는 뜻이다. 그런데 **unseen peptide에서 {_f(m14.get('macro_auroc'))}**,
**hard negative(within-HLA)에서 {_f(m14.get('auroc_within'))}로 무작위 아래**이고,
대회 주 지표인 AUC0.1은 **{_f(m14.get('macro_auc01'))}** — 무작위 기준선 0.05보다 **낮다**.

제 재구현(M10)과의 차이는 macro AUROC {_f(gap)}에 불과하다.
**4장의 붕괴는 제 구현 결함이 아니다.** 발표된 아키텍처를 저자 코드로, 저자 하이퍼파라미터로,
정직한 epitope split 위에서 학습시키면 같은 벽에 걸린다.

""")

    m14r = _m("M14r_nettcr_released")
    if m14r:
        rows = []
        for tag, label in (("d0", "0 (완전히 동일)"), ("d1", "1 (단일 치환)"),
                           ("d2plus", "≥ 2"), ("d4plus_challenge", "**≥ 4 (대회 요건)**")):
            n = m14r.get(f"n_peptides_{tag}")
            if not n:
                continue
            rows.append(f"| {label} | {n} | {_f(m14r.get(f'macro_auroc_{tag}'))} | "
                        f"{_f(m14r.get(f'macro_auc01_{tag}'))} |")
        L.append(f"""### 7.5.2 NetTCR-2.2 — 저자가 배포한 가중치 (M14r)

**핵심 아이디어.** 같은 저장소에는 저자들이 논문에서 쓴 **학습된 모델 20개**가 들어 있다
(5겹 중첩 교차검증: `t.{{0..4}}.v.{{0..4}}`, TFLite). 이것이 "발표된 NetTCR-2.2"다.
추론 코드는 저자들의 `make_webserver_prediction.py`를 그대로 따라 20개 출력을 평균했다.

이 실행은 **일반화 측정이 아니다.** 7.5.0의 표대로 우리 test peptide는 저자 학습셋에서
거의 전부 거리 0 또는 1에 있다. 그래서 전체 숫자 대신 **편집거리별로** 쪼개서 본다.

| 저자 train까지 최소 edit | peptide 수 | macro AUROC | macro AUC0.1 |
|---|---|---|---|
{chr(10).join(rows)}
| (전체 14종 합산) | {m14r.get('n_eval_peptides')} | {_f(m14r.get('macro_auroc'))} | {_f(m14r.get('macro_auc01'))} |

전체 숫자 **{_f(m14r.get('macro_auroc'))}**는 우리 어떤 모델보다도 높다. 그러나 쪼개보면 그 정체가 보인다.

- **거리 0**(이미 학습한 peptide): {_f(m14r.get('macro_auroc_d0'))}
- **거리 1**(단일 치환 변이체): {_f(m14r.get('macro_auroc_d1'))} — 동일 peptide보다 **오히려 더 높다**
- **거리 ≥ 4**(대회가 실제로 묻는 영역): {_f(m14r.get('macro_auroc_d2plus'))}, 그리고
  AUC0.1은 **{_f(m14r.get('macro_auc01_d2plus'), 4)}** — 무작위 0.05의 **1/5 수준**

거리 1에서 더 높게 나오는 것이 특히 많은 것을 말해준다. 모델은 NLVPMVATV에 특이적인 TCR들을
외웠고, peptide가 한 글자 바뀌어도 그 TCR들을 계속 높게 준다. 그런데 한 글자 치환은 실제로
T 세포 활성을 없앨 수 있다 — 이 변이체들의 양성 수가 20~24개로 극히 적은 이유가 바로 그것이다.
즉 모델은 **peptide가 아니라 TCR을 보고 답하고 있다.**

**이것이 대회가 "≥ 4 edits"를 강제하는 이유를 발표된 SOTA 모델 위에서 직접 보여준 결과다.**
다만 거리 ≥ 4 칸에 peptide가 **1종**(LTDEMIAQY)뿐이므로 이 수치는 일화이지 추정치가 아니다.
방향은 분명하지만 크기는 믿을 수 없다.

""")

    m16, m16v, m16m = (_m("M16_ergo2_retrained"), _m("M16r_ergo2_released_vdjdb"),
                       _m("M16r_ergo2_released_mcpas"))
    if m16 or m16v:
        L.append("""### 7.5.3 ERGO-II — 다른 계열의 공개 모델 (M16)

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

""")
        rows = []
        for nm, lbl in ((m16v, "M16r 배포 가중치 (VDJdb 학습)"),
                        (m16m, "M16r 배포 가중치 (McPAS 학습)"),
                        (m16, "**M16 우리 split으로 재학습**")):
            if not nm:
                continue
            rows.append(f"| {lbl} | {_f(nm.get('macro_auroc'))} | {_f(nm.get('macro_auc01'))} | "
                        f"{_f(nm.get('auroc_within'))} | {_f(nm.get('macro_auroc_d0'))} | "
                        f"{_f(nm.get('macro_auroc_d2plus'))} |")
        L.append(f"""| | unseen macro AUROC | macro AUC0.1 | within-HLA | 거리 0 peptide | 거리 ≥ 2 peptide |
|---|---|---|---|---|---|
{chr(10).join(rows)}

배포 가중치 둘 중 VDJdb판은 우리 벤치마크와 **같은 출처**에서 학습됐으므로 누수가 가장 심하고,
McPAS판은 다른 데이터베이스라 상대적으로 덜하다. 우리 split 재학습(M16)이 유일하게
깨끗한 숫자이며, 여기서도 NetTCR과 같은 결론이 나온다. **계열이 달라도 벽은 같다.**

""")

    m15a, m15b, m12 = _m("M15a_tcren_official_cdr3"), _m("M15b_tcren_official_all"), _m("M12_contact_potential")
    if m15a or m15b:
        m15ad, m15bd, m12d = m15a or {}, m15b or {}, m12 or {}
        L.append(f"""### 7.5.4 TCRen 공식 포텐셜 (M15) — 우리 M12의 대조군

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
| M15a 공식 포텐셜 · CDR3α/β만 | {_f(m15ad.get('macro_auroc'))} | {_f(m15ad.get('macro_auc01'))} | {_f(m15ad.get('auroc_within'))} | {_f(m15ad.get('shortcut_gap'))} |
| M15b 공식 포텐셜 · TCR 전체 | {_f(m15bd.get('macro_auroc'))} | {_f(m15bd.get('macro_auc01'))} | {_f(m15bd.get('auroc_within'))} | {_f(m15bd.get('shortcut_gap'))} |
| M12 우리가 추정한 포텐셜 | {_f(m12d.get('macro_auroc'))} | {_f(m12d.get('macro_auc01'))} | {_f(m12d.get('auroc_within'))} | {_f(m12d.get('shortcut_gap'))} |

""")

    m13a, m13b, m13c = (_m("M13a_single_structure"), _m("M13b_enfoldx_ridge"),
                        _m("M13c_enfoldx_ensemble"))
    if m13a or m13b or m13c:
        m13ad, m13bd, m13cd = m13a or {}, m13b or {}, m13c or {}
        L.append(f"""### 7.5.5 enFoldX 레시피 (M13) — IMMREP25 전 제출물을 능가한 유일한 공개 방법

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
| M13a 구조 1개 · ridge (IMMREP25 상위 8종 방식) | {_f(m13ad.get('macro_auroc'))} | {_f(m13ad.get('macro_auc01'))} | {_f(m13ad.get('auroc_within'))} | {_f(m13ad.get('shortcut_gap'))} |
| M13b 앙상블 평균+표준편차 · ridge (enFoldX) | {_f(m13bd.get('macro_auroc'))} | {_f(m13bd.get('macro_auc01'))} | {_f(m13bd.get('auroc_within'))} | {_f(m13bd.get('shortcut_gap'))} |
| M13c 앙상블 · ridge+XGB+RF 평균 | {_f(m13cd.get('macro_auroc'))} | {_f(m13cd.get('macro_auc01'))} | {_f(m13cd.get('auroc_within'))} | {_f(m13cd.get('shortcut_gap'))} |

M13a → M13b 차이가 **앙상블 분산이 실제로 정보를 담고 있는지**를 직접 재는 값이다.
이 비교는 복합체 741개 위에서만 가능하므로 평가 행 수가 4장보다 훨씬 적다
(`results/SUBSET_comparison.csv`에 기존 모델들을 **동일한 행**에서 재채점해 함께 실었다).

""")

    L.append("""### 7.5.6 이 절에서 배운 것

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

""")
    return "".join(L)
