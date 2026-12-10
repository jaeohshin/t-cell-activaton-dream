# 이어가기용 요약 — CASP-DREAM TAP Challenge 탐색

작성 2026-12-10. 새 세션 첫 프롬프트에 이 파일을 읽히면 그대로 이어갈 수 있다.
작업 디렉터리 `/data/work/dream`, git 저장소 아님. GPU: RTX 4090 1장.

---

## 1. 대회가 무엇인가

**CASP-DREAM TAP Challenge** (TCR-pMHC Activation Prediction).

- **입력**: 아미노산 서열 4개 — TCR α의 CDR3, TCR β의 CDR3, peptide, HLA.
- **출력**: 0~1 사이 활성화 점수 하나.
- **채점**: AUROC (peptide별로 매긴 뒤 평균 = macro). IMMREP 계열은 AUC₀.₁도 같이 본다.
- **핵심 난점**: 테스트 peptide는 학습 peptide에서 **edit distance ≥ 4** 떨어져 있다.
  즉 암기가 통하지 않는다. 그리고 묻는 것은 "붙느냐"가 아니라 **"반응하느냐"**다.
- 공식 데이터는 **Synapse 인증**이 필요해 이 환경에서 받지 못했다(그 MCP 서버는 미인증 상태).
  아직 안 한 일: 공식 데이터 확보, 제출 형식·팀 규정 확인.

**현실적 성능 기준선** (이 숫자들이 모든 판단의 축이다):

| | macro AUROC |
|---|---|
| 무작위 | 0.50 |
| 우리가 재현한 공개 모델들 (unseen peptide) | ~0.53 |
| 공개 보고 중 최고 (enFoldX) | ~0.66 |
| IMMREP25 1위 (macro AUC₀.₁) | 0.60 |

---

## 2. 우리가 한 일 — 전체 구조

공식 데이터가 없으니 **동일한 성격의 벤치마크를 직접 만들고, 모델 14계열을 다 돌려서
"참가할 가치가 있는가"를 숫자로 답했다.**

### 2.1 벤치마크 (`data/processed/tap_benchmark.csv`)

VDJdb 2026-11-06 릴리스 기반.

| 항목 | 값 |
|---|---|
| 전체 | 577,795행 (train 443,837 / test 133,958) |
| paired α/β | 100% |
| HLA | 21종, NetMHCpan 34-residue pseudosequence로 표현 (직접 생성, HLA-A\*02:01 공개값과 일치 확인) |
| train peptide | 183종 |
| **test peptide** | **14종, 모든 train peptide로부터 edit distance ≥ 4** |
| 음성 | within-HLA 135,013 · across-HLA 293,517 (음성은 만들어야 한다) |

채점 지표 3개를 항상 같이 본다: `seen_macro_auroc`(암기 확인), **`macro_auroc`**(대회가 묻는 것),
`shortcut_gap`(TCR 없이 HLA만으로 맞히는 우회로를 얼마나 쓰는지).

### 2.2 모델 14계열 (전부 직접 학습/실행, `src/m*.py`)

| ID | 무엇 | unseen macro AUROC |
|---|---|---|
| M1 | peptide+HLA only (TCR 제거, shortcut 대조군) | 0.500 |
| M2 | k-mer/Atchley + LightGBM (표준 서열 ML) | 0.563 |
| M3 | ESM-2 650M frozen + interaction MLP | 0.504 |
| M4 | ESM-2 35M fine-tuned cross-encoder | 0.498 |
| M5a | TULIP-TCR 배포 가중치 zero-shot | 0.633 ⚠️ **누수** (테스트 epitope가 학습에 포함) |
| M5b | TULIP 구조를 우리 split에서 정직하게 재학습 | 0.505 |
| M6 | 학습 없는 최근접 서열 검색 | **0.448 — 무작위보다 나쁘다** |
| M7 | two-tower contrastive (InfoNCE) | 0.501 |
| M8 | interaction-map CNN | 0.527 |
| M9 | 음성 설계 4종 (all/within/across/balanced) | 0.514 / **0.573** / 0.520 / 0.516 |
| M10 | NetTCR-2.2 스타일 CNN (자체 구현) | 0.533 |
| M11a/b | Boltz-2 예측 pMHC 구조 피처 | 0.540 / 0.500 |
| M12/M12b | 실험구조 접촉 포텐셜 (TCRen식, 학습 0 파라미터) | 0.525 / **0.544** |
| M14 | **공식 NetTCR-2.2 코드**로 우리 split 재학습 | 0.527 (공식 val 0.9953) |
| M14r | 저자 배포 NetTCR 가중치 20개 평균 | 0.756 ⚠️ 누수 (테스트 14종 중 13종이 저자 train peptide와 d≤1) |
| M16r | 저자 배포 ERGO-II (vdjdb / mcpas) | 0.753 / 0.620 ⚠️ 같은 누수 |

전부 **seen peptide에서는 0.93~0.95**를 낸다. unseen에서 0.45~0.57로 무너진다.
IMMREP22/23이 보고한 붕괴가 공개 데이터만으로 재현된다.

### 2.3 발견한 함정 다섯 개 (REPORT 5장·6장)

1. **지표의 함정** — 전체(pooled) AUROC는 아무것도 모르는 모델에 후하다. macro로 봐야 한다.
2. **음성 설계의 함정** — across-HLA 음성은 TCR을 보지 않고 맞힐 수 있다 (M1이 증거).
3. 음성 설계를 고쳐도 붕괴는 남는다 (M9).
4. **후처리 정규화의 함정** — 점수가 오르지만 그건 누수다.
5. **(우리가 새로 발견)** 고카디널리티 구조 피처가 peptide 해시로 전용된다 — M11이 앵커·bulge를
   정확히 복원했는데도 hard negative 성능이 M2보다 **떨어졌다**. TCR이 식에 없으면
   구조는 peptide 서열의 비싼 재표현에 그친다.
6. **배포 가중치는 반드시 누수 감사를 해야 한다** — M14r/M16r의 0.75는 일반화 수치가 아니다.
   `results/SPLIT_edit_distance_audit.csv`에 감사 결과가 있고, 지표는
   `macro_auroc_d0 / _d1 / _d2plus`로 나눠 읽는다.

### 2.4 결론 (현재까지)

**참가 권고: 조건부 찬성.**

- 서열 기반 지도학습 방향은 **사실상 배제됐다.** 6계열이 전부 같은 0.5 벽에 걸렸다.
- **구조 방향은 추천이 아니라 확인된 결과다.** M12(학습 파라미터 0개)가 hard negative에서
  0.585, shortcut gap +0.009 — 누수 없는 모델 중 유일하게 HLA 우회로 없이 0.5를 유의하게 넘었다.
  같은 조건에서 학습된 서열 모델은 전부 0.35~0.46, 즉 무작위 아래다.
- 단 **쓰는 방식이 중요하다**: pMHC만 예측해 피처로 얹으면(M11) 안 된다.
  **복합체 수준에서 상호작용을 다뤄야 한다.**
- 구조를 쓴 IMMREP25 상위권도 0.60이다. 구조는 해법이 아니라 유일하게 작동이 확인된 방향이다.
- 자산 적합성: Boltz-2가 pMHC 1개당 3초(213종 11분). 대회 규모(peptide 700 × HLA 40)도 하루면 된다.

### 2.5 생물학 배경 — 현재 합의된 메커니즘 (별도 문서)

"붙는 것과 반응하는 것은 다르다"가 왜인지를 다섯 단계로 정리했다
(`results/TCELL_ACTIVATION.md`). 역사 리뷰가 아니라 **현재 가장 잘 받아들여지는 그림만**:

1. 약하게 붙는다 (친화도 자체는 낮다)
2. 간격이 좁아져 CD45가 물리적으로 배제된다 (size exclusion)
3. pN 수준의 힘이 걸리고 catch bond로 수명이 **늘어난다**
4. TCR이 closed → open으로 **형태 전환**한다 (2025년 인과 증거)
5. ITAM 인산화 + 하류 증폭 → 디지털 on/off

→ **판정 기준은 "얼마나 세게 붙나"가 아니다.** 그래서 도킹 점수·친화도 예측에는 원리적 상한이
있고, 활성화 정보는 구조 하나가 아니라 **형태 사이의 차이**(앙상블 표준편차)에 있다.
이것이 M13a(단일 구조) vs M13b(앙상블) 설계의 근거다.
공개 데이터에는 2~4단계 정보가 들어 있지 않다 — 이것이 0.5 벽의 물리적 이유다.

---

## 3. 지금 돌아가는 것 (2026-12-10 기준)

**아직 끝나지 않았다.** `runs/finish_all.sh` (PID 436557, 세션에서 분리됨, PPID 1)

1. Boltz-2로 **TCRαβ-pMHC 복합체 741개** 접는 중 — 2026-12-10 02:4x에 457/741, **남은 시간 약 1시간 40분**
2. 끝나면 자동으로: `m13b_enfoldx_features.py` (enFoldX 106 피처 재현) → `m13c_enfoldx_model.py`
   (M13a 단일구조 / M13b 앙상블 / M13c + 기존 모델 전체를 동일 316행에서 재채점)
   → `m15_tcren_official.py` (공식 TCRen 포텐셜) → `m16_ergo2.py` (ERGO-II 우리 split 재학습)
   → `aggregate.py` → `make_report.py`
3. 성질: **멱등적**(산출물 있으면 건너뜀), `flock` 단일 실행, 한 단계 실패해도 계속.

확인:
```bash
cat /data/work/dream/runs/finish_all.state
tail -c 300 /data/work/dream/runs/boltz_cplx.log | tr '\r' '\n' | tail -1
pgrep -af finish_all.sh
```
죽었으면:
```bash
setsid nohup /data/work/dream/runs/finish_all.sh \
  > /data/work/dream/runs/finish_all.log 2>&1 < /dev/null &
```

`runs/notify_done.sh`가 종료를 감시하다 `runs/DONE_SUMMARY.md`를 쓰고 데스크톱 알림을 띄운다.

---

## 4. 남은 일 (우선순위 순)

1. **파이프라인 종료 확인** → `results/SUMMARY.csv`, `results/REPORT.md` 자동 갱신됨
   (REPORT 7.5장은 `results/*.json`을 읽으므로 자동으로 채워진다).
2. **덱 갱신** — M13/M15/M16 숫자를 `project/slides/struct.html`(구조·앙상블),
   `project/slides/sota.html`(TCRen/ERGO-II), `project/slides/table.html`(결과표)에 반영.
   아티팩트 발행은 **VS Code의 Claude 세션에서만** 가능하다 (헤드리스 `claude -p`에는
   artifacts MCP 서버가 없다).
3. **구글 슬라이드 변환** — 사용자가 요청했고 "가능하다"고 답해둔 상태. 두 경로:
   (a) 덱 페이지의 Share → Export 메뉴에 PowerPoint/Google Slides 항목이 있으면 그게 최선(레이아웃 보존),
   (b) 없으면 `.pptx`를 다시 만들어 Drive `create_file`로 업로드 → 자동 변환.
   python-pptx는 **설치돼 있지 않다**; `uv run --with python-pptx`로 쓰면 된다 (`uv`는 있음).
   (b)는 텍스트·표·도형은 살지만 CSS 스타일과 100% 일치하지 않는다는 점을 이미 알려뒀다.
4. **미결 질문 하나**: 우리 VDJdb 벤치마크 자체의 한계 — "결합 ≠ 활성화" 라벨 문제 —
   를 REPORT.md와 덱에 한계로 명시할지 사용자에게 아직 확인받지 못했다.
5. 그 다음 과학적 단계: 공식 데이터 확보(Synapse) → 복합체 수준 모델 →
   M12를 학습 모델의 사전확률로 → catch/slip bond를 겨냥한 앙상블 피처.

---

## 5. 산출물과 ID

| 무엇 | 어디 |
|---|---|
| 전체 보고서 | `results/REPORT.md` (9장 + 7.5장) |
| 모델 지표 | `results/SUMMARY.csv`, `results/M*_metrics.json` |
| 누수 감사 | `results/SPLIT_edit_distance_audit.csv` |
| 생물학 배경 문서 | `results/TCELL_ACTIVATION.md` (13.6 KB) |
| 그 문서의 그림 생성기 | `src/make_tcell_figs.py` (의존성 없는 수제 SVG, 전역 폰트 스케일 `FS`/`LHS`) |
| 그 문서의 웹 페이지 빌드 | `results/page/build.py` + `index.tpl.html` (marked.js 렌더) |
| 그 문서의 구글 Doc 변환 | `results/page/to_gdoc_html.py` (PNG를 base64 data-URI로 삽입) |
| 덱 소스 (로컬, **구버전**) | `deck/project/` — 발행본에 있는 `mech.html`이 없다. 편집 전 아티팩트에서 다시 읽어라 |

**라이브 ID** (발행 시 `base_version`으로 쓸 것, 반드시 먼저 `get_artifact`로 재확인):

- 배경 문서 아티팩트: slug `298140a7-655e-41bf-bad0-d84f2dc67337`,
  버전 `1796835710-2758`, https://claude.ai/artifact/68GBEpfNDC8jURyuGkmbeW
- 덱 아티팩트 (21장): slug `7742e5bb-a574-46e1-9902-550dfb2273c7`,
  버전 `1796836053-0d81`, https://claude.ai/artifact/FjAH8S4zxcBt6Y7TDvaXK4
  슬라이드 순서: cover, tcell, present, task, hard1, hard2, **mech**, bench, negatives,
  split, ideas, headline, table, trapsa, trapsb, struct, sota, lessons, nature, verdict, next
- 구글 Doc: `1IlXXkvwNUTKJ_gwaR-CSLgiDXqTQztKzNibhjXob2lg`
  (Drive는 Doc 내용을 덮어쓸 수 없어 개정마다 **새 파일 + 이전 것 휴지통**. 지금 것이 6번째)

---

## 6. 알고 있어야 할 환경 사항

- 인터프리터: `/data/work/chemeleon-admet/env/bin/python` — torch 2.15.0+cu132, TF 2.22.0,
  lightgbm, sklearn, pandas 사용 가능. `markdown` 3.11.4도 여기에만 있다.
  `/usr/bin/python3`에는 `markdown`도 `pptx`도 없다.
- **이 env는 이 프로젝트 전용이 아닌데 내가 건드렸다**: NumPy가 1.x → **2.4.6**으로 올라갔고
  되돌리지 않았다(되돌리는 쪽이 더 위험). TensorFlow는 2.22.0으로 복구 완료.
  부작용 하나를 이미 고쳤다 — NumPy 2.0에서 `np.trapz`가 제거되어 `common.auc01()`이
  조용히 nan을 반환하고 있었다 (`np.trapezoid` 폴백으로 수정, M14 재채점).
  **2026-12-09 23:42 이전 결과는 구 NumPy로 돌았으므로 유효하다.**
- Playwright 없음. 슬라이드 미리보기는 로컬 google-chrome을
  `--disable-javascript --host-resolver-rules="MAP * ^NOTFOUND"`로 오프라인 렌더해서 확인했다
  (웹폰트가 안 떠서 줄바꿈이 조금 다를 수 있음).
- `uv`는 `/home/jaeohshin/.local/bin/uv`에 있다.

## 7. 지켜온 규율 (계속 지킬 것)

- 논문 원본 그림은 **링크만**, 재배포 안 함 (CC-BY 확인 안 된 Nature 계열 2편). 문서의 모든
  그림은 직접 그린 것.
- PubMed MCP 사용 시 출처 표기 + 반환된 DOI를 링크로 (출처 절에서 이행 중).
- 페이월 우회 안 함. 라이선스가 모호하면 "재배포 금지"로 취급.
- 사용자 이메일은 비공개 — 외부 서비스에 보내지 않는다.
- 문서 톤: **새 용어를 늘리지 않는다.** 목적은 분야 정복이 아니라 **대회 참가에 필요한 최소 지식**.
  배경 문서는 "두 쪽으로 끝내는 핵심" + 뒤쪽 상세로 구성돼 있고, 역사 리뷰는 넣지 않는다.
