# CASP-DREAM TAP 모델 개선 로드맵

작성일: 2026-12-11 (M29b 누수 제거 수정 및 3번 과제 `M30` 완료 반영)  
기준선: 1단계 순수 계면 모델 `Ext_Clean_NoGlobalConf_rank` (103d) — `8-Cluster AUROC 0.607 (AUC₀.₁ 0.138)`, `6-Far AUROC 0.601 (AUC₀.₁ 0.129)`, `within-HLA 0.583`, `shortcut_gap +0.041`

---

## 개선 과제 5가지

| 번호 | 과제명 | 핵심 아이디어 | 기대 효과 | 진행 상태 |
| :---: | :--- | :--- | :--- | :---: |
| **1** | **정밀 물리 계면 에너지 분해** | 기존 25,000개 PDB에서 연속형 $\text{vdW}$(인력/충돌 분리), 차폐 정전기(Coulomb+Debye), 각도 의존 수소결합, Lazaridis–Karplus 용매화 에너지($E_{\text{solv}}$), 패킹 밀도 및 매몰 미충족 극성 원자 추출 | `ΔSASA+접촉화학(44d)`의 물리적 해상도를 연속 자유에너지 항으로 확장 | **완료 (`M27`/`M29b`)** |
| **2** | **전단력(Shear-Force) 캐치 본드 저항성 시뮬레이션** | MHC 홈을 고정하고 펩타이드 `N→C` 전단 방향으로 점진적 인장력을 가하는 탄성/파단 시뮬레이션을 25,000개 구조 전체(5-seed)에 GPU 배치 실행해 파단력·접촉 생존율·수직 박리비 추출 | 정적 평형 구조에서는 보이지 않는 기계적 캐치/슬립 본드 분별력 확보 | **완료 (`M28`/`M29b`)** |
| **3** | **`shortcut_gap` 억제 & 펩타이드 내 차분 학습** | 학습 시 `across-HLA` 음성을 제거해 `(양성 − within-HLA 음성)` 차분 학습을 수행하고, train-only `within-HLA` 기준으로 핵심 ~30d 물리 불변량 압축 | `8-Cluster/6-Far` 상승과 동시에 `shortcut_gap` 억제 | **완료 (`M30`)** |
| **4** | **다중 구조생성기 교차 앙상블 & 단독 `TCR(A+B)` 폴딩** | 상위 후보에 `Chai-1`/`AlphaFold3` 교차 RMSD 검증 및 단독 TCR 폴딩으로 `CDR3` 사전정렬/유도적합 비용 측정 | `NLV*`·`KLGGALQAK` 등 포즈 오차 병목 구간 개선 | 추후 |
| **5** | **활성화 어세이 데이터 & 비-A\*02 다양성 확장** | IEDB 기능적 활성화 어세이·공식 Synapse 데이터 통합 및 비-A\*02 HLA 중심 추가 5k 폴딩 | 학습 에피토프 자유도(~90–180종) 병목 완화 | 추후 |

---

## 실행 결과 기록 (1·2·3번)

### [1·2번] 정밀 물리 에너지 (`M27`) + GPU 전단력 캐치본드 (`M28`, 누수 배제 `M29b` 재검증)
- **산출물:** `data/processed/physics_energy_5k.csv` (`5,000 × 65`열, 141.0s), `data/processed/shear_catchbond_5k.csv` (`5,000 × 61`열, RTX 4090에서 25,000×3방향 693.8s), `results/M29_roadmap12_summary.csv`, `results/M29b_compact_check.csv`.
- **감사 및 수정:** 초기 압축 테스트는 테스트셋 상위 변수를 참고한 문제가 있어 [`src/m29b_compact_check.py`](../src/m29b_compact_check.py)를 **오직 학습셋(및 각 CV fold 내부) `within-HLA` AUROC만으로 선별**하도록 수정했습니다(전단력 피처는 크기 편향을 피하기 위해 5-seed 분산 `std_*`만 사전 원칙으로 허용).
- **누수 0% 기준 결과 (`M29b`):**
  - `TrainSel_103d_plus_6Phys_rank` (109d): `8-Cluster 0.609 (AUC₀.₁ 0.132)`, `6-Far 0.602 (0.120)`, `within-HLA 0.585`, `gap +0.028`.
  - `TrainSel_103d_plus_5ShearStd_rank` (108d): `14-Peptide 0.615`, `8-Cluster 0.609`, `within-HLA 0.589`.
  - **`TrainSel_103d_plus_11PhysShearStd_rank` (114d):** **`8-Cluster 0.611 (AUC₀.₁ 0.129)`**, **`14-Peptide 0.611`**, **`within-HLA 0.590`** (길이 잔차 제거 후에도 `8-Cluster 0.607`, `6-Far 0.601`, `within-HLA 0.593`, **`shortcut_gap +0.006`**).

### [3번] `shortcut_gap` 억제 · 펩타이드 내 차분 학습 · 저차원 압축 ([`src/m30_roadmap3_diff_compact.py`](../src/m30_roadmap3_diff_compact.py))
- **산출물:** `results/M30_roadmap3_summary.csv`, `results/M30_roadmap3_per_peptide.csv`, `results/M30_roadmap3_audit.json`.

| 모델 | 피처 수 | CV<br>AUROC | 14-Peptide<br>(`AUC₀.₁`) | **8-Cluster**<br>**(`AUC₀.₁`)** | **6-Far**<br>**(`AUC₀.₁`)** | `within-HLA` | `shortcut_gap` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R3_Base_ExtClean_103d_rank` (기준선) | 103 | 0.585 | 0.599 (0.131) | 0.607 (0.138) | 0.601 (0.129) | 0.583 | +0.041 |
| **`R3_ExtClean_103d_withinOnly_rank`** (`within` 전용 학습+차분) | 103 | **0.594** | **0.610 (0.141)** | **0.610 (0.132)** | **0.605 (0.117)** | **0.590** | **+0.023** |
| `R3_ExtClean_103d_withinOnly_rank_residLen` (길이 제거) | 103 | – | 0.583 (0.116) | 0.599 (0.121) | 0.600 (0.113) | 0.579 | **+0.015** |
| **`R3_Compact30_ExtPhys_hybridDiff`** (train-only 30d 압축) | **30** | 0.552 | 0.573 (0.107) | 0.596 (0.126) | 0.579 (0.079) | 0.572 | **+0.004** |
| `TrainSel_103d_plus_11PhysShearStd_rank` (`M29b` 1+2 압축) | 114 | 0.593 | **0.611** (0.115) | **0.611** (0.129) | 0.597 (0.114) | **0.590** | +0.029 |

**핵심 결론:**
1. 학습셋에서 `across-HLA` 음성을 제거하고 `(양성 − within-HLA 음성)` 차분 랭커를 결합(`R3_ExtClean_103d_withinOnly_rank`)하자 추가 피처 없이도 **CV(`0.585→0.594`), 14p(`0.599→0.610`, `AUC₀.₁ 0.141`), 8-Cluster(`0.607→0.610`), 6-Far(`0.601→0.605`), `within-HLA`(`0.583→0.590`)가 일제히 상승**하고 **`shortcut_gap`은 절반 이하(`+0.041→+0.023`)**로 떨어졌습니다.
2. `Ext + M27 + M28(std)` 전체 풀에서 train-only `within-HLA` 기준으로 **30개만 압축한 `R3_Compact30_ExtPhys_hybridDiff`**는 **`shortcut_gap = +0.004`**로 HLA 지름길을 사실상 완전히 제거하면서도 **`8-Cluster 0.596 (AUC₀.₁ 0.126)`** 및 최고 길이·V유전자 통제 회귀계수(**`+0.484`**)를 기록했습니다.
