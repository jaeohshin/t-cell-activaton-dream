# CASP-DREAM TAP 밤사이 심화 실험 진행 및 결과 기록

시작 시각: 2026-12-11 01:25 KST  
환경: RTX 4090 (24 GB), Ryzen 9 9950X (16 코어), 기존 Boltz-2 5k 4자 복합체 4,996개(25,000개 3D 구조) 기반

---

## 0. 5k 추가 Boltz-2 폴딩 비용 산출 (실측 기준)

| 항목 | 실측 수치 | 비고 |
|---|---|---|
| **API / 외부 과금** | **\$0** | 로컬 RTX 4090에서 Boltz-2 직접 실행 |
| **741개 4자 복합체 실측 시간** | **4시간 17분 1초** (`~20.8초/복합체`) | `runs/boltz_cplx.log`, `r=3, s=200, samples=5` |
| **5,000개 환산 GPU 시간** | **~28.9 GPU-시간** (단일 RTX 4090) | 10장 샤드 병렬 시 ~3시간, `FAST=1`(`r=2, s=100`) 시 ~14–15 GPU-시간 |
| **디스크 사용량** | **36 GB** (`cplx_5k`, `~7.2 MB/복합체`) | 현재 잔여 디스크 `3.7 TB` |

---

## 기준선 (`M21`, 기존 최선)

| 모델 | 14-Peptide<br>AUROC (`AUC₀.₁`) | 8-Cluster<br>AUROC (`AUC₀.₁`) | 6-Far<br>AUROC (`AUC₀.₁`) | `within-HLA` | `shortcut_gap` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Interface_Plus_Pep_108d` (순수 구조) | 0.561 (0.131) | 0.568 (0.120) | 0.545 (0.095) | 0.557 | +0.006 |
| `Interface_Plus_Pep_M12b_109d` (+접촉표) | 0.565 (0.127) | 0.570 (0.115) | 0.545 (0.087) | 0.560 | -0.002 |
| `Interface_Plus_Pep_108d_residLen` (진단용) | 0.562 (0.119) | 0.573 (0.124) | 0.556 (0.108) | 0.570 | -0.006 |

---

## 1단계: 미사용 Boltz-2 출력(PDE·비대칭 ipTM·3D RMSD·$\Delta$SASA·접촉화학) + M19×M21 결합
- **상태:** **완료** ([m22_extra_3d_features.py](file:///data/work/dream/src/m22_extra_3d_features.py), [m23_stage1_eval.py](file:///data/work/dream/src/m23_stage1_eval.py), [m23b_stage1_ablation.py](file:///data/work/dream/src/m23b_stage1_ablation.py))
- **추출 산출물:** `data/processed/extra_3d_features_5k.csv` (`4,996` 복합체 × `111` 피처; 636.6초)

### 1단계 주요 결과 (전체 1,857 테스트 복합체 기준)

| 모델 | 피처 수 | CV<br>AUROC | 14-Peptide<br>AUROC (`AUC₀.₁`) | **8-Cluster**<br>**AUROC (`AUC₀.₁`)** | **6-Far (완전 미지)**<br>**AUROC (`AUC₀.₁`)** | `within-HLA` | `shortcut_gap` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M23_Base_Iface108_ens` (기존 기준선) | 108 | 0.669 | 0.562 (0.121) | 0.569 (0.109) | 0.548 (0.076) | 0.556 | +0.012 |
| `M23_M19_Iface108_rank_ens` (108d+랭킹) | 108 | 0.658 | 0.567 (0.118) | 0.573 (0.106) | 0.552 (0.080) | 0.559 | +0.012 |
| `Ext_Full_111d_rank` (신규 3D+랭킹) | 111 | 0.592 | **0.604** (0.119) | **0.611** (0.127) | **0.603** (0.120) | 0.588 | +0.028 |
| **`Ext_Clean_NoGlobalConf_rank` (전역신뢰도 제외)** | 103 | 0.585 | 0.599 (**0.131**) | **0.607 (0.138)** | **0.601 (0.129)** | 0.583 | +0.041 |
| `Ext_Full_111d_ens` | 111 | 0.604 | 0.598 (0.124) | 0.606 (0.127) | 0.598 (0.118) | 0.584 | +0.029 |
| `Ext_Biophys_SASA_only` ($\Delta$SASA+화학접촉만) | 44 | 0.561 | 0.574 (0.089) | 0.604 (0.117) | 0.587 (0.076) | 0.579 | +0.034 |
| `M23_Iface109_plus_Ext3D_rank_ens` | 220 | 0.659 | 0.596 (0.104) | 0.597 (0.110) | 0.572 (0.085) | **0.589** | **+0.009** |
| `Ext_Clean_NoGlobalConf_residLen` (길이 잔차 제거) | 103 | – | 0.571 (0.114) | 0.592 (**0.130**) | **0.592 (0.126)** | 0.568 | +0.035 |
| `Ext_Full_111d_ens_residLen` (길이 잔차 제거) | 111 | – | 0.578 (0.113) | 0.594 (0.125) | 0.591 (0.121) | 0.576 | +0.019 |

### 1단계 핵심 발견
1. **큰 폭의 일반화 도약 (`6-Far 0.548 → 0.601–0.603`, `8-Cluster 0.569 → 0.607–0.611`):**
   - 특히 전역 신뢰도(`conf_score`, `complex_pde` 등)를 뺀 순수 계면 피처(`Ext_Clean_NoGlobalConf_rank`, 103d)가 **`8-Cluster AUC₀.₁ = 0.138`**, **`6-Far = 0.601 (AUC₀.₁ 0.129)`**로 가장 깨끗한 성능을 기록했고, `CV(0.585–0.604) → Test(0.606–0.607)` 과적합 격차가 사실상 소멸했습니다.
   - 길이 잔차 제거(`residLen`) 후에도 `6-Far 0.592 (AUC₀.₁ 0.126)`가 유지되며, 펩타이드·V유전자·길이를 모두 통제한 `within-HLA` 로지스틱 회귀 계수 역시 **`+0.367`**로 살아남았습니다 (`M23_stage1_audit.json`).
2. **기여 요인 분해 (`M23b`):**
   - 단일 그룹으로는 **계면 물리화학 접촉 + $\Delta\text{SASA}$(`Ext_Biophys_SASA_only`, 44d)**가 단독 **`8-Cluster 0.604`**, **`6-Far 0.587`**로 가장 크게 기여했습니다.
   - `within-HLA` 단일 변수 최고 판별력은 **`-rmsd3d_pep_cdr3a_mean` (`0.5943`)**, **`-rmsd3d_mhc_cdr3a_mean` (`0.5883`)**, **`-std_pde_B_P_max` (`0.5851`)**, **`-std_bsa_pep_apolar_frac` (`0.5794`)** 순이었습니다.
   - 펩타이드별로는 `LTDEMIAQY`(`0.442 → 0.687`), `RAKFKQLL`(`0.599 → 0.713`), `NLLPMVATV`(`0.585 → 0.652`), `NLVPMVATV`(`0.491 → 0.560`)에서 뚜렷이 상승했습니다.
   - 반면 `M23_Iface109_plus_Ext3D_rank_ens`는 `within-HLA 0.589`, `shortcut_gap +0.009`로 HLA 편향이 가장 낮았습니다.

---

## 2단계: 142종 고유 `pMHC(M+P)` 단독 Boltz-2 폴딩 및 `Bound − Unbound` 유도 적합 분석
- **상태:** **완료** ([m24_pmhc_unbound.py](file:///data/work/dream/src/m24_pmhc_unbound.py), [m24b_stage2_eval.py](file:///data/work/dream/src/m24b_stage2_eval.py))
- **추출 산출물:** `data/structures/pmhc_5k/` (142종 5-seed, 19분 17초), `data/processed/pmhc_delta_features_5k.csv` (`5,000 × 10`열, 55.0초)

### 2단계 주요 결과

| 모델 | CV<br>AUROC | 14-Peptide<br>AUROC (`AUC₀.₁`) | **8-Cluster**<br>**AUROC (`AUC₀.₁`)** | **6-Far**<br>**AUROC (`AUC₀.₁`)** | `within-HLA` | `shortcut_gap` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M24_ExtFull_plus_pMHC_delta_rank` | 0.590 | 0.599 (0.112) | **0.597** (0.121) | **0.592** (0.111) | 0.582 | **+0.013** |
| `M24_ExtFull_M12b_plus_pMHC_delta_rank` | 0.590 | 0.593 (0.119) | 0.594 (0.122) | 0.586 (0.108) | **0.583** | **+0.004** |
| `M24_ExtClean_plus_pMHC_delta_ens` | 0.594 | 0.589 (0.120) | 0.589 (0.122) | 0.586 (0.119) | 0.578 | +0.012 |
| `M24_ExtFull_plus_pMHC_all_ens` | 0.587 | 0.588 (0.119) | 0.588 (0.115) | 0.577 (0.098) | 0.582 | **+0.001** |
| `M24_ExtFull_plus_pMHC_delta_rank_residLen` | – | 0.575 (0.099) | 0.586 (0.113) | 0.585 (0.104) | 0.570 | +0.014 |
| `M24_pMHC_Delta_Only_ens` (델타만) | 0.494 | 0.470 (0.068) | 0.494 (0.075) | 0.513 (0.085) | 0.516 | -0.074 |

### 2단계 핵심 해석 (정직한 판단)
1. **단일 물리 신호 실재 확인 (`within-HLA`):** TCR 결합 시 펩타이드 신뢰도가 단독 pMHC 대비 상승하는 비율(`+ratio_plddt_P_bound_unb = 0.5595`), 5-seed 유도 적합 펩타이드 변위 일관성(`-induced_fit_pep_rmsd_std = 0.5593`), 결합 후 펩타이드 요동 감소(`-delta_pep_rmsd_vs_unb = 0.5481`) 모두 예상 방향대로 작동했습니다 (`M24_stage2_audit.json`).
2. **HLA 편향 억제 vs 일반화 트레이드오프:** `pMHC delta` 추가 시 `shortcut_gap`은 `+0.028 → +0.001~+0.013`으로 크게 줄고 길이·V유전자·펩타이드 통제 회귀 계수도 `+0.324`를 유지했으나, 142개 pMHC 기준선 자체의 고유 자유도가 작아 트리/선형 모델에 얹었을 때 1단계 최고치(`8-Cluster 0.611`, `6-Far 0.603`)를 넘지는 못하고 `0.597 / 0.592`로 소폭 하락했습니다. 즉 **실전 예측기 주력으로는 1단계 순수 계면 피처(`Ext_Clean_103d` / `Ext_Full_111d`)가 더 유리**합니다.

---

## 3단계: 25,000개 구조 기반 스캐폴드 배제 3D 계면 그래프 신경망 (5-seed MIL Cross-Attention)
- **상태:** **완료** ([m25a_build_interface_graphs.py](file:///data/work/dream/src/m25a_build_interface_graphs.py), [m25b_train_gnn.py](file:///data/work/dream/src/m25b_train_gnn.py), [m25c_gnn_pure_physics.py](file:///data/work/dream/src/m25c_gnn_pure_physics.py))
- **산출물:** `data/processed/interface_graphs_5k.pt` (`4,996`개 5-seed 계면 그래프, 997.9초), `results/M25_stage3_summary.csv`, `results/M25c_pure_physics_gnn.csv`

### 3단계 주요 결과 및 진단

| 모델 | CV<br>AUROC | 14-Peptide<br>AUROC (`AUC₀.₁`) | **8-Cluster**<br>**AUROC (`AUC₀.₁`)** | **6-Far**<br>**AUROC (`AUC₀.₁`)** | `within-HLA` | `shortcut_gap` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M25_Tab_Ext_pMHC` (비교용 1단계 103d 테이블) | 0.592 | **0.592 (0.135)** | **0.602 (0.137)** | **0.598 (0.128)** | **0.578** | +0.044 |
| `M25c_Hybrid_20PureGNN_80Tab` | 0.591 | 0.588 (0.132) | 0.601 (0.137) | 0.598 (0.130) | 0.575 | +0.039 |
| `M25_Hybrid_30GNN_70Tab` | 0.643 | 0.587 (0.133) | 0.593 (0.129) | 0.585 (0.120) | 0.567 | +0.047 |
| `M25_GNN_5seed_MIL` (Atchley 포함 GNN) | **0.673** | 0.503 (0.061) | 0.463 (0.040) | 0.441 (0.037) | 0.483 | +0.030 |
| `M25c_GNN_PurePhys_NoAA` (Atchley 제거 순수물리 GNN) | 0.502 | 0.344 (0.030) | 0.464 (0.049) | 0.485 (0.064) | 0.424 | +0.008 |

### 3단계 핵심 해석
1. **Atchley 벡터 포함 GNN의 암기 붕괴 확인 (`0.673 CV → 0.463 Test`):** V-유전자/HLA를 완전히 빼도, 노드에 잔기별 10차원 물리화학(Atchley) 벡터를 넣은 4만-파라미터 신경망(`M25_GNN_5seed_MIL`)은 90개 학습 펩타이드 서열 정체성을 암기해 unseen `6-Far`에서 `0.441`(`RAKFKQLL 0.293`)로 붕괴했습니다.
2. **순수 물리 GNN 진단 (`M25c`):** Atchley 10개 차원을 제거하자 `CV = 0.502`로 암기는 즉시 사라졌으나, 3,139개(90클러스터) 규모에서는 비지도/종단간 그래프 어텐션이 명시적으로 집약된 물리 불변량($\Delta\text{SASA}$, H-결합, 5-seed MHC-aligned RMSD, PDE 분산)을 대체하지 못했습니다 (`8-Cluster 0.464`).

---

## 4단계: 최종 통합 검증 및 문서·저장소 정리
- **상태:** **완료** (`results/M26_overnight_master_table.csv`, `results/REPORT.md` 10장 갱신, `src/report_5k_overnight_section.py`)

### 밤사이 실험 종합 결론 (74개 모델/변형 비교, `M26_overnight_master_table.csv`)
1. **최종 최고 일반화 성능 갱신:**
   - **최고 `8-Cluster` / `6-Far` 균형 모델:** `Ext_Clean_NoGlobalConf_rank` (103개 순수 3D 계면 피처 + M19 within-peptide 랭킹 앙상블) → **`8-Cluster AUROC 0.607 (AUC₀.₁ 0.138)`**, **`6-Far AUROC 0.601 (AUC₀.₁ 0.129)`**, **`within-HLA 0.583`** (길이 잔차 제거 후에도 `8-Cluster 0.592`, `6-Far 0.592`).
   - **최고 `8-Cluster` 단일 AUROC:** `Ext_Full_111d_rank` → **`8-Cluster 0.611 (AUC₀.₁ 0.127)`**, **`6-Far 0.603 (AUC₀.₁ 0.120)`**, **`within-HLA 0.588`**.
   - **최저 HLA 편향(`shortcut_gap`) 고성능 모델:** `M23_Iface109_plus_Ext3D_rank_ens` → **`8-Cluster 0.597`**, **`within-HLA 0.589`**, **`shortcut_gap +0.009`** (길이 잔차 제거 후 `within-HLA 0.594`, `shortcut_gap +0.003`).
2. **다음 확장 방향 권고:**
   - 5k 추가 폴딩(`~28.9 GPU-시간/5k`)을 한다면 신경망용 데이터 증가보다도 **이미 검증된 물리 계면 피처($\Delta\text{SASA}$·H-결합·염다리·3D RMSD·PDE·NMA)를 유지한 채 비-A\*02 / 다양한 HLA 클러스터 다양성을 늘리는 방향**이 가장 효율적입니다.

---

## 5. 요약 그래프 (`results/figs/overnight_*.png`)

### 5.1 전체 실험 궤적 비교 (CV vs 8-Cluster vs 6-Far)
![전체 실험 궤적 비교](figs/overnight_01_trajectory.png)

### 5.2 1단계 피처군 분해 & 단일 물리 신호
![피처군 분해 및 단일 물리 신호](figs/overnight_02_ablation.png)

### 5.3 14종 미지 펩타이드별 성능 변화
![14종 펩타이드별 성능 변화](figs/overnight_03_per_peptide.png)

