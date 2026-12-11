# 4. 재현 가이드 및 코드·산출물 인덱스

이 문서는 처음 보는 동료가 용어와 스크립트 파일명을 바로 연결해 실험을 재현할 수 있도록 정리한 안내서입니다.

---

## 4.1 핵심 용어 ↔ 스크립트 매핑

| 본문에서의 설명 (개념) | 저장소 내 스크립트 | 비고 |
| :--- | :--- | :--- |
| strict unseen-peptide 데이터셋 생성 (`Lev ≥ 5`) | [`src/build_dataset.py`](../src/build_dataset.py) | VDJdb 2026-11-06 원본 기반 `within`/`across` 생성 |
| 공통 평가 지표 (`auc01` tie-safe 포함) | [`src/common.py`](../src/common.py) | `macro AUROC`, `macro AUC₀.₁`, `shortcut_gap` |
| STCRDab 220개 결정구조 접촉 포텐셜 (무학습) | [`src/m12_contact_potential.py`](../src/m12_contact_potential.py) | `results/m12_potential.npz` 생성 (`M12/M12b`) |
| 5,000개 복합체 계층화 입력 생성 (`cplx_5k`) | [`src/m18_make_5k_inputs.py`](../src/m18_make_5k_inputs.py) | `within-HLA` 1:2 집중 + 5-fold cluster CV |
| Boltz-2 5-시드 기본 신뢰도 피처 (enFoldX 106×2) | [`src/m13b_enfoldx_features.py`](../src/m13b_enfoldx_features.py) | `enfoldx_features_5k.csv` 생성 |
| 3D `<5 Å` STCRDab 에너지 & NMA 강성화(`ΔMSF`) | [`src/m17a_m12_3d_features.py`](../src/m17a_m12_3d_features.py), [`src/m17b_nma_features.py`](../src/m17b_nma_features.py) | `m12_3d_features_5k.csv`, `nma_features_5k.csv` |
| 1세대 스캐폴드 제거(`108d/109d`) 및 교란변수 감사 | [`src/m21_final_model.py`](../src/m21_final_model.py) | `M21_final_summary.csv`, `M21_audit_checks.json` |
| **미사용 3D 계면(PDE·Kabsch RMSD·ΔSASA·화학접촉) 추출** | [`src/m22_extra_3d_features.py`](../src/m22_extra_3d_features.py) | `extra_3d_features_5k.csv` (`4,996 × 112`) |
| **1단계 103d 랭킹 앙상블(`Ext_Clean`) 및 분해 평가** | [`src/m23_stage1_eval.py`](../src/m23_stage1_eval.py), [`src/m23b_stage1_ablation.py`](../src/m23b_stage1_ablation.py) | `M23_stage1_summary.csv`, `M23b_stage1_ablation.csv` |
| 2·3단계 진단 (`pMHC delta` 142종 & 5-seed 계면 GNN) | [`src/m24_pmhc_unbound.py`](../src/m24_pmhc_unbound.py), [`src/m24b_stage2_eval.py`](../src/m24b_stage2_eval.py), [`src/m25a_build_interface_graphs.py`](../src/m25a_build_interface_graphs.py), [`src/m25b_train_gnn.py`](../src/m25b_train_gnn.py), [`src/m25c_gnn_pure_physics.py`](../src/m25c_gnn_pure_physics.py) | `M24_stage2_summary.csv`, `M25_stage3_summary.csv`, `M25c_pure_physics_gnn.csv` |
| **로드맵 1·2번: 연속 자유에너지 & GPU 전단력 파단** | [`src/m27_physics_energy.py`](../src/m27_physics_energy.py), [`src/m28_shear_catchbond.py`](../src/m28_shear_catchbond.py), [`src/m29_eval_roadmap_1_2.py`](../src/m29_eval_roadmap_1_2.py), [`src/m29b_compact_check.py`](../src/m29b_compact_check.py) | `train`-only 피처 선별 (`M29_roadmap12_summary.csv`, `M29b_compact_check.csv`) |
| **로드맵 3번: `within-HLA` 차분 학습 & 30d 압축** | [`src/m30_roadmap3_diff_compact.py`](../src/m30_roadmap3_diff_compact.py) | **`M30_roadmap3_summary.csv`, `M30_roadmap3_audit.json`** |
| PyMOL 시각화 및 한/영 킥오프 발표자료 생성 | [`src/render_pymol_showcase.py`](../src/render_pymol_showcase.py), [`src/build_kickoff_slides.py`](../src/build_kickoff_slides.py), [`src/build_kickoff_slides_kr.py`](../src/build_kickoff_slides_kr.py) | `results/pymol/*.png`, `results/CASP_DREAM_TAP_Kickoff_Slides*.pptx` |

---

## 4.2 주요 결과 파일 (`results/`)

- **최신 주력 결과 (로드맵 1~3번):** [`results/M30_roadmap3_summary.csv`](../results/M30_roadmap3_summary.csv), [`results/M30_roadmap3_per_peptide.csv`](../results/M30_roadmap3_per_peptide.csv), [`results/M30_roadmap3_audit.json`](../results/M30_roadmap3_audit.json), [`results/M29b_compact_check.csv`](../results/M29b_compact_check.csv)
- **밤사이 1~3단계 통합 테이블 및 기록:** [`results/M26_overnight_master_table.csv`](../results/M26_overnight_master_table.csv), [`results/OVERNIGHT_PROGRESS.md`](../results/OVERNIGHT_PROGRESS.md), [`results/IMPROVEMENT_ROADMAP.md`](../results/IMPROVEMENT_ROADMAP.md)
- **1세대 스캐폴드 제거 & 서열 SOTA 비교:** [`results/M21_final_summary.csv`](../results/M21_final_summary.csv), [`results/M21_per_peptide.csv`](../results/M21_per_peptide.csv)
- **28회 선행 벤치마크 전체 요약 및 리포트:** [`results/SUMMARY.csv`](../results/SUMMARY.csv), [`results/REPORT.md`](../results/REPORT.md)

---

## 4.3 로컬 재현 실행 순서

이미 추출된 5,000개 피처 CSV(`data/processed/*.csv`)를 바탕으로 최신 모델 학습·평가·감사를 바로 재현할 수 있습니다.

```bash
# 1. 로드맵 3번 최종 주력 모델(withinOnly_rank 103d & Compact 30d) 재현
python src/m30_roadmap3_diff_compact.py

# 2. (선택) 로드맵 1·2번 train-only 압축 검증 재현
python src/m29b_compact_check.py

# 3. (선택) 1세대 스캐폴드 제거 + 서열 SOTA/길이/STCRDab 전체 감사 재현
python src/m21_final_model.py
```

### 환경 의존성
- Python 3.11+ (`numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `torch`)
- 3D 구조 예측 단계 재실행 시: `boltz` (Boltz-2 weights), `thimble` (V-도메인 생식선 조립용), GPU 전단력 시뮬레이션(`src/m28_shear_catchbond.py`)은 PyTorch CUDA 필요
- 발표자료 재생성 시: `python-pptx`, `matplotlib`, `Pillow`
