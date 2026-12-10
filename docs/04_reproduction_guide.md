# 4. 재현 가이드 및 코드·산출물 인덱스

이 문서는 처음 보는 동료가 용어와 스크립트 파일명을 바로 연결해 실험을 재현할 수 있도록 정리한 안내서입니다.

---

## 4.1 핵심 용어 ↔ 스크립트 매핑

| 본문에서의 설명 (개념) | 저장소 내 스크립트 | 비고 |
| :--- | :--- | :--- |
| strict unseen-peptide 데이터셋 생성 (`Lev ≥ 5`) | [`src/build_dataset.py`](../src/build_dataset.py) | VDJdb 2026-11-06 원본 기반 `within`/`across` 생성 |
| 공통 평가 지표 (`auc01` tie-safe 포함) | [`src/common.py`](../src/common.py) | `macro AUROC`, `macro AUC₀.₁`, `shortcut_gap` |
| STCRDab 220개 결정구조 접촉 포텐셜 (학습 파라미터 0개) | [`src/m12_contact_potential.py`](../src/m12_contact_potential.py) | `results/m12_potential.npz` 생성 (내부 ID `M12/M12b`) |
| 5,000개 복합체 계층화 입력 생성 (`cplx_5k`, YAML/MSA/shards) | [`src/m18_make_5k_inputs.py`](../src/m18_make_5k_inputs.py) | `within-HLA` 1:2 집중 배치 + 5-fold cluster CV |
| Boltz-2 4자 복합체 5-seed 구조 피처 추출 (enFoldX 106×2) | [`src/m13b_enfoldx_features.py`](../src/m13b_enfoldx_features.py) | 16-worker 병렬 처리, 정지코돈 `UNK` 자동 제외 |
| 예측 3D 구조의 `< 5.0 Å` 접촉에 STCRDab 포텐셜 적용 | [`src/m17a_m12_3d_features.py`](../src/m17a_m12_3d_features.py) | 5-seed 평균·표준편차 (`m12_3d_features_5k.csv`) |
| 결합 전후 스프링 네트워크 진동 분석 (ANM `NMA ΔMSF`) | [`src/m17b_nma_features.py`](../src/m17b_nma_features.py) | 순수 NumPy/SciPy Cα Hessian, `shear/normal` 추출 |
| Ranking 손실함수 & 2단계 깔때기 실험 | [`src/m19_ranking_funnel.py`](../src/m19_ranking_funnel.py) | 739개 파일럿 기준 Pairwise/TopPush/LambdaRank |
| 5,000개 전체 기본 모델 비교 (`212d`/`242d`/`265d`) | [`src/m20_eval_5k.py`](../src/m20_eval_5k.py) | `results/M20_5k_*.csv` 저장 |
| **스캐폴드 제거(`108d/109d`), `8-Cluster`/`6-Far`/길이/STCRDab 최종 감사** | [`src/m21_final_model.py`](../src/m21_final_model.py) | **`results/M21_final_summary.csv`, `M21_per_peptide.csv` 생성** |
| PyMOL 3D 앙상블 및 NMA 강성화 시각화 | [`src/render_pymol_showcase.py`](../src/render_pymol_showcase.py) | `results/pymol/*.png` 생성 |

---

## 4.2 주요 결과 파일 (`results/`)

- **최종 감사 및 전체 모델 비교표:** [`results/M21_final_summary.csv`](../results/M21_final_summary.csv)
- **테스트 14종 펩타이드별 세부 성적표:** [`results/M21_per_peptide.csv`](../results/M21_per_peptide.csv)
- **교란변수 통제 회귀/상관 감사 메타데이터:** [`results/M21_audit_checks.json`](../results/M21_audit_checks.json)
- **5,000개 코호트 기본 평가(CV / Test / 2-Stage Funnel):** [`results/M20_5k_cv_summary.csv`](../results/M20_5k_cv_summary.csv), [`results/M20_5k_test_summary.csv`](../results/M20_5k_test_summary.csv), [`results/M20_5k_funnel_summary.csv`](../results/M20_5k_funnel_summary.csv)
- **28회 선행 벤치마크 전체 요약 및 리포트:** [`results/SUMMARY.csv`](../results/SUMMARY.csv), [`results/REPORT.md`](../results/REPORT.md)

---

## 4.3 로컬 재현 실행 순서

이미 추출된 5,000개 피처 CSV(`data/processed/*_5k.csv`)를 바탕으로 최종 모델 학습·평가 및 모든 감사 지표를 1분 내로 재현할 수 있습니다.

```bash
# 1. 최종 스캐폴드 제거 모델 + 8-cluster/6-far/길이/STCRDab 감사 실행
python src/m21_final_model.py

# 2. (선택) 전체 피처 5-fold CV 및 2단계 깔때기 평가 재실행
python src/m20_eval_5k.py
```

### 환경 의존성
- Python 3.11+ (`numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `torch`)
- 3D 구조 예측 단계 재실행 시: `boltz` (Boltz-2 weights), `thimble` (V-도메인 생식선 조립용)
- 시각화 재렌더링 시: PyMOL (`src/render_pymol_showcase.py`)

> **저장소 경량화 안내:** `data/structures/`(>40 GB Boltz-2 3D 예측 파일), `env/`(가상환경), `external/`(외부 SOTA 저장소 체크아웃), `results/*_predictions.csv.gz`, 라이선스 키(`.licenses/`) 및 PyMOL 바이너리 세션(`*.pse`)은 [`.gitignore`](../.gitignore)로 추적에서 제외했습니다.

