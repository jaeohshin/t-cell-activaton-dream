# BATCAVE 파생 데이터 — 출처와 라이선스

이 디렉터리의 CSV·JSON은 모두 **제3자 데이터에서 파생된 산출물**입니다. 원본은 포함하지 않습니다.

## 원본

- 저장소: [meyer-lab-cshl/BATMAN-paper](https://github.com/meyer-lab-cshl/BATMAN-paper)
- 고정 커밋: `37d8d1ba23921d90736418b7b6cd62a5cdf68a91`
- 논문: Banerjee A, Pattinson DJ, Wincek CL, Bunk P, Axhemi A, Chapin SR, Navlakha S, Meyer HV. *T cell receptor cross-reactivity prediction improved by a comprehensive mutational scan database.* **Cell Systems** 16(8):101345 (2025). [doi:10.1016/j.cels.2025.101345](https://doi.org/10.1016/j.cels.2025.101345)

원본 파일 10개의 목록과 Git blob SHA-1은 [`source_manifest.json`](source_manifest.json)에 있습니다. 원본 자체는 `data/`가 `.gitignore`에 있어 추적되지 않으며, [`src/fetch_batcave.py`](../../src/fetch_batcave.py)가 위 커밋에서 다시 내려받아 SHA-1로 검증합니다. 즉 **이 저장소를 복제한 뒤 원본 없이도 재현 가능**합니다.

## 라이선스

원본 저장소는 **BSD-3-Clause + Commons Clause**입니다 (`Software: pyBATMAN`, `Copyright (c) 2023, banerjeeamitava`). 재배포는 저작권 고지 유지 조건으로 허용되며, Commons Clause가 제한하는 것은 **판매**입니다. 이 디렉터리는 비영리 연구 목적의 파생 산출물이며 원본 고지를 위와 같이 유지합니다. 원문 전체는 커밋에서 `LICENSE`로 받을 수 있습니다.

## 재현

```bash
python3 src/fetch_batcave.py                                  # 원본 내려받기 + SHA-1 검증
python3 src/audit_batcave.py                                  # 집계 · 연결 · 검증
env/tabpfn/bin/python src/check_batcave_inventory.py          # 가용성 점검
env/tabpfn/bin/python -I src/m38_batcave_binding_activation.py  # 결합-활성 분석 (보고서 §5.7)
```

## 파일

| 파일 | 내용 |
| :--- | :--- |
| `activation_inventory.csv` | 원본 메타데이터 + 정리 서열 + KD 연결·출처 + 임시 epitope 그룹 |
| `sequence_candidates.csv` | 서열 후보 5,798행. **검증 완료 입력이 아님** |
| `kd_matched_activation.csv` | KD와 정확 키로 연결된 432행 (검열·출처 포함) |
| `kd_source.csv`, `kd_descriptive_spearman.csv` | KD 원본과 TCR별 기술통계 |
| `by_tcr.csv`, `by_assay.csv` | 가용성 집계 |
| `audit_summary.json`, `validation.json` | 집계와 독립 검증 결과 |
| `vdjdb_train_overlap.csv` | 기존 학습셋과의 동일성 감사 |
| `index_groups.csv`, `index_similarity_edges.csv` | 임시 epitope 그룹 (분할 규칙 아님) |
| `M38_binding_activation.json`, `M38_per_position.csv` | 결합-활성 분석 산출물 |
| `FOLLOWUP_KR.md` | 1차 감사 보고서와 다음 단계 고정 원칙 |

## 해석상 주의

`FOLLOWUP_KR.md`의 한계 목록과 보고서 §5.7의 **선행성 확인 박스**를 반드시 함께 읽으십시오. 요약하면 — 결합·활성 괴리 현상과 DS-HLA 단서는 **원논문이 이미 보고한 내용**이며, 활성화 이진 임계값은 아직 정하지 않았고, 평가 분할도 동결하지 않았습니다.
