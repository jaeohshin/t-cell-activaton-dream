# 5. 공동폴딩(co-folding) 엔진 플레이북 — 엔진별 특성과 최적 세팅

이 문서는 **TCRα–TCRβ–peptide–HLA 4자 복합체를 접는 co-folding 모델 3종**의 성격, 검증된 최적 세팅, 그리고 이들을 결합하는 방식을 정리합니다. 2026-12-12 ~ 12-13 36시간 스프린트에서 확정된 내용이며, 근거 수치는 모두 `n = 1,857` strict unseen-peptide 테스트셋 기준입니다.

> **용어 정리.** 이 문서에서 **엔진**은 "co-folding 모델 + 그 모델에 맞는 MSA 레시피"를 한 묶음으로 가리킵니다 (예: `AF3 + MMseqs2`, `Boltz-2 + HLA-only`). 같은 모델이라도 MSA를 바꾸면 성능이 뒤집히기 때문에 둘을 분리하지 않습니다. 구조에서 피처를 뽑아 양·음성을 판정하는 **스코어러/헤드**(`M32b`, `M33`, rank fusion)는 엔진이 아닙니다.

---

## 5.1 세 엔진 비교 (`n = 1,857` unseen peptide)

| 지표 | Boltz-2 (HLA-only, 지도학습 `M32b` 131d) | AlphaFold3 (MMseqs2, zero-shot) | Protenix-v2 (MMseqs2, zero-shot) |
| :--- | ---: | ---: | ---: |
| `14-Peptide` AUROC | 0.606 | 0.633 | 0.622 |
| `8-Cluster` AUROC | 0.615 | 0.622 | **0.627** |
| **`6-Far`** (완전 미지 비-A\*02 항원) | **0.611** | 0.573 | 0.581 |
| `Raw AUC₀.₁` (조기 농축) | 0.149 | **0.194** | 0.186 |
| `McClish AUC₀.₁` | 0.552 | **0.576** | 0.572 |
| `Within-HLA` AUROC | 0.588 | 0.605 | **0.609** |
| `shortcut_gap` (낮을수록 좋음) | 0.034 | **0.009** | 0.040 |

**핵심:** 세 엔진의 강점이 서로 다른 축에 있습니다. 단일 엔진 최고가 `0.627`인데 셋을 등가중 순위 평균하면 **`0.674`**가 됩니다 (§5.5).

---

## 5.2 Boltz-2 — 멀리 떨어진 항원에 강하고, 유일하게 지도학습이 통하는 엔진

### 특성

- **`6-Far` 0.611로 유일하게 유지.** AF3·PT2는 같은 조건에서 `0.573–0.581`로 떨어집니다. 가장 어려운 축에서 가장 강합니다.
- **교차 코호트 전이가 좋습니다.** VDJdb로만 학습한 `M32b_Blend50`이 IMMREP25의 `HLDD` 항원에서 `0.591`을 냈고, 같은 항원에서 AF3·PT2는 `0.495–0.517`이었습니다 (`GENA` 0.602).
- **MSA에 가장 예민합니다.** full MMseqs2를 주면 `pDockQ2`가 양성 `0.863` / 음성 `0.871`로 포화되어 변별력이 사라집니다. HLA 체인만 MSA를 주는 "결핍 상태"가 오히려 신호를 만듭니다.
- 모델이 가벼워 **로컬 RTX 4090에서 실행 가능** — 클러스터 큐를 기다리지 않고 병행할 수 있습니다.
- 셋 중 **유일하게 지도학습이 zero-shot보다 나은** 엔진입니다.

### 최적 세팅

```bash
boltz predict yaml --model boltz2 \
  --recycling_steps 3 --sampling_steps 200 --diffusion_samples 5 \
  --write_full_pae --output_format pdb --num_workers 2
```

| 항목 | 설정 | 이유 |
| :--- | :--- | :--- |
| MSA | **HLA 체인만** (A\*02:01 / B\*40:01 각 175aa 정확 MSA). TCR·peptide는 MSA 없음 | full MSA는 `pDockQ2` 포화 → 기각 |
| 시드/샘플 | **5** | 5시드 루프 수렴도(Kabsch RMSD 분산·PDE)가 이 엔진 신호의 핵심 |
| `--write_full_pae` | 필수 | 계면 PAE 피처 추출용 |
| 스코어러 | `M32b_PlusMD5` 131d LinearRank 앙상블 (지도학습) | zero-shot보다 우세 |

**주의:** IMMREP25 파일럿 초기에 HLA MSA가 어긋나 전체 복합체가 실패한 사례가 있었습니다. HLA allele별 정확 MSA(길이 포함)를 먼저 검증하세요.

---

## 5.3 AlphaFold3 — 가장 정직하고 조기 농축이 최고, 대신 느리고 미지 HLA에 약함

### 특성

- **`shortcut_gap` 0.009로 압도적으로 낮습니다.** 쉬운 비교(across-HLA)와 어려운 비교(within-HLA)의 점수 차가 거의 없다 — 편법 없이 구조로 판단한다는 뜻입니다.
- **조기 농축 `Raw AUC₀.₁` 0.194로 최고.** 상위 10%만 실험 검증하는 실제 상황에서 가장 중요한 지표입니다.
- 특정 항원에서 압도적입니다 (`GILGFVFTL` 0.893).
- 약점은 **`6-Far` 0.573** — 학습과 먼 HLA에서 무너집니다. Boltz-2와 정확히 상보적입니다.
- 셋 중 가장 느립니다 (18샤드 × 2.5–3시간).

### 최적 세팅

```bash
# [1] MSA: MMseqs2 GPU, uniref50, 템플릿 없음 (유니크 체인 전체를 한 번에)
mmseqs createdb unique_chains.fasta qdb --shuffle 0
mmseqs search qdb uniref50_gpu res tmp \
  --gpu 1 --prefilter-mode 1 -e 0.1 --max-seqs 10000 --threads 16
mmseqs result2msa qdb uniref50_gpu res msa_db \
  --msa-format-mode 5 --filter-msa 1 --max-seq-id 0.9 --diff 1000
mmseqs unpackdb msa_db a3m_out --unpack-name-mode 1 --unpack-suffix .a3m

# [2] 추론: 데이터 파이프라인 끄고 미리 만든 MSA 주입
run_alphafold.py --norun_data_pipeline --num_diffusion_samples=5
```

| 항목 | 설정 | 이유 |
| :--- | :--- | :--- |
| MSA | **MMseqs2 (uniref50), 템플릿 없음** | jackhmmer+템플릿은 2.5시간 걸려 `0.508–0.530`, 양성 7.5%가 undocked → **기각**. MMseqs2는 196체인 **3분 08초**에 `0.557–0.560` |
| `--norun_data_pipeline` | 필수 | MSA 검색을 GPU 추론에서 분리해 GPU 시간 절약 |
| diffusion samples | **5** | |
| JAX 캐시 | 샤드별 `jax_cache` 복사 | 첫 컴파일 비용이 샤드마다 반복되는 것을 방지 |
| 파티션 | a40 / a10으로 충분 | H100은 Boltz/PT2에 양보 |
| 스코어러 | **zero-shot** 4지표 등가중 순위 평균 | 지도학습하면 `0.622 → 0.574`로 **악화** |

**AF3 zero-shot 4지표** (`AF3_MMseqs2__ZeroShot_4Conf_Hbond`):

```
순위(af3_mean_iptm_tcrpmhc_mean) + 순위(−af3_mean_pae_min_tcrpep)
+ 순위(af3_mean_pdockq2_pmhc)   + 순위(af3_mean_tcr_pmhc_hbonds_35a)
```

---

## 5.4 Protenix-v2 (464M) — 가성비 최고, 독자적인 기하 신호

### 특성

- **단일 엔진 `8-Cluster` 1위(0.627)이면서 가장 저렴합니다.** 100복합체(5샘플 = 500구조)를 H100 2장으로 **23분**에 완료.
- **과신 포화가 전혀 없습니다**: `iptm_tcrpmhc` 양성 median `0.478` vs within-HLA 음성 `0.422`. 이 분리가 Stage 0 채택 근거였습니다.
- **기하 피처가 독자적으로 유효합니다**: `crossing_angle`(TCR이 펩타이드를 가로지르는 각도) 단독 `0.648`, `−salt_bridges_45a` `0.635`. 염다리 신호는 AF3에서 발견한 것과 **독립적으로 재현**되었습니다.
- 약점: `shortcut_gap` 0.040으로 셋 중 가장 높고, **소규모 지도학습에서 과적합이 심합니다** (n=100 LOPO `0.378–0.477`, 랜덤 이하).

### 최적 세팅

```bash
export LAYERNORM_TYPE=torch
python runner/inference.py --model_name protenix-v2 \
  --input_json_path shard.json --dump_dir out \
  --load_checkpoint_dir "$PROTENIX_ROOT_DIR/checkpoint" \
  --use_msa true --use_template false --use_seeds_in_json true \
  --model.N_cycle 10 \
  --sample_diffusion.N_sample 5 --sample_diffusion.N_step 200 \
  --triangle_attention cuequivariance --triangle_multiplicative cuequivariance \
  --need_atom_confidence false
```

| 항목 | 설정 | 이유 |
| :--- | :--- | :--- |
| MSA | **AF3용 MMseqs2 a3m을 그대로 재사용** — 체인별 `unpairedMsaPath` 지정 | MSA 대기 시간 **0분**. Stage 1을 즉시 띄울 수 있었던 이유 |
| `--use_template false` | 필수 | |
| `N_cycle` / `N_sample` / `N_step` | 10 / **5** / 200 | |
| cuequivariance 커널 | 켜기 | 체감 속도 향상 |
| `--need_atom_confidence false` | 켜기 | 불필요한 대용량 출력 생략 |
| 스코어러 | **zero-shot** (지도학습 시 `0.627 → 0.599`) | |

**PT2 zero-shot 4지표** (`PT2__ZeroShot_4Conf_Hbond`):

```
순위(pt2_mean_iptm_tcrpmhc)    + 순위(−pt2_mean_pae_min_tcrpep)
+ 순위(−pt2_mean_gpde_tcrpmhc) + 순위(pt2_mean_tcr_pmhc_hbonds_35a)
```

**도메인 불변 변형 `PT2_Inv8`**: 펩타이드 길이 상관 `|r| ≤ 0.1`인 8피처만 사용 (`mean_iptm_tcrpmhc`, `−best_pae_mean_tcrpep`, `−max_gpde_tcrpmhc`, `−std_gpde_tcrpep`, `−std_cdr3_pep_min_dist`, `min_crossing_angle`, `−max_beta_alpha_pep_asym`, `hbonds_35a`). 3-way 스택에서 `0.671`로 거의 동등하면서 길이 지름길을 타지 않습니다.

---

## 5.5 결합 방식 — 등가중 순위 평균 (학습 파라미터 0개)

```
최종점수 = ( 순위(Boltz2_M32b_LinearRank)
           + 순위(AF3_4지표 평균)
           + 순위(PT2_4지표 평균) ) / 3
```

| 모델 | `14-Pep` | `8-Cluster` | `Raw AUC₀.₁` | `McClish` | `6-Far` | `Within-HLA` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Boltz-2 단독 `M32b` | 0.606 | 0.615 | 0.149 | 0.552 | 0.611 | 0.588 |
| 2-way (Boltz + AF3) | 0.665 | 0.658 | 0.201 | 0.579 | 0.628 | 0.629 |
| 2-way (Boltz + PT2) | 0.648 | 0.658 | 0.217 | 0.588 | 0.630 | 0.625 |
| **3-way 등가중** | **0.674** | **0.674** | **0.243** | **0.602** | **0.636** | **0.642** |

**융합 연산자 비교:** 산술 `0.674` > Min-Veto `0.662` > 기하 `0.656` > 조화 `0.643`. **산술 등가중이 최적**입니다.

**학습된 융합은 전부 기각되었습니다** (`runs/final_3engine/`, 3,139쌍 지도학습, fold-local 피처 선택):

| 모델 | Δ `8cl` vs 등가중 | 95% CI (8클러스터 paired bootstrap) | 판정 |
| :--- | ---: | :--- | :--- |
| `LateFuse_BoltzLin_PT2SupBlend_PT2ZS` (최고) | −0.018 | `[−0.039, +0.007]` | 구분 불가 |
| `Joint_All3Engines__TabPFN` (OOF 1위 0.676) | −0.042 | `[−0.099, +0.005]` | 구분 불가 (테스트 `6-Far` 0.577, 최악) |
| `Joint_All3Engines__LinearRank` / `4HeadBlend` | −0.030 / −0.033 | 0 제외 | **유의하게 나쁨** |
| `PT2_Supervised__*` | −0.075 ~ −0.078 | 0 제외 | **유의하게 나쁨** |
| `AF3_Supervised__*` | −0.100 ~ −0.121 | 0 제외 | **유의하게 나쁨** |

→ **프로덕션 스코어러는 `STACK_3Way_Equal_BoltzLin_AF3_PT2Hb`** (학습 파라미터 0개)로 확정.

> **왜 학습된 융합이 못 이기는가 ([`07_blindspot_audit.md`](07_blindspot_audit.md) §7.5).** 클러스터별로 **최고 엔진을 미리 알고 골라도 `0.654`** 로, 등가중 평균 `0.668`보다 낮습니다. 즉 "문제마다 맞는 엔진이 다르니 합치면 좋다"는 설명은 틀렸고, 실제 이득은 서로 다른 방향의 오차가 상쇄되는 **분산 감소**입니다(엔진 간 Spearman `Boltz2|AF3` **0.045**, `Boltz2|PT2` **0.080**, `AF3|PT2` **0.307** — 거의 직교). 고를 것이 없으므로 **가중치·선택기 학습은 더 시도하지 않습니다.** 엔진 *간* 분산을 신뢰도 지표로 쓰는 안도 기각했습니다(세 정규화 모두 0.51 부근).

### 배포 시 주의

순위 평균은 **예측 배치 전체의 분포**를 사용합니다. 한 건씩 제출하는 형식에서는 그대로 쓸 수 없으며, 참조 분포를 고정하거나 별도 보정 단계가 필요합니다. **현재 코드에는 그 보정이 구현되어 있지 않습니다.**

---

## 5.6 실행 순서와 예산 배분

1. **유니크 체인 전체에 대해 MMseqs2 한 번** (GPU 1장, ~수 분) → AF3·PT2가 공유
2. **Protenix-v2 먼저** (가장 저렴, H100/A100/H200)
3. **AF3** (느림, a40/a10, `--norun_data_pipeline`)
4. **Boltz-2는 로컬 RTX 4090에서 병행** (HLA-only MSA)
5. 피처 추출 → 엔진별 zero-shot 순위 → 등가중 평균

동시 GPU는 8장으로 상한을 두고 운영했습니다.

---

## 5.7 기각된 조합 (재시도 금지)

| 조합 | 결과 | 기각 사유 |
| :--- | :--- | :--- |
| Boltz-2 + full MMseqs2 | `pDockQ2` 양성 0.863 / 음성 0.871 | 과신 포화로 변별력 상실 |
| AF3 + jackhmmer + 템플릿 | `0.508–0.530`, 2.5시간, 양성 7.5% undocked | MMseqs2(3분)보다 느리고 나쁨 |
| ESM-2 TCR16 서열 피처 | CV `0.593 → 0.716`, 테스트 `0.615 → 0.595`, `gap` 음수 | TCR 서열 암기 |
| 비선형 헤드 (TabPFN/LGBM/MLP 단독) | `8cl 0.610` | `M31` 대비 이득 0 |
| 지도학습 다엔진 융합 (`M33`) | 최고 `0.656` | 등가중 순위 평균을 못 넘음 |

관련 문서: [`02_benchmark_and_traps.md`](02_benchmark_and_traps.md) (지름길·함정), [`03_validation_and_audit.md`](03_validation_and_audit.md) (누수 감사), [`06_lessons_learned.md`](06_lessons_learned.md) (교훈 종합).
