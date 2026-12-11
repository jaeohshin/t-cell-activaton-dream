"""Section 10 of REPORT.md: 5,000-complex scale-up, M21 scaffold removal, and overnight M22-M25 findings."""
import os
import pandas as pd

R = "/data/work/dream/results"


def _fmt(v):
    if pd.isna(v):
        return "–"
    return f"{v:.3f}"


def section():
    lines = []
    lines.append("\n## 10. 5,000개 스케일업, 스캐폴드 제거(`M21`), 밤사이 심화 실험(`M22`–`M25`)\n")
    lines.append(r"""741개 파일럿 이후 `cplx_5k` 코호트(5,000개 계층화 복합체, 정지코돈 4건 제외 **4,996개 유효**: `train 3,139 / test 1,857`, `within-HLA` 1:2 집중 배치)로 확장하고, 스캐폴드 제거(`M21`) 및 미사용 3D 물리 신호 발굴(`M22`–`M25`)을 순차 검증했다.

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
""")

    p_master = f"{R}/M26_overnight_master_table.csv"
    if os.path.exists(p_master):
        m = pd.read_csv(p_master)
        pick = [
            "Interface_Plus_Pep_108d",
            "Interface_Plus_Pep_M12b_109d",
            "Ext_Clean_NoGlobalConf_rank",
            "Ext_Full_111d_rank",
            "Ext_Biophys_SASA_only",
            "M23_Iface109_plus_Ext3D_rank_ens",
            "Ext_Clean_NoGlobalConf_residLen",
            "M24_ExtFull_plus_pMHC_delta_rank",
            "M25_GNN_5seed_MIL",
            "M25c_GNN_PurePhys_NoAA",
        ]
        sub = m[m.model.isin(pick)].drop_duplicates("model")
        sub["_ord"] = sub.model.apply(lambda x: pick.index(x))
        sub = sub.sort_values("_ord")
        lines.append("### 10.3 5k 최종·심화 모델 비교표 (`n = 1,857` test)\n")
        lines.append("| 모델 | CV AUROC | 14-Peptide (`AUC₀.₁`) | **8-Cluster (`AUC₀.₁`)** | **6-Far (`AUC₀.₁`)** | `within-HLA` | `shortcut_gap` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for _, r in sub.iterrows():
            lines.append(
                f"| `{r['model']}` | {_fmt(r.get('cv_macro_auroc'))} | "
                f"{_fmt(r['macro_auroc_14p'])} ({_fmt(r['macro_auc01_14p'])}) | "
                f"{_fmt(r['macro_auroc_8cl'])} ({_fmt(r['macro_auc01_8cl'])}) | "
                f"{_fmt(r['macro_auroc_6far'])} ({_fmt(r['macro_auc01_6far'])}) | "
                f"{_fmt(r['auroc_within'])} | {_fmt(r['shortcut_gap'])} |"
            )
        lines.append("\n전체 74행 마스터 비교표: `results/M26_overnight_master_table.csv`, 단계별 상세 로그: `results/OVERNIGHT_PROGRESS.md`.\n")
        lines.append("### 10.4 요약 시각화\n")
        lines.append("![전체 실험 궤적](figs/overnight_01_trajectory.png)\n")
        lines.append("![피처군 분해 및 단일 물리 신호](figs/overnight_02_ablation.png)\n")
        lines.append("![14종 펩타이드별 성능 변화](figs/overnight_03_per_peptide.png)\n")

    return "\n".join(lines)
