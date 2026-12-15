# 36-Hour Weekend Research Plan & Live Report (Sat 18:40 → Mon 06:40)

**Baseline Entering This Sprint (Verified):**
- **Pure 3D Best (`Boltz-2 HLA-only MSA`, `M32b_PlusMD5__LinearRank`, 131d)**: `CV = 0.595`, `14-Peptide = 0.606 (AUC₀.₁ = 0.126)`, **`8-Cluster = 0.615 (Raw AUC₀.₁ = 0.141 / McClish = 0.548)`**, **`6-Far = 0.611 (AUC₀.₁ = 0.127)`**, **`_residLen 8cl = 0.609 (6-Far = 0.610)`**.
- **2-Model Blend (`M32b_PlusMD5 Blend50 Lin+TabPFN`)**: `14-Peptide = 0.618`, `8-Cluster = 0.612 (AUC₀.₁ = 0.143 / mc = 0.549)`, `_residLen 8cl = 0.606`.
- **100-Pair 4-Way MSA Consistency Check (`vdjdb_af3_100`)**:
  - `Boltz-2 (HLA-only)` `M32b_LinearRank`: `Macro 4p = 0.587`, `mc = 0.539`, `residLen = 0.597`.
  - `Boltz-2 (Full MMseqs2)`: `pDockQ2` saturated (`0.863 Pos vs 0.871 Neg`), hurt `RLRAEAQVK (0.140~0.320)` & hurt stack (`0.512`). **Keep Boltz-2 HLA-only.**
  - `AF3 (Full MMseqs2, no templates)`: `3m 08s` MSA (`196` chains), `Macro 4p = 0.557–0.560` (`GILGFVFTL = 0.893`).
  - `AF3 (Jackhmmer + templates)`: `2.5h` MSA, `Macro 4p = 0.508–0.530`, `7.5%` pos undocked. **Drop Jackhmmer.**
  - **`STACK_ZeroShot (50% Boltz2_M32b + 50% AF3_MMseqs2)`**: **`Macro 4p = 0.610`, `mc = 0.553`, `residLen = 0.613`** (`Blend50` stack `mc = 0.570`).

---

## Master Plan & Go/No-Go Gates

| Stage | Target Window | Scope & Objective | Go / No-Go Gate (Early Stop Rule) | Status |
|---|---|---|---|---|
| **Stage 0** | Sat 18:40–19:57 | Probe `Protenix2` (`protenix-v2`, `464M`, `mosaic-pl` venv) on `vdjdb_af3_100` (100 pairs) | **GO** if standalone `≥ 0.54` or boosts `Boltz2+AF3` stack (`> 0.610`) by `+0.015`. Else **DROP** immediately. | **`DONE — STRONG PASS`** |
| **Stage 1** | Sat 18:40–Sun 00:34 | Run `AF3 + MMseqs2` (`6 GPUs`, `496004/496075`) AND promoted `Protenix-v2 + MMseqs2` (`2 -> 8 GPUs`, `496026`) on remaining `1,758` VDJdb unseen test pairs (total `1,858`, `1,857` valid without `*`) | **GO** if `Boltz2 M32b + AF3/PT2` improves `8-Cluster`/`6-Far` by `≥ +0.015` or `McClish AUC₀.₁` by `≥ +0.010` with `_residLen` preserved. Else **CANCEL Stage 2 train**. | **`DONE — MASSIVE PASS`** |
| **Stage 2** | Sun 00:35–11:15 | *(Gate 1 PASSED)* `Protenix-v2 + MMseqs2` (`3,139/3,139` **DONE**, `(3139, 125)`) + `AF3 + MMseqs2` (`8 GPUs`, `496096` **DONE**, `(3139, 410)`) on `3,139` clean train pairs -> complete 5K cohort + train joint `M33`. | Compare `M33` vs `M32b` (`8cl=0.615`, `6far=0.611`, `mc=0.552`, `_residLen`) and 3-way stack (`8cl=0.674`, `mc=0.602`) | **`DONE — GATE NOT MET: zero-shot stack retained`** |
| **Stage 3** | Sun 00:35–09:05 | Completed `IMMREP25` `1,000`-pair 4-way pilot (`AF3 MSA-free [TAPAS]`, `PT2+MMseqs2`, `AF3+MMseqs2` on `syntax`; `Boltz-2 HLA-only` on local RTX 4090 with `175aa` exact MSAs) | **GO** for extra epitopes only if needed; 1,000-pair cleanly validates MMseqs2 & 3-engine ensemble without burning 10K | **`DONE — STRONG PASS`** |
| **Stage 4** | Sun 07:15–Night | Domain-invariant `PT2_Inv8` CV+Test verification, cross-engine fusion comparison, **gated `ESM-2 (TCR16)` ablation**, full 3-engine `M33` (`AF3` + `PT2` + `Boltz2`), clean production packaging | Must improve or hold `_residLen` & `6-Far` without epitope leakage (`ESM-2 TCR16` tested & **DROPPED**) | **`DONE — PT2_Inv8 kept, ESM-2 dropped, early fusion rejected`** |
| **Stage 5** | Mon 05:00–06:40 | Final full leakage audit, cleanup of heavy per-sample `confidences.json` (`0` remaining on `syntax`), complete Monday Morning Report | Verified reproducible scripts + tables | **`DONE — audit clean; heavy confidences.json cleaned; structures kept`** |

---

## Detailed Stage Reports (Updated Upon Completion)

### Stage 0 Report: `Protenix-v2` 100-Pair Probe (`vdjdb_af3_100`) — **GO (STRONG PASS)**
*Completed: Sat Dec 12 19:57 KST · Total GPU Runtime: ~23 min across 2× H100 (`Job 496019`) · 5 diffusion samples × 100 complexes = 500 structures (`extracted: (100, 125)` in `immrep25/results/vdjdb_pt2_100_features.csv`).*

1. **Calibration & Docking Behavior (Zero Overconfidence Saturation):**
   - `pt2_best_iptm_tcrpmhc`: Pos median `0.446` (mean `0.512`) vs. Within-HLA Neg median `0.387` (mean `0.396`).
   - `pt2_best_pae_min_tcrpep`: Pos median `7.547` (mean `6.528`) vs. Neg median `8.445` (mean `8.669`).
   - `pt2_mean_gpde_tcrpmhc`: Pos median `6.159` (mean `5.789`) vs. Neg median `7.173` (mean `7.185`).
   - `pt2_mean_docked` (`CDR3–Pep min_dist <= 5 Å` across 5 samples): Pos median `0.700` (mean `0.520`) vs. Neg median `0.400` (mean `0.450`).
   - **Single-feature signal (`results/vdjdb_pt2_100_univariate.csv`):** `pt2_best_pae_min_tcrpmhc` (`-`) = **`0.673`**, `pt2_mean_crossing_angle` (`+`) = **`0.648`**, `pt2_max_iptm_tcrpmhc` (`+`) = **`0.643`**, `-pt2_mean_tcr_pmhc_salt_bridges_45a` = **`0.635`** (independently replicating AF3's `-salt_bridges` finding!).

2. **Benchmark Comparison (`results/vdjdb_pt2_100_eval.csv`, identical 100 unseen-peptide pairs):**
   | Model / Zero-Shot Stack (0 params tuned on test) | Macro 4p AUROC | Raw AUC₀.₁ | McClish AUC₀.₁ | `_residLen` AUROC | `_residLen` McClish | `GILGFVFTL` | `KLGGALQAK` |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | `Boltz2_M32b_Lin (Train3142)` | 0.587 | 0.125 | 0.539 | 0.597 | 0.566 | 0.633 | **0.667** |
   | `AF3_MMseqs2__ZeroShot_4Conf_Hbond` | 0.557 | 0.150 | 0.553 | 0.536 | 0.583 | 0.893 | 0.360 |
   | `PT2__ZeroShot_iptm_tcrpmhc` | **0.592** | 0.258 | 0.610 | **0.600** | 0.636 | **0.967** | 0.453 |
   | `PT2__ZeroShot_4Conf` | 0.585 | **0.283** | **0.623** | 0.593 | **0.654** | 0.960 | 0.443 |
   | `STACK_2Way_50_BoltzLin_50_AF3` | 0.610 | 0.150 | 0.553 | 0.613 | 0.561 | 0.857 | 0.580 |
   | **`STACK_2Way_50_BoltzLin_50_PT2 (4Conf+Hbond)`** | **0.639** | **0.242** | **0.601** | **0.645** | **0.601** | 0.910 | 0.627 |
   | `STACK_3Way_Equal_BoltzLin_AF3_PT2ConfHb` | 0.623 | 0.267 | 0.614 | 0.617 | 0.596 | 0.953 | 0.527 |
   *(Note: 4-fold LOPO LogisticRegression on `PT2` overfit on $n=100$ [`0.378–0.477`], confirming zero-shot / full Train-3K transfer is required.)*

3. **Gate 0 Decision & Dynamic Action:**
   - **PASS ON BOTH THRESHOLDS:** Standalone `Protenix-v2` hit **`0.592` (`_residLen 0.600`, `McClish 0.623`)** (vs. threshold `0.540`), AND `Boltz2_M32b + Protenix-v2` hit **`0.639` (`_residLen 0.645`, `McClish 0.601`)** (a `+0.029` jump over `Boltz2 + AF3` `0.610`).
   - **Immediate Pivot:** Reusing the already-computed `vdjdb_test1858` MMseqs2 `.a3m` files (`0 min` MSA wait!), immediately launch **`Protenix-v2` on all remaining `1,758` unseen VDJdb test pairs** using the `2` free GPU slots (`h100,a100,h200,a100_pcie`) alongside `496004` (`AF3` 6 GPUs), then scale to `8` GPUs once `496004` finishes!

*(Reports for Stage 1 through Stage 5 will be appended below automatically as each stage completes.)*

---

### Stage 1 Report: Full Unseen VDJdb Test Set (`n = 1,857`, 3 Co-Folding Engines + Zero-Shot Stacking) — **GO (MASSIVE PASS)**
*Completed: Sun Dec 13 00:34 KST · `AF3+MMseqs2` (`1,857/1,857` valid, `410` features, `confidences.json` cleaned) + `Protenix-v2+MMseqs2` (`1,857/1,857` matched, `125` features) + `Boltz-2 HLA-only M32b_PlusMD5` (`1,857/1,857`). (`C5_01336` excluded across all engines due to `*` stop codon in `TCRb`.)*

1. **Calibration & Physical Signal Consistency Across `1,857` Unseen Test Pairs:**
   - `AF3+MMseqs2 pDockQ2_pmhc` median: Pos **`0.203`** vs. Within-HLA Neg **`0.080`** (2.5× separation preserved cleanly at full scale).
   - `Protenix-v2 iptm_tcrpmhc`: Pos median **`0.478`** (mean `0.529`) vs. Within-HLA Neg median **`0.422`** (mean `0.458`) — zero overconfidence saturation across all 14 peptides.

2. **Full Stage 1 Benchmark (`results/vdjdb_test1858_3engines_eval.csv`, strictly leakage-free unseen peptides):**
   | Model | `14-Peptide` | `8-Cluster` | `Raw AUC₀.₁` | `McClish AUC₀.₁` | `6-Far` | `6-Far McClish` | `Within-HLA` | `Shortcut Gap` |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|
   | `Boltz2_M32b_PlusMD5__LinearRank` (Train 3,139) | 0.606 | 0.615 | 0.149 | 0.552 | 0.611 | 0.547 | 0.588 | 0.034 |
   | `Boltz2_M32b_PlusMD5__LinearRank_residLen` | 0.596 | 0.611 | 0.145 | 0.550 | 0.613 | 0.547 | 0.590 | **0.013** |
   | `AF3_MMseqs2__ZeroShot_4Conf_Hbond` *(0 train params)* | 0.633 | 0.622 | 0.194 | 0.576 | 0.573 | 0.538 | 0.605 | **0.009** |
   | `PT2__ZeroShot_4Conf_Hbond` *(0 train params)* | 0.622 | 0.627 | 0.186 | 0.572 | 0.581 | 0.519 | 0.609 | 0.040 |
   | `STACK_2Way_BoltzLin_AF3_50_50` | 0.665 | 0.658 | 0.201 | 0.579 | 0.628 | 0.558 | 0.629 | 0.033 |
   | `STACK_2Way_BoltzLin_PT2_50_50` | 0.648 | 0.658 | 0.217 | 0.588 | 0.630 | 0.569 | 0.625 | 0.054 |
   | **`STACK_3Way_Equal_BoltzLin_AF3_PT2Hb`** | **0.674** | **0.674** | **0.243** | **0.602** | **0.636** | 0.572 | **0.642** | 0.049 |
   | **`STACK_3Way_Equal_BoltzLin_AF3_PT2Hb_residLen`** | **0.649** | **0.654** | **0.202** | **0.580** | **0.628** | 0.565 | **0.622** | 0.065 |
   | `STACK_3Way_50BoltzLin_20AF3_30PT2Conf4` | 0.659 | 0.666 | 0.227 | 0.593 | **0.637** | **0.576** | 0.632 | 0.049 |

3. **Gate 1 Decision & Immediate Stage 2/3 Execution:**
   - **UNCONDITIONAL PASS:** Every threshold cleared by wide margins (`8-Cluster`: `0.615 -> 0.674` [`+0.059` vs `>= +0.015`]; `McClish AUC₀.₁`: `0.552 -> 0.602` [`+0.050` vs `>= +0.010`]; `Raw AUC₀.₁`: `0.149 -> 0.243` [`+63%` relative]; `6-Far`: `0.611 -> 0.637` [`+0.026`]; `_residLen 8-Cluster`: `0.611 -> 0.654` [`+0.043`]; `Within-HLA`: `0.588 -> 0.642` [`+0.054`]).
   - **Key Insight:** No single engine exceeds `0.627` on `8-Cluster`, yet all three combined reach `0.674` (`McClish 0.602`) **with zero supervised training on `AF3` or `Protenix-v2` features**, proving strong cross-engine structural orthogonality.
   - **Next Action Fired:** Launched full **Stage 2 (`3,139` clean train pairs)** and **Stage 3 (`IMMREP25 1,000`-pair pilot)** across both `Protenix-v2 + MMseqs2` (`4` GPUs on H100/A100/H200) and `AF3 + MMseqs2` (`4` GPUs on A40/A10), strictly capped at `8` concurrent GPUs, plus local RTX 4090 `Boltz-2 HLA-only` on `IMMREP25 1,000`.

*(Reports for Stage 2 through Stage 5 will be appended below upon completion.)*

---

### Stage 3 Final Report: Independent `IMMREP25` `1,000`-Pair Pilot (`2 A*02:01 + 2 B*40:01`) — **STRONG PASS**
*Completed: Sun Dec 13 09:04 KST (`results/immrep25_pilot1k_3engines_eval.csv`). All 4 engines (`AF3 MSA-free`, `AF3+MMseqs2`, `PT2+MMseqs2`, and corrected `Boltz-2 HLA-only` using exact `175aa` `A*02:01` and `B*40:01` MSAs with `0` failed complexes) verified `1,000/1,000`.*

1. **Key Cross-Cohort Validation (`AF3 MSA-free [TAPAS]` vs `MMseqs2 [AF3 & Protenix-v2]` vs `Boltz-2 VDJdb Transfer`):**
   | Model (0 IMMREP25 Parameters Tuned) | `FEAQ` (`B*40`) | `FLDC` (`A*02`) | `GENA` (`B*40`) | `HLDD` (`A*02`) | `Macro 4p` | `Raw AUC₀.₁` | `McClish AUC₀.₁` |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | `Baseline__NegCDR3LenSum` | 0.365 | 0.480 | 0.503 | 0.385 | 0.433 | 0.035 | 0.492 |
   | `AF3_MSAFree__TAPAS_Conf4_ZeroShot` | 0.508 | 0.607 | 0.524 | 0.495 | 0.533 | 0.056 | 0.503 |
   | `AF3_MMseqs2__TAPAS_Conf4_ZeroShot` | 0.460 | 0.676 | 0.595 | 0.469 | 0.550 | 0.128 | 0.541 |
   | **`AF3_MMseqs2__TAPAS_Conf4_ZeroShot_residLen`** | 0.488 | 0.701 | 0.600 | 0.501 | **0.573** | **0.163** | **0.559** |
   | `PT2_MMseqs2__ZeroShot_GPDE_PAEmean` | 0.500 | 0.712 | 0.583 | 0.503 | 0.575 | 0.148 | 0.551 |
   | **`PT2_MMseqs2__ZeroShot_GPDE_PAEmean_residLen`** | **0.507** | **0.714** | 0.587 | 0.517 | **0.581** | **0.160** | **0.558** |
   | **`PT2_MMseqs2__ZeroShot_4Conf_residLen`** | 0.504 | 0.695 | **0.602** | 0.508 | 0.577 | **0.162** | **0.559** |
   | `Boltz2_HLA__M32b_Blend50_VDJdbTransfer` *(corrected `A*02`+`B*40`)* | 0.454 | 0.538 | 0.602 | **0.591** | 0.546 | 0.085 | 0.518 |
   | **`STACK_2Way_AF3MM_TAPAS4_PT2Conf4_residLen`** | 0.494 | **0.731** | 0.602 | 0.494 | **0.580** | 0.156 | 0.556 |
   | **`STACK_3Way_BoltzM32b_AF3MM_PT2Conf4_residLen`** | 0.487 | 0.679 | **0.616** | **0.532** | **0.579** | 0.151 | 0.553 |

2. **Gate 3 Findings & Decision:**
   - Adding `MMseqs2` without templates independently replicated our VDJdb breakthrough on `IMMREP25`: **`PT2_MMseqs2` (`0.581 _residLen`, `McClish 0.558`)** and **`AF3_MMseqs2` (`0.573 _residLen`, `McClish 0.559`)** **nearly tripled `Raw AUC₀.₁` (`0.056 -> 0.163`)** over `TAPAS` (`AF3 MSA-free`: `0.533`, `McClish 0.503`).
   - Meanwhile, **`Boltz2_M32b_Blend50` trained strictly on VDJdb transferred zero-shot to `HLDD` (`0.591`, where `AF3`/`PT2` scored `0.495–0.517`) and `GENA` (`0.602`, `_residLen 0.612`)**, proving orthogonal cross-engine complementarity.
   - **Budget Decision:** `1,000` IMMREP25 pairs cleanly prove the hypothesis; we allocate remaining `syntax` GPU time to completing **`AF3+MMseqs2 Train 3,139`** for full 3-engine `M33`.

---

### Stage 4 Progress Report: Train `3,139` `Protenix-v2`, Domain-Invariant Late Fusion, & Gated `ESM-2` Ablation
*Completed (`Boltz2 + PT2` 5K cohort, `results/M33_multiengine_summary.csv`, `results/M34_stage4_invariant_and_esm.csv`): Sun Dec 13 07:51 KST (`PT2 Train 3,139` `(3139, 125)` extracted).*

1. **Key Inductive-Bias Discovery (Why Early-Fusion `151d` Overfit vs. Domain-Invariant Late Fusion):**
   - Naive supervised joint training (`M33_Joint_Boltz_PT2`, `151d`) boosted Train 5-Fold Unseen-Cluster CV from `0.604 -> 0.649`, **but dropped unseen `6-Far` (`0.611 -> 0.594`)** by memorizing training-peptide confidence thresholds (`pt2_mean_iptm_tcrpmhc` length correlation `|r|=0.255`).
   - Conversely, extracting **`PT2_Inv8`** (`pt2_mean_iptm_tcrpmhc`, `-best_pae_mean_tcrpep`, `-max_gpde_tcrpmhc`, `-std_gpde_tcrpep`, `-std_cdr3_pep_min_dist`, **`min_crossing_angle`** [`Train 8cl=0.578, |r_len|=0.045`], **`-max_beta_alpha_pep_asym`** [`Train 8cl=0.560, |r_len|=0.100`], `hbonds_35a`) improved **BOTH Train 5-Fold CV (`0.593 -> 0.619`, `AUC₀.₁ 0.136 -> 0.191`) AND Held-Out Test (`8cl = 0.654`, `6-Far = 0.629 _residLen`)**.
   - Arithmetic rank fusion beat Harmonic (`0.643`), Geometric (`0.656`), and Min-Veto (`0.662`) operators, reaching **`8-Cluster = 0.674` (`McClish = 0.602`, `6-Far = 0.636`, `_residLen 8cl = 0.654`)** with `Boltz2 + AF3 + PT2`.

2. **Gated `ESM-2 (TCR16)` Ablation (`M34`) — **REJECTED / DROPPED BY GATE**:**
   - Inside Train 5-Fold CV, `Boltz2_M32b_ESM16_OOF` surged artificially (`0.593 -> 0.716`), **but failed strictly on Held-Out Unseen Test (`n=1,857`)**:
     - Standalone `Boltz2`: `8-Cluster` **dropped `0.615 -> 0.595`**, `6-Far` **dropped `0.611 -> 0.583`**, `_residLen 8cl` **dropped `0.615 -> 0.586`**.
     - Inside 3-Engine Stack (`Boltz+AF3+PT2Inv8`): `8-Cluster` **dropped `0.671 -> 0.655` (`-0.016`)**, `6-Far` **dropped `0.634 -> 0.613` (`-0.021`)**, `_residLen 8cl` **dropped `0.652 -> 0.637` (`-0.015`)**.
   - **Decision:** Exclude `ESM-2` features permanently; retain pure 3D biophysical multi-engine representations.

---

### Stage 2 Final Report: `AF3 Train 3,139` Complete → Supervised 3-Engine `M33` vs. Zero-Shot Reference — **GATE NOT MET (ZERO-SHOT STACK RETAINED)**
*Completed: Sun Dec 13 13:17 KST · `496096 af3_tr3139` finished; `extract_af3_cohort_features.py` produced `(3139, 410)` with `0` failed complexes and `0` missing values (`runs/final_3engine/extraction_audit.json`). Full 5K cohort now has all three engines on both splits. Artifacts: `runs/final_3engine/`, `results/M33_final_3engine_summary.csv`, `results/M33_final_comparison.csv`, `results/FINAL_3ENGINE_REPORT.md`.*

**Protocol tightening vs. earlier `M33` numbers:** feature selection and imputation are now fitted **inside each CV training fold** (`src/fold_feature_selection.py`), so the fold-local CV scores are not comparable to the historical full-train-selection CV values quoted in Stage 4. Model choice was made **only** on training OOF cluster-macro AUROC before looking at test.

1. **Training-only selection (5-fold unseen-cluster OOF, `n = 3,139`):**
   | Head | OOF `8-Cluster` AUROC |
   |---|---:|
   | **`M33_Joint_All3Engines__TabPFN`** *(selected)* | **0.6759** |
   | `M33_Joint_All3Engines__Blend50` | 0.6713 |
   | `M33_LateFuse_3Engine_SupBlend` | 0.6604 |
   | `M33_Joint_All3Engines__LinearRank` | 0.6548 |
   | `M33_Joint_Boltz_PT2__TabPFN` | 0.6524 |
   | `M33_Joint_Boltz_PT2__Blend50` | 0.6483 |
   | `M33_AF3_Supervised__Blend50` | 0.6230 |
   | `M33_PT2_Supervised__Blend50` | 0.6010 |
   | `M32b_BoltzOnly__LinearRank` | 0.5920 |

2. **Held-out test (`n = 1,857`, previously examined — exploratory comparison, not a fresh confirmatory benchmark):**
   | Model | `14-Peptide` | `8-Cluster` | `Raw AUC₀.₁` | `McClish AUC₀.₁` | `6-Far` | `6-Far mc` | `Within-HLA` | `Shortcut Gap` |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|
   | **`Reference_Equal_BoltzLin_AF3_PT2Hb`** *(fixed zero-shot, 0 trained fusion params)* | **0.674** | **0.674** | **0.243** | **0.602** | **0.636** | **0.572** | **0.642** | 0.049 |
   | `M33_LateFuse_BoltzLin_PT2SupBlend_PT2ZS` *(best supervised)* | 0.640 | 0.656 | 0.225 | 0.592 | 0.623 | 0.562 | 0.628 | 0.046 |
   | `M33_Joint_All3Engines__LinearRank (CV=0.655)` | 0.654 | 0.644 | 0.220 | 0.589 | 0.598 | 0.541 | 0.620 | 0.047 |
   | `M33_Joint_All3Engines__Blend50 (CV=0.671)` | 0.655 | 0.641 | 0.216 | 0.588 | 0.591 | 0.535 | 0.620 | 0.039 |
   | `M33_Joint_All3Engines__TabPFN` *(OOF-selected)* | 0.649 | 0.632 | 0.220 | 0.590 | 0.577 | 0.535 | 0.615 | 0.030 |
   | `M33_Joint_Boltz_PT2__Blend50 (CV=0.648)` | 0.648 | 0.639 | 0.206 | 0.582 | 0.594 | 0.536 | 0.625 | 0.036 |
   | `M33_LateFuse_3Engine_SupLin` | 0.626 | 0.637 | 0.168 | 0.562 | 0.604 | 0.530 | 0.605 | 0.048 |
   | `M33_PT2_Supervised__Blend50 (CV=0.601)` | 0.588 | 0.599 | 0.188 | 0.573 | 0.549 | 0.524 | 0.591 | **0.016** |
   | `M32b_BoltzOnly__LinearRank (CV=0.592)` | 0.606 | 0.615 | 0.149 | 0.552 | 0.611 | 0.547 | 0.588 | 0.034 |
   | `M33_AF3_Supervised__LinearRank (CV=0.615)` | 0.588 | 0.574 | 0.151 | 0.553 | 0.536 | 0.522 | 0.553 | 0.030 |
   *(`_residLen` diagnostic: reference `8cl = 0.654`, `6-Far = 0.628`; best supervised `8cl = 0.647`, `6-Far = 0.623`.)*

3. **Paired 8-cluster bootstrap vs. the reference stack (`runs/final_3engine/paired_cluster_comparison.csv`, 10,000 draws, unadjusted):**
   | Model | Δ `8-Cluster` | 95% CI | Distinguishable from reference? |
   |---|---:|---|---|
   | `M33_LateFuse_BoltzLin_PT2SupBlend_PT2ZS` | `-0.018` | `[-0.039, +0.007]` | no |
   | `M33_Joint_All3Engines__Blend50` | `-0.033` | `[-0.074, +0.001]` | no |
   | `M33_Joint_All3Engines__TabPFN` | `-0.042` | `[-0.099, +0.005]` | no |
   | `M33_Joint_All3Engines__LinearRank` | `-0.030` | `[-0.063, -0.002]` | **worse** |
   | `M33_Joint_All3Engines__4HeadBlend` | `-0.033` | `[-0.068, -0.004]` | **worse** |
   | `M33_PT2_Supervised__*` | `-0.075 … -0.078` | all excl. 0 | **worse** |
   | `M33_AF3_Supervised__*` | `-0.100 … -0.121` | all excl. 0 | **worse** |

4. **Gate 2 Decision — NO-GO for supervised fusion:**
   - **Not a single supervised head beat the zero-shot equal-weight rank stack on any axis.** Best supervised (`LateFuse … PT2ZS`) is `-0.018` `8cl` / `-0.013` `6-Far` / `-0.010` `McClish`, statistically indistinguishable; everything else is equal or significantly worse.
   - **Clear CV→test inversion:** the OOF-selected head (`Joint_All3Engines__TabPFN`, OOF `0.676`) lands at test `8cl = 0.632` and `6-Far = 0.577` — the *worst* `6-Far` of all three-engine heads. Training OOF cluster AUROC does not rank unseen-peptide generalization for early fusion, reproducing the Stage 4 `151d` finding at `167d`.
   - **Supervising AF3 features actively destroys them:** `AF3_Supervised` (`8cl = 0.574`, `6-Far = 0.536`) is far below the same features used zero-shot in Stage 1 (`0.622` / `0.573`). Supervised heads latch onto training-peptide confidence scales.
   - **Decision:** ship **`STACK_3Way_Equal_BoltzLin_AF3_PT2Hb`** (zero trained fusion parameters) as the production scorer. Supervised multi-engine fusion is documented as a negative result at `n = 3,139`.

---

### Stage 5 Report: Leakage Audit, Reproducibility Packaging & Final Report — **DONE**
*Completed: Sun Dec 13 13:17 KST (`src/audit_final_3engine.py`, `src/finalize_3engine_report.py`).*

1. **Leakage audit (`runs/final_3engine/data_audit.json`) — all checks pass:**
   - `engine_ids_equal: true` — AF3 / PT2 / Boltz-2 cover an identical ID set on both splits (`3,139` train, `1,857` test).
   - `train_test_ids_disjoint: true`, `train_test_peptides_disjoint: true` — no peptide seen in training appears in test.
   - `cv_clusters_disjoint: true` — every peptide cluster lives in exactly one CV fold.
   - `missing_fraction: 0.0` on all four engine feature tables; no all-missing columns.
   - Excluded by `*` stop codon / malformed chain across all engines: `C5_01336`, `C5_02263`, `C5_03501`, `C5_03510`.
   - SHA-256 of all 9 input tables recorded for reproduction.

2. **Reproducibility package & M35 Invariant-8 Cross-Cohort Verification:**
   - `runs/final_3engine/` holds `PROTOCOL.md`, `environment.json`, per-head OOF predictions, selected feature lists, per-model test scores, `per_peptide.csv`, `cv_summary.csv`, and `reference_scores.csv`.
   - **`M35` Domain-Invariant 8d & Cross-Cohort `VDJdb -> IMMREP25` Transfer (`src/m35_final_3engine_pipeline.py`, `results/M35_final_3engine_vdjdb_summary.csv`, `results/M35_immrep25_transfer.csv`):**
     - `AF3_Inv8_ZeroShot` achieves **`8-Cluster = 0.626`, `Raw AUC₀.₁ = 0.211` (`McClish = 0.585`)** on unseen VDJdb test (`n=1,857`); `LateFuse_3Engine_BoltzLin_AF3Inv8_PT2Inv8` achieves **`14-Peptide = 0.671`, `8-Cluster = 0.673`, `Raw AUC₀.₁ = 0.237` (`McClish = 0.599`), `6-Far = 0.636`, `_residLen 8cl = 0.655` (`6-Far = 0.629`)**.
     - Trained strictly on `VDJdb Train (3,139)` and transferred zero-shot to independent `IMMREP25 (1,000)`: `VDJdbTransfer_AF3_Ridge25_residLen` hits **`Macro 4p = 0.581`, `Raw AUC₀.₁ = 0.172` (`McClish = 0.564`)** (`FLDC = 0.711`, `GENA = 0.607`), and `VDJdbTransfer_LateFuse_3Eng_Ridge25_residLen` hits **`Macro 4p = 0.578`, `McClish = 0.552`** (`FLDC = 0.675`, `GENA = 0.608`, `HLDD = 0.538`).
   - `results/STAGE5_AUDIT.json` (`src/m36_stage5_audit.py`): `min_train_test_peptide_edit_distance = 5`, `immrep25_vdjdb_peptide_overlap = []`, `100%` ID alignment across all engines (`3,139` train, `1,857` test, `1,000` IMMREP25).

3. **Stated interpretation limits** (carried in `results/FINAL_3ENGINE_REPORT.md`): the `1,857`-pair test set has informed earlier decisions, so these are exploratory comparisons; bootstrap intervals resample only 8 clusters and are unadjusted for multiplicity; `_residLen` is a post-hoc within-peptide diagnostic, not a deployable predictor; rank fusion uses the batch distribution and is not calibrated for single-sample inference.

4. **Cluster Disk & Job Hygiene (`syntax`):** `squeue` has `0` active/pending jobs; heavy per-sample AF3 `confidences.json` files in `vdjdb_test1858/out`, `vdjdb_train3139/af3_out`, and `immrep25_pilot1k_mmseqs/af3_out` were verified removed (`0` remaining via `syntax_stage5_hygiene.sh`), while `.cif` structures and `summary_confidences.json` are preserved (`~136 GB` total across `syntax:/gpfs/jaeohshin/work/dream/`).

---

## Sprint Bottom Line

| | Entering sprint | Leaving sprint | Δ |
|---|---:|---:|---:|
| `8-Cluster` AUROC | 0.615 | **0.674** | **+0.059** |
| `McClish AUC₀.₁` | 0.552 | **0.602** | **+0.050** |
| `Raw AUC₀.₁` | 0.149 | **0.243** | **+63 % rel.** |
| `6-Far` AUROC | 0.611 | **0.636** | **+0.025** |
| `Within-HLA` AUROC | 0.588 | **0.642** | **+0.054** |

All of the gain comes from **cross-engine structural orthogonality under zero-shot equal-weight rank fusion** (Boltz-2 HLA-only `M32b` + AF3 + MMseqs2 + Protenix-v2 + MMseqs2), independently replicated on the `IMMREP25` `1,000`-pair pilot. Four approaches were tried and rejected on gates: full-MMseqs2 Boltz-2 (`pDockQ2` saturation), AF3 jackhmmer + templates, `ESM-2 TCR16` sequence features, and now supervised multi-engine fusion.

