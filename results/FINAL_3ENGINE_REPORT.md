# Final three-engine evaluation — 2026-12-13

All calculations reuse existing structures. No new folding was submitted.

## Completed

- AF3 training extraction: 3,139 × 410; no missing values or failed complexes.
- AF3/PT2 IDs and schemas agree; 3,139 training and 1,857 test cases.
- No train/test ID or peptide overlap; training clusters stay within one CV fold.
- Feature selection and imputation fitted within each CV training fold.
- Raw AF3 confidence JSONs retained. Predictions and feature lists saved.

## Training-only selection

Selected by OOF cluster-macro AUROC: **M33_Joint_All3Engines__TabPFN**.

| Model | OOF cluster AUROC |
|---|---:|
| M33_Joint_All3Engines__TabPFN | 0.6759 |
| M33_Joint_All3Engines__Blend50 | 0.6713 |
| M33_LateFuse_3Engine_SupBlend | 0.6604 |
| M33_Joint_All3Engines__LinearRank | 0.6548 |
| M33_Joint_Boltz_PT2__TabPFN | 0.6524 |
| M33_Joint_Boltz_PT2__Blend50 | 0.6483 |
| M33_LateFuse_3Engine_SupLin | 0.6395 |
| M33_Joint_Boltz_PT2__LinearRank | 0.6279 |
| M33_AF3_Supervised__TabPFN | 0.6256 |
| M33_AF3_Supervised__Blend50 | 0.6232 |
| M33_AF3_Supervised__LinearRank | 0.6153 |
| M33_PT2_Supervised__TabPFN | 0.6133 |
| M32b_BoltzOnly__TabPFN | 0.6084 |
| M32b_BoltzOnly__Blend50 | 0.6017 |
| M33_PT2_Supervised__Blend50 | 0.6014 |
| M32b_BoltzOnly__LinearRank | 0.5920 |
| M33_PT2_Supervised__LinearRank | 0.5866 |

## Previously examined test set

| Model | 8-cluster | 6-Far | McClish AUC0.1 | Within-HLA |
|---|---:|---:|---:|---:|
| M32b_BoltzOnly__LinearRank (CV=0.592) | 0.6153 | 0.6113 | 0.5519 | 0.5878 |
| M32b_BoltzOnly__TabPFN | 0.5852 | 0.5723 | 0.5390 | 0.5749 |
| M32b_BoltzOnly__Blend50 (CV=0.602) | 0.6077 | 0.6002 | 0.5487 | 0.5865 |
| M33_PT2_Supervised__LinearRank (CV=0.587) | 0.5957 | 0.5480 | 0.5734 | 0.5865 |
| M33_PT2_Supervised__TabPFN | 0.5984 | 0.5451 | 0.5774 | 0.5909 |
| M33_PT2_Supervised__Blend50 (CV=0.601) | 0.5993 | 0.5490 | 0.5728 | 0.5915 |
| M33_Joint_Boltz_PT2__LinearRank (CV=0.628) | 0.6386 | 0.5973 | 0.5796 | 0.6249 |
| M33_Joint_Boltz_PT2__TabPFN | 0.6293 | 0.5803 | 0.5794 | 0.6162 |
| M33_Joint_Boltz_PT2__Blend50 (CV=0.648) | 0.6391 | 0.5938 | 0.5819 | 0.6253 |
| M33_Joint_Boltz_PT2__4HeadBlend | 0.6357 | 0.5944 | 0.5804 | 0.6179 |
| M33_LateFuse_BoltzLin_PT2SupLin | 0.6350 | 0.6066 | 0.5727 | 0.6128 |
| M33_LateFuse_BoltzLin_PT2SupBlend_PT2ZS | 0.6563 | 0.6233 | 0.5919 | 0.6279 |
| M33_AF3_Supervised__LinearRank (CV=0.615) | 0.5738 | 0.5356 | 0.5530 | 0.5529 |
| M33_AF3_Supervised__TabPFN | 0.5525 | 0.5030 | 0.5628 | 0.5388 |
| M33_AF3_Supervised__Blend50 (CV=0.623) | 0.5627 | 0.5192 | 0.5574 | 0.5451 |
| M33_Joint_All3Engines__LinearRank (CV=0.655) | 0.6444 | 0.5981 | 0.5894 | 0.6203 |
| M33_Joint_All3Engines__TabPFN | 0.6319 | 0.5772 | 0.5896 | 0.6151 |
| M33_Joint_All3Engines__Blend50 (CV=0.671) | 0.6412 | 0.5906 | 0.5876 | 0.6204 |
| M33_Joint_All3Engines__4HeadBlend | 0.6413 | 0.5940 | 0.5864 | 0.6161 |
| M33_LateFuse_3Engine_SupLin | 0.6367 | 0.6045 | 0.5620 | 0.6052 |
| M33_LateFuse_3Engine_SupBlend | 0.6285 | 0.5898 | 0.5583 | 0.6004 |
| Reference_Equal_BoltzLin_AF3_PT2Hb | 0.6739 | 0.6361 | 0.6017 | 0.6417 |

## Interpretation limits

The test set has informed previous experimental decisions. These are exploratory comparisons, not a new untouched validation.
OOF blend ranks are computed within each validation fold. TabPFN uses 2 estimators per CV fold and 8 for the final fit, matching the existing protocol.
The label LinearRank denotes an ensemble of logistic regression, random forest, histogram boosting and within-peptide difference ranking, not a purely linear model.
The 4HeadBlend is descriptive only: it has no OOF selection score.
`_residLen` is a within-test-peptide post-hoc diagnostic. Rank fusion uses the prediction batch distribution; it is not calibrated for single-sample deployment.
Paired bootstrap intervals resample only eight clusters and are not adjusted for multiple comparisons.

## Reproduction

Run `bash src/run_final_3engine.sh`, then `env/tabpfn/bin/python src/finalize_3engine_report.py`.
Inputs and hashes: `runs/final_3engine/data_audit.json`. Environment: `environment.json` in the same directory.
The artifact provides reproducible training scripts and fixed-cohort predictions, not a serialized production inference service.
