# Final existing-structure evaluation — 2026-12-13

No new folding. AF3 train extraction retains raw confidence JSONs.
Fixed cohort: 3,139 train / 1,857 previously examined test cases.
Fixed model families: Boltz baseline, PT2, Boltz+PT2, AF3, all-three early fusion;
equal-weight supervised late fusion. No new ESM experiments or test-tuned weights.
Feature selection and imputation are fitted separately inside each training fold.
Final feature sets are selected on the full training cohort only.
OOF predictions and selected feature lists are saved for all five heads.
Selection criterion: training cluster-macro OOF AUROC; test results are descriptive
comparisons, not an untouched confirmatory benchmark. `_residLen` is a post-hoc
within-test-peptide length diagnostic, not a deployable predictor.
Existing zero-shot stack remains the reference (8cl 0.6738; 6far 0.6361).
The historical CV scores used full-train feature selection and are not directly
comparable to the corrected fold-local CV scores.
