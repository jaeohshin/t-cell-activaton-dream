"""Reconstruct the fixed reference stack and summarize final results without tuning."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from evaluate_vdjdb_test1858_3engines import record_eval
from m23_stage1_eval import evaluate_all_axes

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'runs/final_3engine'

def rank(x):
    return rankdata(np.asarray(x), method='average') / len(x)

def main():
    result = pd.read_csv(ROOT / 'results/M33_final_3engine_summary.csv')
    cv = pd.read_csv(ART / 'cv_summary.csv')
    ix = pd.read_csv(ROOT / 'data/structures/cplx_5k/index.csv')
    bz = pd.read_csv(ART / 'M32b_BoltzOnly_test.csv')
    te = bz[['complex_id']].merge(ix, on='complex_id', validate='one_to_one')
    af = te[['complex_id']].merge(pd.read_csv(ROOT / 'immrep25/results/vdjdb_af3_test1858_mmseqs_features.csv'), on='complex_id', validate='one_to_one')
    pt = te[['complex_id']].merge(pd.read_csv(ROOT / 'immrep25/results/vdjdb_pt2_test1858_features.csv'), on='complex_id', validate='one_to_one')
    a = (rank(af.af3_mean_iptm_tcrpmhc_mean) + rank(-af.af3_mean_pae_min_tcrpep) + rank(af.af3_mean_pdockq2_pmhc) + rank(af.af3_mean_tcr_pmhc_hbonds_35a)) / 4
    p = (rank(pt.pt2_mean_iptm_tcrpmhc) + rank(-pt.pt2_mean_pae_min_tcrpep) + rank(-pt.pt2_mean_gpde_tcrpmhc) + rank(pt.pt2_mean_tcr_pmhc_hbonds_35a)) / 4
    reference = (rank(bz.lin) + rank(a) + rank(p)) / 3
    name = 'Reference_Equal_BoltzLin_AF3_PT2Hb'
    rows = []
    record_eval(rows, name, te, dict(zip(te.peptide, te.pep_cluster)), reference)
    pd.DataFrame({'complex_id': te.complex_id, 'score': reference}).to_csv(ART / 'reference_scores.csv', index=False)
    combined = pd.concat([result, pd.DataFrame(rows)], ignore_index=True)
    combined.to_csv(ROOT / 'results/M33_final_comparison.csv', index=False)
    per_rows = []
    for path in sorted(ART.glob('*_scores.csv')):
        scores = pd.read_csv(path)
        d = te.merge(scores[['complex_id','score']], on='complex_id', validate='one_to_one')
        assert len(d) == 1857
        for peptide, g in d.groupby('peptide'):
            per_rows.append({'model': path.stem, 'peptide': peptide, 'pep_cluster': g.pep_cluster.iloc[0], 'n': len(g), 'auroc': roc_auc_score(g.label, g.score)})
    per = pd.DataFrame(per_rows)
    per.to_csv(ART / 'per_peptide.csv', index=False)
    # Paired resampling of eight peptide clusters; descriptive, not multiplicity-adjusted.
    clustered = per.groupby(['model','pep_cluster']).auroc.mean().unstack(0)
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(clustered), (10000, len(clustered)))
    paired = []
    for model in clustered.columns:
        delta = (clustered[model] - clustered['reference_scores']).to_numpy()
        bs = delta[draws].mean(axis=1)
        paired.append({'model': model, 'delta_8cl_vs_reference': delta.mean(),
                       'cluster_bootstrap_lo': np.quantile(bs,.025), 'cluster_bootstrap_hi': np.quantile(bs,.975)})
    pd.DataFrame(paired).to_csv(ART / 'paired_cluster_comparison.csv', index=False)
    selection = json.loads((ART / 'cv_selection.json').read_text())
    raw = combined[~combined.model.str.endswith('_residLen')]
    lines = ['# Final three-engine evaluation — 2026-12-13', '',
             'All calculations reuse existing structures. No new folding was submitted.', '',
             '## Completed', '',
             '- AF3 training extraction: 3,139 × 410; no missing values or failed complexes.',
             '- AF3/PT2 IDs and schemas agree; 3,139 training and 1,857 test cases.',
             '- No train/test ID or peptide overlap; training clusters stay within one CV fold.',
             '- Feature selection and imputation fitted within each CV training fold.',
             '- Raw AF3 confidence JSONs retained. Predictions and feature lists saved.', '',
             '## Training-only selection', '',
             f"Selected by OOF cluster-macro AUROC: **{selection['selected']}**.", '',
             '| Model | OOF cluster AUROC |', '|---|---:|']
    for _,r in cv.sort_values('macro_auroc_8cl',ascending=False).iterrows():
        lines.append(f"| {r['model']} | {r.macro_auroc_8cl:.4f} |")
    lines += ['', '## Previously examined test set', '', '| Model | 8-cluster | 6-Far | McClish AUC0.1 | Within-HLA |', '|---|---:|---:|---:|---:|']
    for _,r in raw.iterrows():
        lines.append(f"| {r['model']} | {r.macro_auroc_8cl:.4f} | {r.macro_auroc_6far:.4f} | {r.mc_auc01_8cl:.4f} | {r.auroc_within:.4f} |")
    lines += ['', '## Interpretation limits', '',
              'The test set has informed previous experimental decisions. These are exploratory comparisons, not a new untouched validation.',
              'OOF blend ranks are computed within each validation fold. TabPFN uses 2 estimators per CV fold and 8 for the final fit, matching the existing protocol.',
              'The label LinearRank denotes an ensemble of logistic regression, random forest, histogram boosting and within-peptide difference ranking, not a purely linear model.',
              'The 4HeadBlend is descriptive only: it has no OOF selection score.',
              '`_residLen` is a within-test-peptide post-hoc diagnostic. Rank fusion uses the prediction batch distribution; it is not calibrated for single-sample deployment.',
              'Paired bootstrap intervals resample only eight clusters and are not adjusted for multiple comparisons.', '',
              '## Reproduction', '',
              'Run `bash src/run_final_3engine.sh`, then `env/tabpfn/bin/python src/finalize_3engine_report.py`.',
              'Inputs and hashes: `runs/final_3engine/data_audit.json`. Environment: `environment.json` in the same directory.',
              'The artifact provides reproducible training scripts and fixed-cohort predictions, not a serialized production inference service.']
    (ROOT / 'results/FINAL_3ENGINE_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(raw[['model','macro_auroc_8cl','macro_auroc_6far']].to_string(index=False))

if __name__ == '__main__':
    main()
