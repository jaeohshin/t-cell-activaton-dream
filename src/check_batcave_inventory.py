"""Independent join checks and descriptive KD baseline (not model validation)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/batcave'

def main():
    d = pd.read_csv(OUT/'activation_inventory.csv', keep_default_na=False)
    fig = pd.read_csv(ROOT/'data/batcave/raw/results_batman/paper_figures/figure_1/1e/raw_data_fig_1e.csv')
    keys = ['tcr','index_peptide','peptide']
    joined = d.merge(fig, on=keys, suffixes=('_db','_fig'), how='inner')
    assert len(joined) == 432
    assert np.allclose(joined.kd_value_source_units.astype(float), joined.Kd.astype(float))
    # The author's figure uses separately prepared activity values; record rather than assume equality.
    activity_agreement = np.isclose(joined.peptide_activity_db.astype(float),
                                    joined.peptide_activity_fig.astype(float))
    maxima = d.groupby('tcr').peptide_activity.max()
    normalized = joined.peptide_activity_db.astype(float) / joined.tcr.map(maxima).astype(float)
    assert np.allclose(normalized, joined.peptide_activity_fig.astype(float))
    exact = d[d.kd_uncensored_unique].copy()
    summaries = []
    for tcr, g in exact.groupby('tcr'):
        x = -np.log10(g.kd_value_source_units.astype(float))
        y = g.peptide_activity.astype(float)
        rho = float(spearmanr(x, y).statistic) if x.nunique()>1 and y.nunique()>1 else None
        summaries.append(dict(tcr=tcr, n=len(g), spearman_negative_log_kd_vs_activity=rho,
                              activity_min=y.min(), activity_max=y.max(),
                              assay=g.assay.iloc[0], mhc=g.mhc.iloc[0],
                              kd_provenance=g.kd_provenance.iloc[0]))
    pd.DataFrame(summaries).to_csv(OUT/'kd_descriptive_spearman.csv',index=False)
    candidates = d[d.sequence_candidate]
    # Identity-level audit, not homology or structure-training contamination audit.
    train = pd.read_csv(ROOT/'data/processed/vdjdb_train_3139.csv',keep_default_na=False)
    def receptor(r):
        return (str(r.cdr3a).strip(),str(r.cdr3b).strip())
    train_receptors = {receptor(r) for r in train.itertuples()}
    train_pairs = {(*receptor(r),r.peptide) for r in train.itertuples()}
    d['overlap_train_cdr3_pair'] = [receptor(r) in train_receptors for r in d.itertuples()]
    d['overlap_train_cdr3_pair_peptide'] = [(*receptor(r),r.peptide) in train_pairs for r in d.itertuples()]
    d[['tcr','peptide','index_peptide','overlap_train_cdr3_pair','overlap_train_cdr3_pair_peptide']].to_csv(OUT/'vdjdb_train_overlap.csv',index=False)
    # A clone must not silently receive inconsistent sequence/assay identity.
    conflicts = []
    for (tcr, pmid), g in d.groupby(['tcr','pmid']):
        for col in ['va_normalized','vb_normalized','cdr3a','cdr3b','mhc','assay']:
            vals = sorted({str(v) for v in g[col] if str(v).upper() not in {'','NA','NAN'}})
            if len(vals)>1:
                conflicts.append(dict(tcr=tcr,pmid=str(pmid),field=col,n_values=len(vals)))
    report = dict(author_figure_join_rows=len(joined), kd_value_agreement=True,
                  author_max_normalized_activity_agreement=True,
                  activity_values_agree=int(activity_agreement.sum()),
                  activity_values_differ=int((~activity_agreement).sum()),
                  sequence_candidate_rows=len(candidates),
                  sequence_candidate_tcrs=int(candidates.tcr.nunique()),
                  sequence_candidate_indices=int(candidates.index_peptide.nunique()),
                  kd_and_sequence_rows=int((d.sequence_candidate & d.kd_uncensored_unique).sum()),
                  identity_conflicts=conflicts,
                  train_cdr3_pair_overlap_rows=int(d.overlap_train_cdr3_pair.sum()),
                  train_cdr3_pair_peptide_overlap_rows=int(d.overlap_train_cdr3_pair_peptide.sum()),
                  caveat='Spearman uses uncensored unique source KD only; no cross-assay pooling, no model training, no activation classification.')
    (OUT/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    print(pd.DataFrame(summaries).to_string(index=False))

if __name__ == '__main__':
    main()
