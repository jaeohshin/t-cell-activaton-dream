"""Validate the fixed cohort and feature schemas before final evaluation."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def main():
    ix = pd.read_csv(ROOT / 'data/structures/cplx_5k/index.csv')
    report = {'files': {}, 'checks': {}, 'scope': 'Existing structures only; no new folding'}
    all_ids = {}
    for engine, train, test in [
        ('af3', 'vdjdb_af3_mmseqs_train3139_features.csv', 'vdjdb_af3_test1858_mmseqs_features.csv'),
        ('pt2', 'vdjdb_pt2_train3139_features.csv', 'vdjdb_pt2_test1858_features.csv')]:
        frames = []
        for split, filename, n in [('train', train, 3139), ('test', test, 1857)]:
            p = ROOT / 'immrep25/results' / filename
            d = pd.read_csv(p)
            assert len(d) == n and d.complex_id.is_unique and d.complex_id.notna().all(), filename
            ids = set(d.complex_id)
            assert ids <= set(ix.loc[ix.split == split, 'complex_id']), filename
            values = d.drop(columns='complex_id').to_numpy(float)
            assert not np.isinf(values).any(), filename
            assert np.isfinite(values).any(axis=1).all(), filename
            all_ids[engine, split] = ids
            report['files'][filename] = {'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                'rows': len(d), 'columns': len(d.columns),
                'missing_fraction': float(np.isnan(values).mean()),
                'all_missing_columns': d.columns[1:][np.isnan(values).all(axis=0)].tolist()}
            frames.append(d)
        assert set(frames[0].columns) == set(frames[1].columns), engine
        assert not all_ids[engine, 'train'] & all_ids[engine, 'test']
    for split in ['train', 'test']:
        assert all_ids['af3', split] == all_ids['pt2', split]
    d = ix[ix.complex_id.isin(all_ids['af3','train'] | all_ids['af3','test'])]
    tr, te = d[d.split == 'train'], d[d.split == 'test']
    assert not set(tr.peptide) & set(te.peptide)
    assert tr.groupby('pep_cluster').cv_fold.nunique().max() == 1
    report['checks'] = {'engine_ids_equal': True, 'train_test_ids_disjoint': True,
        'train_test_peptides_disjoint': True, 'cv_clusters_disjoint': True,
        'excluded_index_ids': sorted(set(ix.complex_id) - set(d.complex_id))}
    for rel in ['data/processed/extra_3d_features_5k.csv', 'data/processed/physics_energy_5k.csv',
                'data/processed/shear_catchbond_5k.csv', 'data/processed/nma_features_5k.csv',
                'data/processed/tapas_iface_features_5k.csv']:
        p = ROOT / rel; f = pd.read_csv(p)
        assert f.complex_id.is_unique and set(d.complex_id) <= set(f.complex_id), rel
        report['files'][rel] = {'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'rows': len(f)}
    out = ROOT / 'runs/final_3engine/data_audit.json'
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
