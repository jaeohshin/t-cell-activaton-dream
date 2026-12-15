"""Offline BATCAVE inventory; no activity threshold or inferred sequences.

Uses stdlib OOXML reading for the pinned single-sheet source workbooks.
Formula values are accepted only when a cached value is present.
"""
import csv
import hashlib
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/batcave'
OUT = ROOT / 'results/batcave'
NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
MISSING = {'', 'NA', 'N/A', 'NAN', 'NONE', 'NULL'}

def present(x):
    return str(x).strip().upper() not in MISSING

def numeric(x):
    try:
        return math.isfinite(float(x))
    except (ValueError, TypeError):
        return False

def xlsx_rows(path):
    with zipfile.ZipFile(path) as z:
        wb = ET.fromstring(z.read('xl/workbook.xml'))
        assert len(wb.findall('m:sheets/m:sheet', NS)) == 1
        strings = []
        if 'xl/sharedStrings.xml' in z.namelist():
            strings = [''.join(t.text or '' for t in n.findall('.//m:t', NS))
                       for n in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si', NS)]
        table = []
        for row in ET.fromstring(z.read('xl/worksheets/sheet1.xml')).findall('m:sheetData/m:row', NS):
            values = {}
            for c in row:
                col = re.match('[A-Z]+', c.attrib['r']).group()
                v = c.find('m:v', NS)
                if c.find('m:f', NS) is not None and v is None:
                    raise ValueError('Uncached formula: ' + c.attrib['r'])
                val = v.text if v is not None and v.text is not None else ''
                if c.get('t') == 's':
                    val = strings[int(val)]
                elif c.get('t') == 'inlineStr':
                    val = ''.join(t.text or '' for t in c.findall('.//m:t', NS))
                values[col] = val.strip()
            table.append(values)
        headers = table[0]
        return [{name: row.get(col, '') for col, name in headers.items()}
                for row in table[1:] if any(present(v) for v in row.values())]

def write_csv(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j-1] + (x != y)))
        prev = cur
    return prev[-1]

def stats(rows):
    return dict(rows=len(rows), tcr_names=len({r['tcr'] for r in rows}),
                index_peptides=len({r['index_peptide'] for r in rows}),
                activity_numeric=sum(numeric(r['peptide_activity']) for r in rows),
                paired_cdr3=sum(r['has_paired_cdr3'] for r in rows),
                paired_variable_sequences=sum(r['has_paired_variable_sequences'] for r in rows),
                mhc_annotation=sum(present(r['mhc']) for r in rows),
                activity_mhc_variable_sequences=sum(r['sequence_candidate'] for r in rows),
                kd_matched_rows=sum(r['kd_records'] > 0 for r in rows),
                kd_uncensored_unique_rows=sum(r['kd_uncensored_unique'] for r in rows))

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((DATA / 'source_manifest.json').read_text())
    for entry in manifest['files']:
        b = (DATA / 'raw' / entry['path']).read_bytes()
        assert hashlib.sha1(b'blob ' + str(len(b)).encode() + b'\0' + b).hexdigest() == entry['sha']
    kd_path = next((DATA/'raw').rglob('tcr_pmhc_kd.xlsx'))
    kd = xlsx_rows(kd_path)
    kd_index = defaultdict(list)
    key = lambda r: (r['tcr'], r['index_peptide'], r['peptide'])
    for r in kd:
        kd_index[key(r)].append(r)
    rows = []
    for cls in ['I', 'II']:
        p = next((DATA/'raw').rglob(f'TCR_pMHC{cls}_mutational_scan_database.xlsx'))
        for i, r in enumerate(xlsx_rows(p), 2):
            r.update(source_file=p.name, source_excel_row=i, mhc_class=cls)
            r['has_paired_cdr3'] = all(present(r[c]) for c in ['cdr3a', 'cdr3b'])
            for c in ['va', 'vb']:
                r[c + '_normalized'] = re.sub(r'\s+', '', r[c]).upper()
            # Conservative syntax check; not a biological completeness guarantee.
            r['has_paired_variable_sequences'] = all(
                len(r[c + '_normalized']) >= 80 and re.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+', r[c + '_normalized']) is not None
                for c in ['va', 'vb'])
            r['sequence_candidate'] = bool(r['has_paired_variable_sequences'] and
                present(r['mhc']) and numeric(r['peptide_activity']))
            matches = kd_index.get(key(r), [])
            r['kd_records'] = len(matches)
            r['kd_uncensored_unique'] = bool(len(matches) == 1 and
                numeric(matches[0]['Kd']) and float(matches[0]['Kd']) > 0 and
                matches[0]['Kd_is_greater'] == '0')
            r['kd_value_source_units'] = matches[0]['Kd'] if len(matches) == 1 else ''
            r['kd_is_greater'] = matches[0]['Kd_is_greater'] if len(matches) == 1 else ''
            r['kd_unit'] = 'M' if matches else ''
            r['kd_provenance'] = (('source_supplement_table' if r['tcr']=='868Z11' else
                'digitized_ddg_converted_at_298K' if r['tcr']=='TIL1383I' else
                'mixed_table_and_digitized_ddg_row_provenance_unresolved') if matches else '')
            rows.append(r)
    # Provisional leakage groups: connected components of index edit distance <=2.
    indices = sorted({r['index_peptide'] for r in rows})
    parents = {p:p for p in indices}
    def find(p):
        while parents[p] != p:
            p = parents[p]
        return p
    edges = []
    for i, a in enumerate(indices):
        for b in indices[i+1:]:
            d = distance(a, b)
            if d <= 2:
                parents[find(b)] = find(a)
                edges.append(dict(index_a=a, index_b=b, edit_distance=d))
    roots = sorted({find(p) for p in indices})
    groups = {p:f'EP{roots.index(find(p))+1:02d}' for p in indices}
    for r in rows:
        r['index_group_ed2_provisional'] = groups[r['index_peptide']]
    summary = {'commit':manifest['commit'], 'total':stats(rows),
               'by_mhc_class':{c:stats([r for r in rows if r['mhc_class']==c]) for c in ['I','II']},
               'kd_source_rows':len(kd), 'kd_source_tcr_names':sorted({r['tcr'] for r in kd}),
               'kd_duplicate_keys':sum(len(v)>1 for v in kd_index.values()),
               'kd_unmatched_keys':len(set(kd_index)-{key(r) for r in rows}),
               'duplicate_tcr_index_peptide_mhc_keys':sum(v-1 for v in Counter(
                   (*key(r),r['mhc']) for r in rows).values()),
               'provisional_index_groups_ed2':len(roots),
               'species':dict(Counter(r['tcr_source_organism'].lower() for r in rows)),
               'kd_provenance_counts':dict(Counter(r['kd_provenance'] for r in rows if r['kd_records'])),
               'limits':['KD is in M per author plotting code; assay/construct comparability still requires review.',
                         'MHC annotation is not a resolved MHC sequence.',
                         'Variable sequence syntax is not a complete construct audit.',
                         'No activation binary threshold has been assigned.',
                         'Index groups are provisional; no evaluation folds are frozen.']}
    write_csv('activation_inventory.csv', rows)
    write_csv('kd_source.csv', kd)
    write_csv('index_similarity_edges.csv', edges)
    write_csv('index_groups.csv', [dict(index_peptide=p, group=groups[p]) for p in indices])
    for field, filename in [('assay','by_assay.csv'), ('tcr','by_tcr.csv')]:
        write_csv(filename, [{field:v, **stats([r for r in rows if r[field]==v])}
                             for v in sorted({r[field] for r in rows})])
    write_csv('sequence_candidates.csv', [r for r in rows if r['sequence_candidate']])
    write_csv('kd_matched_activation.csv', [r for r in rows if r['kd_records']])
    (OUT/'audit_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
