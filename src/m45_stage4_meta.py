"""
Stage 4 prep: build the metadata table the three feature extractors need.

Takes data/immrep25/stage3/stage3_7900.csv and emits stage4_meta.csv with the
CDR3 index columns the AF3/PT2/Boltz extractors expect.

The `label` column is dropped on purpose. The 16 sealed peptides are not to be
opened until stage 6 (docs/08 section 8.3), and feature extraction has no use
for the label, so the simplest guarantee that extraction cannot read it is for
the label not to be in the file extraction reads.

CDR3 index convention, verified against all 1,000 pilot rows and matching
m13a_make_complex_inputs.py:253 and m18_make_5k_inputs.py:269:
    start = trimmed.find(cdr3)
    end   = start + len(cdr3)
"""
import sys
import pandas as pd

SRC = "data/immrep25/stage3/stage3_7900.csv"
OUT = "data/immrep25/stage3/stage4_meta.csv"
FORBIDDEN = {"label"}


def main():
    df = pd.read_csv(SRC)
    assert len(df) == 7900, len(df)
    assert df.pair_id.is_unique

    m = pd.DataFrame({
        "pair_id": df.pair_id,
        "complex_id": df.pair_id,          # PT2/Boltz extractors key on complex_id
        "peptide": df.peptide,
        "hla": df.hla,
        "tcra_trimmed": df.tcra_trimmed,
        "tcrb_trimmed": df.tcrb_trimmed,
        "tcra_cdr3": df.tcra_cdr3,
        "tcrb_cdr3": df.tcrb_cdr3,
        "hla_trimmed": df.hla_trimmed,
    })
    m["a_cdr3_start"] = [t.find(c) for t, c in zip(m.tcra_trimmed, m.tcra_cdr3)]
    m["a_cdr3_end"] = m.a_cdr3_start + m.tcra_cdr3.str.len()
    m["b_cdr3_start"] = [t.find(c) for t, c in zip(m.tcrb_trimmed, m.tcrb_cdr3)]
    m["b_cdr3_end"] = m.b_cdr3_start + m.tcrb_cdr3.str.len()

    missing = m[(m.a_cdr3_start < 0) | (m.b_cdr3_start < 0)]
    if len(missing):
        print(f"[m45] CDR3 not found inside trimmed chain for {len(missing)} rows:")
        print(missing[["pair_id", "tcra_cdr3", "tcrb_cdr3"]].head().to_string())
        sys.exit(1)

    leaked = FORBIDDEN & set(m.columns)
    if leaked:
        sys.exit(f"[m45] refusing to write: sealed column(s) present: {leaked}")

    m.to_csv(OUT, index=False)
    print(f"[m45] {len(m)} rows, {m.shape[1]} cols -> {OUT}")
    print(f"[m45] label column present in source: {'label' in df.columns}; in output: {'label' in m.columns}")
    print(f"[m45] a_cdr3 span median {int((m.a_cdr3_end - m.a_cdr3_start).median())}, "
          f"b_cdr3 span median {int((m.b_cdr3_end - m.b_cdr3_start).median())}")


if __name__ == "__main__":
    main()
