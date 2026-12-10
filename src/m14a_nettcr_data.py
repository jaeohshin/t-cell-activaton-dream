"""
M14 stage 1 -- put our benchmark into NetTCR-2.2's official input format.

NetTCR-2.2 (Nielsen lab) is trained on all six CDR loops, not just CDR3:
columns A1,A2,A3,B1,B2,B3,peptide,allele,binder,partition.
Our VDJdb-derived benchmark has CDR3 and V/J gene calls but no CDR1/CDR2,
so we derive CDR1/CDR2 from the germline V region.

Method: NetTCR-2.2 ships `nettcr_2_2_full_dataset_full_len_tcr.csv`, which gives
full-length TCR chains together with the exact CDR1/CDR2 substrings and their
offsets. CDR1/CDR2 are germline (V-gene) encoded, so for any chain that carries
the same V gene the framework stretch immediately preceding CDR1 is identical.
We build a lookup  FR1-tail(15 aa) -> (CDR1, CDR2)  from their file, and apply
it to the full-length chains we reconstructed with stitchr (m13a). That keeps
the loop definitions exactly NetTCR's own, with no re-numbering by us.

Writes external/NetTCR-2.2/our_data/{train,val,test}.csv
"""
import os, sys, subprocess
import numpy as np
import pandas as pd

sys.path.insert(0, "/data/work/dream/src")
ROOT = "/data/work/dream"
NET = f"{ROOT}/external/NetTCR-2.2"
FULLLEN = f"{NET}/data/nettcr_2_2_full_dataset_full_len_tcr.csv"
OUTDIR = f"{NET}/our_data"
PYBIN = "/data/work/chemeleon-admet/env/bin"
K = 15          # length of the FR1 tail used as the V-gene key


def build_cdr_lookup():
    d = pd.read_csv(FULLLEN)
    look = {}
    for chain, c1, c2 in (("TRA_aa", "A1", "A2"), ("TRB_aa", "B1", "B2")):
        s_col = f"{c1}_start"
        sub = d[[chain, s_col, c1, c2]].dropna().drop_duplicates()
        for seq, s, cdr1, cdr2 in sub.itertuples(index=False):
            s = int(s)
            if s < K:
                continue
            key = (chain[:3], seq[s - K:s])
            if key not in look:
                look[key] = (cdr1, cdr2)
    return look


def run_thimble(tcrs, workdir):
    cols = ["TCR_name", "TRAV", "TRAJ", "TRA_CDR3", "TRBV", "TRBJ", "TRB_CDR3",
            "TRAC", "TRBC", "TRA_leader", "TRB_leader", "Linker", "Link_order",
            "TRA_5_prime_seq", "TRA_3_prime_seq", "TRB_5_prime_seq", "TRB_3_prime_seq"]
    t = tcrs.copy()
    for c in cols:
        if c not in t.columns:
            t[c] = ""
    os.makedirs(workdir, exist_ok=True)
    inp, outp = f"{workdir}/th_in.tsv", f"{workdir}/th_out.tsv"
    t[cols].to_csv(inp, sep="\t", index=False)
    env = dict(os.environ, PATH=f"{PYBIN}:{os.environ['PATH']}")
    subprocess.run([f"{PYBIN}/thimble", "-i", inp, "-o", outp, "-r", "ab", "-s", "HUMAN"],
                   capture_output=True, text=True, env=env, cwd=workdir)
    return pd.read_csv(outp, sep="\t")


def main():
    from common import load_data, seen_val_split
    os.makedirs(OUTDIR, exist_ok=True)
    look = build_cdr_lookup()
    print(f"[m14a] CDR1/2 lookup: {len(look)} V-gene keys")

    tr, te = load_data()
    both = pd.concat([tr.assign(_s="train"), te.assign(_s="test")], ignore_index=True)

    tcr_cols = ["va", "ja", "cdr3a", "vb", "jb", "cdr3b"]
    uq = both[tcr_cols].dropna().drop_duplicates().reset_index(drop=True)
    uq["TCR_name"] = [f"N{i:06d}" for i in range(len(uq))]
    print(f"[m14a] {len(uq)} unique TCRs -> thimble")
    th = run_thimble(uq.rename(columns={"va": "TRAV", "ja": "TRAJ", "cdr3a": "TRA_CDR3",
                                        "vb": "TRBV", "jb": "TRBJ", "cdr3b": "TRB_CDR3"}),
                     f"{ROOT}/data/processed/nettcr_th")
    th = th.set_index("TCR_name")

    rows, miss = {}, 0
    for nm, r in uq.set_index("TCR_name").iterrows():
        if nm not in th.index:
            miss += 1
            continue
        t = th.loc[nm]
        out = {}
        ok = True
        for tag, chain, cc in (("A", "TRA_aa", ("A1", "A2")), ("B", "TRB_aa", ("B1", "B2"))):
            seq = t.get(chain)
            if not isinstance(seq, str):
                ok = False
                break
            hit = None
            for i in range(20, min(len(seq), 90)):
                key = (chain[:3], seq[i - K:i])
                if key in look:
                    hit = look[key]
                    break
            if hit is None:
                ok = False
                break
            out[cc[0]], out[cc[1]] = hit
        if not ok:
            miss += 1
            continue
        rows[tuple(r[c] for c in tcr_cols)] = out
    print(f"[m14a] CDR1/2 resolved for {len(rows)} TCRs ({miss} unresolved, "
          f"{100*len(rows)/max(len(uq),1):.1f}% coverage)")

    def to_net(df):
        keys = [tuple(x) for x in df[tcr_cols].to_numpy()]
        m = [rows.get(k) for k in keys]
        keep = [i for i, x in enumerate(m) if x is not None]
        d = df.iloc[keep].copy()
        for col in ("A1", "A2", "B1", "B2"):
            d[col] = [m[i][col] for i in keep]
        # NetTCR-2.2 strips the conserved C (start) and F/W (end) of CDR3
        d["A3"] = d.cdr3a.str.replace(r"^C", "", regex=True).str.replace(r"[FW]$", "", regex=True)
        d["B3"] = d.cdr3b.str.replace(r"^C", "", regex=True).str.replace(r"[FW]$", "", regex=True)
        d["allele"] = d.hla
        d["binder"] = d.label.astype(int)
        return d

    # NetTCR-2.2's input tensors are padded to fixed lengths taken from their own
    # training data; rows longer than that cannot be encoded. Filter, don't re-pad,
    # so the published architecture is left exactly as it is.
    LIMITS = dict(A1=7, A2=8, A3=22, B1=6, B2=7, B3=23, peptide=12)

    def length_filter(d):
        m = np.ones(len(d), dtype=bool)
        for col, L in LIMITS.items():
            m &= d[col].str.len().to_numpy() <= L
        return d[m]

    fitm, valm = seen_val_split(tr)
    out_cols = ["A1", "A2", "A3", "B1", "B2", "B3", "peptide", "allele", "binder", "partition"]
    tr_fit, tr_val = to_net(tr[fitm]), to_net(tr[valm])
    te_n = to_net(te)
    n0 = (len(tr_fit), len(tr_val), len(te_n))
    tr_fit, tr_val, te_n = length_filter(tr_fit), length_filter(tr_val), length_filter(te_n)
    print(f"[m14a] length filter kept {len(tr_fit)}/{n0[0]} train, "
          f"{len(tr_val)}/{n0[1]} val, {len(te_n)}/{n0[2]} test")
    for d in (tr_fit, tr_val, te_n):
        d["partition"] = 1
    tr_fit[out_cols].to_csv(f"{OUTDIR}/train.csv", index=False)
    tr_val[out_cols].to_csv(f"{OUTDIR}/val.csv", index=False)
    te_n[out_cols + ["neg_type"]].to_csv(f"{OUTDIR}/test.csv", index=False)
    te_n.to_csv(f"{OUTDIR}/test_full.csv", index=False)
    print(f"[m14a] train {len(tr_fit)}  val(seen) {len(tr_val)}  test(unseen) {len(te_n)}")
    print(f"[m14a] example row:\n{tr_fit[out_cols].head(2).to_string()}")


if __name__ == "__main__":
    main()
