"""
M18 -- Stratified 5,000-complex sampling & portable multi-GPU Boltz-2 bundle.

Design principles:
  1. Focus folding budget on hard negatives: pos : within-HLA = 1 : 2.
  2. Keep across-HLA negatives minimal (~8-10% monitoring budget for shortcut_gap).
  3. Cover all 14 unseen test peptides (edit distance >= 4 from train) and
     assign 5-fold unseen-cluster CV folds (grouped by epi_cluster) on train.
  4. Write portable YAML inputs with relative MSA paths (msa/<tag>.a3m), shard
     directories, and a multi-GPU runner script for local or remote GPU servers.

Outputs under data/structures/cplx_5k/:
  - index.csv
  - msa/*.a3m
  - yaml_all/*.yaml
  - shards/shard_{0..N-1}/*.yaml (symlinks)
  - run_boltz_5k.sh
"""
import argparse
import glob
import os
import shutil
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "/data/work/dream/src")
from build_dataset import lev  # noqa: E402
from common import load_data  # noqa: E402
from m13a_make_complex_inputs import (  # noqa: E402
    MSA_DIR,
    ROOT,
    load_germline,
    mhc_groove,
    run_thimble,
    trim_v_domain,
)

OUT_5K = f"{ROOT}/data/structures/cplx_5k"
PILOT_IDX = f"{ROOT}/data/structures/cplx/index.csv"
SEED = 42


def take_n(sub, n, rng):
    if n <= 0 or len(sub) == 0:
        return sub.iloc[[]]
    return sub.sample(min(n, len(sub)), random_state=int(rng.integers(0, 10 ** 9)))


def build_candidate_sample(tr, te, seed=SEED):
    rng = np.random.default_rng(seed)
    tr = tr[(tr.cdr3a != "") & (tr.cdr3b != "")].copy()
    te = te[(te.cdr3a != "") & (te.cdr3b != "")].copy()

    # Map each peptide to its true single-linkage epitope cluster from positives
    pep_to_cluster = (
        pd.concat([tr[tr.label == 1], te[te.label == 1]], ignore_index=True)
        .drop_duplicates("peptide")
        .set_index("peptide")["epi_cluster"]
        .to_dict()
    )
    tr["pep_cluster"] = tr.peptide.map(pep_to_cluster).fillna(tr.peptide)
    te["pep_cluster"] = te.peptide.map(pep_to_cluster).fillna(te.peptide)

    # ---- 1. Test set (~1,860 candidates across all 14 unseen test peptides)
    te_rows = []
    for pep, g in sorted(te.groupby("peptide"), key=lambda kv: kv[0]):
        pos_g = g[g.label == 1]
        wit_g = g[(g.label == 0) & (g.neg_type == "within")]
        acr_g = g[(g.label == 0) & (g.neg_type == "across")]
        if len(wit_g) == 0:
            # LTDEMIAQY, RAKFKQLL lack within-HLA test peptides; keep across for AUROC
            n_pos, n_wit, n_acr = 45, 0, 45
        elif len(pos_g) <= 30:
            # Rare NLVPMVATV single-aa variants (20-24 positives each): take all
            n_pos = len(pos_g)
            n_wit = min(len(wit_g), 2 * n_pos)
            n_acr = 5
        else:
            # Abundant test peptides: 1 : 2 pos:within + minimal across monitoring
            n_pos, n_wit, n_acr = 65, 130, 15
        te_rows.extend([
            take_n(pos_g, n_pos, rng),
            take_n(wit_g, n_wit, rng),
            take_n(acr_g, n_acr, rng),
        ])
    df_te_sub = pd.concat(te_rows, ignore_index=True)
    df_te_sub["cv_fold"] = -1

    # ---- 2. Train set (~3,340 candidates across diverse epi_clusters, 5-fold CV)
    # Assign train clusters to 5 unseen-cluster folds greedily by available capacity
    cl_stats = []
    for cl, g in tr.groupby("pep_cluster"):
        n_p = int((g.label == 1).sum())
        n_w = int(((g.label == 0) & (g.neg_type == "within")).sum())
        cap = min(n_p, n_w // 2) if n_w >= 2 else 0
        cl_stats.append((cl, n_p, n_w, cap))
    cl_df = pd.DataFrame(cl_stats, columns=["cluster", "n_pos", "n_within", "cap"])
    cl_df = cl_df[cl_df.cap >= 4].sort_values(["cap", "n_pos"], ascending=False).reset_index(drop=True)

    # Use top 90 diverse clusters (covers broad HLA/peptide diversity without mega-cluster skew)
    chosen_clusters = cl_df.head(90).copy()
    fold_loads = [0] * 5
    cluster_fold = {}
    for row in chosen_clusters.itertuples(index=False):
        f = int(np.argmin(fold_loads))
        cluster_fold[row.cluster] = f
        fold_loads[f] += min(16, row.cap)

    tr_rows = []
    for row in chosen_clusters.itertuples(index=False):
        g = tr[tr.pep_cluster == row.cluster]
        pos_g = g[g.label == 1]
        wit_g = g[(g.label == 0) & (g.neg_type == "within")]
        acr_g = g[(g.label == 0) & (g.neg_type == "across")]
        # Target ~15 pos + 30 within + 3 across per cluster (adjusted for smaller clusters)
        n_pos = min(15, row.cap)
        n_wit = min(len(wit_g), 2 * n_pos)
        n_acr = min(len(acr_g), max(1, n_pos // 5))
        sub = pd.concat([
            take_n(pos_g, n_pos, rng),
            take_n(wit_g, n_wit, rng),
            take_n(acr_g, n_acr, rng),
        ], ignore_index=True)
        sub["cv_fold"] = cluster_fold[row.cluster]
        tr_rows.append(sub)
    df_tr_sub = pd.concat(tr_rows, ignore_index=True)

    cand = pd.concat([df_te_sub, df_tr_sub], ignore_index=True)
    cand = cand.drop_duplicates(subset=["clone_id", "peptide", "hla", "label"]).reset_index(drop=True)
    return cand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=5000)
    ap.add_argument("--n-shards", type=int, default=4)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    os.makedirs(OUT_5K, exist_ok=True)
    os.makedirs(f"{OUT_5K}/msa", exist_ok=True)
    os.makedirs(f"{OUT_5K}/yaml_all", exist_ok=True)

    tr, te = load_data()
    cand = build_candidate_sample(tr, te, seed=args.seed)
    print(f"[m18] initial candidates: {len(cand)} "
          f"(test={(cand.split=='test').sum()}, train={(cand.split=='train').sum()})")

    # ---- Build full V-domains via thimble
    tcr_cols = ["va", "ja", "cdr3a", "vb", "jb", "cdr3b"]
    uq = cand[tcr_cols].drop_duplicates().reset_index(drop=True)
    uq["TCR_name"] = [f"T{i:05d}" for i in range(len(uq))]
    th_in = uq.rename(columns={
        "va": "TRAV", "ja": "TRAJ", "cdr3a": "TRA_CDR3",
        "vb": "TRBV", "jb": "TRBJ", "cdr3b": "TRB_CDR3",
    })
    print(f"[m18] running thimble on {len(uq)} unique TCRs ...", flush=True)
    th = run_thimble(th_in, OUT_5K).set_index("TCR_name")
    germ = load_germline()
    groove = mhc_groove()

    uq = uq.set_index("TCR_name")
    vdom = {}
    nfail = 0
    for name, row in uq.iterrows():
        if name not in th.index:
            nfail += 1
            continue
        r = th.loc[name]
        if not isinstance(r.get("TRA_aa", None), str) or not isinstance(r.get("TRB_aa", None), str):
            nfail += 1
            continue
        a = trim_v_domain(r["TRA_aa"], row["va"], str(r.get("TRAC", "TRAC*01")), germ)
        b = trim_v_domain(r["TRB_aa"], row["vb"], str(r.get("TRBC", "TRBC1*01")), germ)
        if 60 < len(a) < 160 and 60 < len(b) < 170 and row["cdr3a"] in a and row["cdr3b"] in b:
            vdom[name] = (a, b)
        else:
            nfail += 1
    print(f"[m18] valid V domains: {len(vdom)}/{len(uq)} ({nfail} failed)")

    key2name = {tuple(r[c] for c in tcr_cols): n for n, r in uq.iterrows()}

    # Map HLA tag -> source MSA, copy one representative per HLA into cplx_5k/msa/
    src_msa_for = {}
    for f in glob.glob(f"{MSA_DIR}/*.a3m"):
        tag = os.path.basename(f).split("__")[0]
        src_msa_for.setdefault(tag, f)

    valid_rows = []
    for _, r in cand.iterrows():
        nm = key2name.get(tuple(r[c] for c in tcr_cols))
        if nm not in vdom:
            continue
        hkey = ":".join(r.hla.replace("HLA-", "").split(":")[:2])
        m = groove.get(hkey)
        if m is None:
            continue
        a, b = vdom[nm]
        valid_rows.append((r, a, b, m))

    # Trim train proportionally if above args.target while keeping all valid test rows
    rng = np.random.default_rng(args.seed + 1)
    te_valid = [x for x in valid_rows if x[0].split == "test"]
    tr_valid = [x for x in valid_rows if x[0].split == "train"]
    if len(te_valid) + len(tr_valid) > args.target:
        keep_tr = max(0, args.target - len(te_valid))
        keep_idx = sorted(rng.choice(len(tr_valid), size=keep_tr, replace=False))
        tr_valid = [tr_valid[i] for i in keep_idx]
    final_rows = te_valid + tr_valid

    # Link/cross-reference any existing 741 pilot complexes
    pilot_map = {}
    if os.path.exists(PILOT_IDX):
        pix = pd.read_csv(PILOT_IDX)
        for pr in pix.itertuples(index=False):
            pilot_map[(pr.clone_id, pr.peptide, pr.hla, int(pr.label))] = pr.complex_id

    # Clean old yaml_all / shards if regenerating
    for d in (f"{OUT_5K}/yaml_all", f"{OUT_5K}/shards"):
        if os.path.exists(d):
            shutil.rmtree(d)
    os.makedirs(f"{OUT_5K}/yaml_all", exist_ok=True)
    for s in range(args.n_shards):
        os.makedirs(f"{OUT_5K}/shards/shard_{s}", exist_ok=True)

    copied_msas = set()
    idx = []
    for i, (r, a, b, m) in enumerate(final_rows):
        cid = f"C5_{i:05d}"
        tag = r.hla.replace("*", "_").replace(":", "_")
        src_msa = src_msa_for.get(tag)
        if src_msa is not None:
            rel_msa = f"msa/{tag}.a3m"
            dst_msa = f"{OUT_5K}/{rel_msa}"
            if tag not in copied_msas:
                shutil.copy2(src_msa, dst_msa)
                copied_msas.add(tag)
        else:
            rel_msa = "empty"

        y = [
            "version: 1",
            "sequences:",
            f"  - protein:\n      id: A\n      sequence: {a}\n      msa: empty",
            f"  - protein:\n      id: B\n      sequence: {b}\n      msa: empty",
            f"  - protein:\n      id: M\n      sequence: {m}\n      msa: {rel_msa}",
            f"  - protein:\n      id: P\n      sequence: {r.peptide}\n      msa: empty",
        ]
        ypath = f"{OUT_5K}/yaml_all/{cid}.yaml"
        with open(ypath, "w") as fh:
            fh.write("\n".join(y) + "\n")
        shard_id = i % args.n_shards
        os.symlink(f"../../yaml_all/{cid}.yaml", f"{OUT_5K}/shards/shard_{shard_id}/{cid}.yaml")

        idx.append(dict(
            complex_id=cid,
            clone_id=r.clone_id,
            peptide=r.peptide,
            pep_cluster=r.pep_cluster,
            hla=r.hla,
            label=int(r.label),
            neg_type=r.neg_type,
            split=r.split,
            cv_fold=int(r.cv_fold),
            pilot_complex_id=pilot_map.get((r.clone_id, r.peptide, r.hla, int(r.label)), ""),
            cdr3a=r.cdr3a, cdr3b=r.cdr3b, va=r.va, vb=r.vb,
            a_seq=a, b_seq=b, mhc_seq=m,
            a_cdr3_start=a.find(r.cdr3a), a_cdr3_end=a.find(r.cdr3a) + len(r.cdr3a),
            b_cdr3_start=b.find(r.cdr3b), b_cdr3_end=b.find(r.cdr3b) + len(r.cdr3b),
            n_res=len(a) + len(b) + len(m) + len(r.peptide),
        ))

    ix = pd.DataFrame(idx)
    ix.to_csv(f"{OUT_5K}/index.csv", index=False)

    # Write portable multi-GPU Boltz-2 runner script
    runner = f"""#!/bin/bash
# Portable Boltz-2 runner for the 5,000-complex bundle (run from data/structures/cplx_5k).
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash run_boltz_5k.sh 10         # shard 10, full quality (r=3, s=200)
#   FAST=1 CUDA_VISIBLE_DEVICES=0 bash run_boltz_5k.sh 0   # shard 0, fast mode (r=2, s=100)
#   ALL=1 CUDA_VISIBLE_DEVICES=0 bash run_boltz_5k.sh      # single GPU over yaml_all
set -euo pipefail
cd "$(dirname "$0")"
if [[ -z "${{BOLTZ_BIN:-}}" ]]; then
  if [[ -x "/data/work/dream/env/boltz/bin/boltz" ]]; then
    BOLTZ_BIN="/data/work/dream/env/boltz/bin/boltz"
  elif [[ -x "/home/jaeohshin/miniforge3/bin/boltz" ]]; then
    BOLTZ_BIN="/home/jaeohshin/miniforge3/bin/boltz"
  elif [[ -x "/home/jaeohshin/miniforge3/envs/boltz/bin/boltz" ]]; then
    BOLTZ_BIN="/home/jaeohshin/miniforge3/envs/boltz/bin/boltz"
  else
    BOLTZ_BIN="$(command -v boltz)"
  fi
fi
RECYCLE="${{RECYCLE:-3}}"
STEPS="${{STEPS:-200}}"
if [[ "${{FAST:-0}}" == "1" ]]; then
  RECYCLE=2
  STEPS=100
fi
if [[ "${{ALL:-0}}" == "1" ]]; then
  INP="yaml_all"
  OUT="out"
else
  SHARD="${{1:-${{SLURM_ARRAY_TASK_ID:-0}}}}"
  INP="shards/shard_${{SHARD}}"
  OUT="out_shard_${{SHARD}}"
fi
echo "[boltz-5k] host=$(hostname) boltz=$BOLTZ_BIN input=$INP out=$OUT recycling=$RECYCLE sampling_steps=$STEPS"
exec "$BOLTZ_BIN" predict "$INP" --out_dir "$OUT" \\
  --recycling_steps "$RECYCLE" --sampling_steps "$STEPS" \\
  --diffusion_samples 5 --output_format pdb --write_full_pae --num_workers 2
"""
    runner_path = f"{OUT_5K}/run_boltz_5k.sh"
    with open(runner_path, "w") as fh:
        fh.write(runner)
    os.chmod(runner_path, 0o755)

    # Audit split edit distance (train <-> test and across CV folds)
    tr_peps = sorted(ix[ix.split == "train"].peptide.unique())
    te_peps = sorted(ix[ix.split == "test"].peptide.unique())
    worst_te = min(lev(a, b, cap=4) for a in te_peps for b in tr_peps)

    print(f"\n[m18] built {len(ix)} complexes -> {OUT_5K}/index.csv ({len(copied_msas)} MSA files)")
    print(ix.groupby(["split", "neg_type"]).size().to_string())
    print(f"[m18] test peptides={len(te_peps)}, train peptides={len(tr_peps)}, "
          f"train clusters={ix[ix.split=='train'].pep_cluster.nunique()}")
    print(f"[m18] min Levenshtein(test, train) = {worst_te} (>=4 required)")
    print(f"[m18] pilot overlap = {(ix.pilot_complex_id != '').sum()} complexes")
    print(f"[m18] train CV fold sizes:\n{ix[ix.split=='train'].groupby(['cv_fold','neg_type']).size().unstack(fill_value=0)}")


if __name__ == "__main__":
    main()

