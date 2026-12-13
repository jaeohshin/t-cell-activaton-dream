"""
Extract TAPAS & confidence features from Boltz-2 Full-MMseqs2-MSA (TCRa+TCRb+MHC)
on the identical 100 VDJdb test complexes and run a strict 4-way consistency comparison:
  1. Boltz-2 (HLA-only MSA, original cplx_5k)
  2. Boltz-2 (Full MMseqs2 MSA: A, B, M)
  3. AF3 (Full MMseqs2 MSA, no templates)
  4. AF3 (Jackhmmer MSA + paired + templates)

Writes:
  - immrep25/results/vdjdb_boltz_fullmsa100_features.csv
  - results/vdjdb_100_4way_consistency.csv
"""
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/data/work/dream/src")
import m31_tapas_interface_features as m31  # noqa: E402
from common import RESULTS, auc01  # noqa: E402
from evaluate_100_3way_and_stacking import eval_4p, get_m32b_boltz_preds_on_100, rank_norm  # noqa: E402

ROOT = "/data/work/dream"
PRED_FULL = f"{ROOT}/data/structures/boltz_fullmsa_100/predictions"
META_100 = f"{ROOT}/data/processed/vdjdb_af3_100.csv"
BOLTZ_HLA_TAPAS = f"{ROOT}/data/processed/tapas_iface_features_5k.csv"
BOLTZ_HLA_EXT = f"{ROOT}/data/processed/extra_3d_features_5k.csv"
AF3_MM = f"{ROOT}/immrep25/results/vdjdb_af3_100_mmseqs_features.csv"
AF3_JK = f"{ROOT}/immrep25/results/vdjdb_af3_100_features.csv"
OUT_FE = f"{ROOT}/immrep25/results/vdjdb_boltz_fullmsa100_features.csv"
OUT_CMP = f"{RESULTS}/vdjdb_100_4way_consistency.csv"


def _init_worker(pred_dir):
    m31.PRED = pred_dir


def _extract_full(row_tuple):
    cid, a_s, a_e, b_s, b_e = row_tuple
    out = m31.process_complex((cid, a_s, a_e, b_s, b_e))
    # Also extract iptm / confidence_score / complex_ipde / pair_chains_iptm
    cdir = f"{PRED_FULL}/{cid}"
    confs, iptms, ipdes, pci_means = [], [], [], []
    for m in range(5):
        cj = f"{cdir}/confidence_{cid}_model_{m}.json"
        if not os.path.exists(cj):
            continue
        d = json.load(open(cj))
        confs.append(float(d.get("confidence_score", np.nan)))
        iptms.append(float(d.get("iptm", np.nan)))
        ipdes.append(float(d.get("complex_ipde", np.nan)))
        pc = d.get("pair_chains_iptm", {})
        # chains 0=A, 1=B, 2=M, 3=P
        try:
            vals = []
            for ti in ("0", "1"):
                for pi in ("2", "3"):
                    vals.append(0.5 * (float(pc[ti][pi]) + float(pc[pi][ti])))
            pci_means.append(float(np.mean(vals)))
        except Exception:
            pass
    if confs:
        bi = int(np.nanargmax(confs))
        out["bzf_best_conf"] = confs[bi]
        out["bzf_mean_conf"] = float(np.nanmean(confs))
        out["bzf_best_iptm"] = iptms[bi]
        out["bzf_mean_iptm"] = float(np.nanmean(iptms))
        out["bzf_mean_ipde"] = float(np.nanmean(ipdes))
        out["bzf_mean_pci_tcrpmhc"] = float(np.nanmean(pci_means)) if pci_means else np.nan
    return out


def mcclish(raw):
    return 0.5 + (raw - 0.05) / 1.9


def main():
    t0 = time.time()
    m = pd.read_csv(META_100)
    tasks = list(m[["complex_id", "a_cdr3_start", "a_cdr3_end", "b_cdr3_start", "b_cdr3_end"]].itertuples(index=False, name=None))
    m31.PRED = PRED_FULL
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=16, mp_context=ctx, initializer=_init_worker, initargs=(PRED_FULL,)) as ex:
        rows = list(ex.map(_extract_full, tasks, chunksize=4))
    bzf = pd.DataFrame(rows)
    bzf.to_csv(OUT_FE, index=False)
    print(f"Extracted {OUT_FE} shape={bzf.shape} in {time.time()-t0:.1f}s")

    bzh = pd.read_csv(BOLTZ_HLA_TAPAS)
    bzh_ext = pd.read_csv(BOLTZ_HLA_EXT)
    afm = pd.read_csv(AF3_MM)
    afj = pd.read_csv(AF3_JK)

    d_bzh = m.merge(bzh, on="complex_id").merge(bzh_ext, on="complex_id")
    d_bzf = m.merge(bzf, on="complex_id")
    d_afm = m.merge(afm, on="complex_id")
    d_afj = m.merge(afj, on="complex_id")

    print("\n=== [1] Confidence & Docking Calibration (100 Identical Pairs: 40 Pos vs 60 Neg) ===")
    summary_specs = [
        ("Boltz2 (HLA-only MSA)", d_bzh, "tapas_best_pdockq2_pmhc", "tapas_best_avgipae_pmhc", "tapas_mean_cdr3_all_pep_residue_contacts_5a"),
        ("Boltz2 (Full MMseqs2 MSA)", d_bzf, "tapas_best_pdockq2_pmhc", "tapas_best_avgipae_pmhc", "tapas_mean_cdr3_all_pep_residue_contacts_5a"),
        ("AF3    (Full MMseqs2 MSA)", d_afm, "af3_best_pdockq2_pmhc", "af3_best_avgipae_pmhc", "af3_mean_cdr3_all_pep_residue_contacts_5a"),
        ("AF3    (Jackhmmer MSA)", d_afj, "af3_best_pdockq2_pmhc", "af3_best_avgipae_pmhc", "af3_mean_cdr3_all_pep_residue_contacts_5a"),
    ]
    for name, df_s, pd_col, ip_col, ct_col in summary_specs:
        pos = df_s[df_s.label == 1]
        neg = df_s[df_s.label == 0]
        p_dock = (pos[ct_col] > 0).mean() * 100
        n_dock = (neg[ct_col] > 0).mean() * 100
        print(
            f"  {name:27s}: pDockQ2 med Pos={pos[pd_col].median():.3f} vs Neg={neg[pd_col].median():.3f} | "
            f"avgipae Pos={pos[ip_col].median():.3f} vs Neg={neg[ip_col].median():.3f} | "
            f"Docked(>0) Pos={p_dock:.1f}% Neg={n_dock:.1f}%"
        )

    print("\n=== [2] 4-Way Apples-to-Apples Performance on 100 Pairs ===")
    eval_rows = []
    # Single raw metrics
    raw_specs = [
        ("Boltz2_HLAonly: best_pdockq2_pmhc", d_bzh, "tapas_best_pdockq2_pmhc", 1.0),
        ("Boltz2_HLAonly: best_avgipae_pmhc", d_bzh, "tapas_best_avgipae_pmhc", 1.0),
        ("Boltz2_HLAonly: mean_pci_tcr_P_mean", d_bzh, "mean_pci_tcr_P_mean", 1.0),
        ("Boltz2_FullMSA: best_pdockq2_pmhc", d_bzf, "tapas_best_pdockq2_pmhc", 1.0),
        ("Boltz2_FullMSA: mean_pdockq2_pmhc", d_bzf, "tapas_mean_pdockq2_pmhc", 1.0),
        ("Boltz2_FullMSA: best_avgipae_pmhc", d_bzf, "tapas_best_avgipae_pmhc", 1.0),
        ("Boltz2_FullMSA: mean_pci_tcrpmhc", d_bzf, "bzf_mean_pci_tcrpmhc", 1.0),
        ("Boltz2_FullMSA: -mean_ipde", d_bzf, "bzf_mean_ipde", -1.0),
        ("Boltz2_FullMSA: mean_cdr3_pep_conf_5a", d_bzf, "tapas_mean_cdr3_all_pep_confident_residue_contacts_5a", 1.0),
        ("AF3_FullMSA:    mean_iptm_tcrpmhc", d_afm, "af3_mean_iptm_tcrpmhc_mean", 1.0),
        ("AF3_FullMSA:    mean_pdockq2_pmhc", d_afm, "af3_mean_pdockq2_pmhc", 1.0),
        ("AF3_FullMSA:    -mean_pae_min_tcrpep", d_afm, "af3_mean_pae_min_tcrpep", -1.0),
        ("AF3_Jackhmmer:  mean_iptm", d_afj, "af3_mean_iptm", 1.0),
    ]
    for lbl, df_s, col, sign in raw_specs:
        eval_rows.append(eval_4p(m, sign * df_s[col].to_numpy(float), lbl))

    # Trained Boltz-2 M32b + Zero-shot stacks
    p_boltz_lin, _, p_boltz_blend = get_m32b_boltz_preds_on_100(m.complex_id.tolist())
    zs_afm = 0.25 * (
        rank_norm(np.nan_to_num(d_afm["af3_mean_iptm_tcrpmhc_mean"].to_numpy(float)))
        + rank_norm(-np.nan_to_num(d_afm["af3_mean_pae_min_tcrpep"].to_numpy(float), nan=30.0))
        + rank_norm(np.nan_to_num(d_afm["af3_mean_pdockq2_pmhc"].to_numpy(float)))
        + rank_norm(np.nan_to_num(d_afm["af3_mean_tcr_pmhc_hbonds_35a"].to_numpy(float)))
    )
    zs_bzf = 0.25 * (
        rank_norm(np.nan_to_num(d_bzf["bzf_mean_pci_tcrpmhc"].to_numpy(float)))
        + rank_norm(-np.nan_to_num(d_bzf["bzf_mean_ipde"].to_numpy(float), nan=3.0))
        + rank_norm(np.nan_to_num(d_bzf["tapas_mean_pdockq2_pmhc"].to_numpy(float)))
        + rank_norm(np.nan_to_num(d_bzf["tapas_mean_cdr3_all_pep_confident_residue_contacts_5a"].to_numpy(float)))
    )

    eval_rows.extend([
        eval_4p(m, zs_bzf, "Boltz2_FullMSA__ZeroShot_4Conf"),
        eval_4p(m, zs_afm, "AF3_FullMSA__ZeroShot_4Conf_Hbond"),
        eval_4p(m, p_boltz_lin, "Boltz2_HLAonly_M32b_LinearRank (Train3142)"),
        eval_4p(m, 0.5 * rank_norm(p_boltz_lin) + 0.5 * rank_norm(zs_bzf), "STACK_BoltzHLA_M32b + BoltzFullMSA"),
        eval_4p(m, 0.5 * rank_norm(p_boltz_lin) + 0.5 * rank_norm(zs_afm), "STACK_BoltzHLA_M32b + AF3_FullMSA"),
        eval_4p(m, 0.5 * rank_norm(zs_bzf) + 0.5 * rank_norm(zs_afm), "STACK_ZeroShot_BoltzFullMSA + AF3_FullMSA"),
    ])

    out_df = pd.DataFrame(eval_rows)
    out_df.to_csv(OUT_CMP, index=False)
    print(out_df[["model", "macro_auroc_4p", "macro_auc01_4p", "mc_auc01_4p", "residLen_auroc_4p", "auc_GILGFVFTL", "auc_AVFDRKSDAK", "auc_KLGGALQAK", "auc_RLRAEAQVK"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()

