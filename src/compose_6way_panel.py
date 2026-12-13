"""
Compute side-by-side structural & docking metrics for the 2x3 comparison (Pos + Neg x {Boltz-2, AF3+MSA, AF3-MSA})
and compose a high-resolution annotated 6-panel figure.

Run with /data/work/dream/env/tabpfn/bin/python.
"""
import argparse
import glob
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.distance import cdist

ROOT = "/data/work/dream"
OUT_DIR = f"{ROOT}/results/pymol/compare6"


def kabsch_align(P, Q):
    tP, tQ = P.mean(0), Q.mean(0)
    P0, Q0 = P - tP, Q - tQ
    U, _, Vt = np.linalg.svd(P0.T @ Q0)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = U @ np.diag([1.0, 1.0, d if d != 0 else 1.0]) @ Vt
    return R, tP, tQ


def parse_pdb_or_cif(path):
    res_order, res_map = [], {}
    heavy_xyz, heavy_res, ca_xyz, ca_res = [], [], [], []
    if path.endswith(".cif"):
        with open(path) as fh:
            for ln in fh:
                if not ln.startswith("ATOM "):
                    continue
                t = ln.split()
                atom = t[3]
                if atom.startswith("H"):
                    continue
                ch, seq_id = t[6], int(t[8])
                xyz = (float(t[10]), float(t[11]), float(t[12]))
                key = (ch, seq_id)
                if key not in res_map:
                    res_map[key] = len(res_order)
                    res_order.append(key)
                ri = res_map[key]
                heavy_xyz.append(xyz)
                heavy_res.append(ri)
                if atom == "CA":
                    ca_xyz.append(xyz)
                    ca_res.append(ri)
    else:
        with open(path) as fh:
            for ln in fh:
                if not ln.startswith(("ATOM  ", "HETATM")):
                    continue
                atom = ln[12:16].strip()
                elem = (ln[76:78].strip() or atom[:1]).upper()
                if elem == "H":
                    continue
                ch, seq_id = ln[21], int(ln[22:26])
                xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
                key = (ch, seq_id)
                if key not in res_map:
                    res_map[key] = len(res_order)
                    res_order.append(key)
                ri = res_map[key]
                heavy_xyz.append(xyz)
                heavy_res.append(ri)
                if atom == "CA":
                    ca_xyz.append(xyz)
                    ca_res.append(ri)
    return {
        "res_order": res_order,
        "heavy_xyz": np.asarray(heavy_xyz, float),
        "heavy_res": np.asarray(heavy_res, int),
        "ca_xyz": np.asarray(ca_xyz, float),
        "ca_res": np.asarray(ca_res, int),
    }


def metrics_for_structure(path, a_s, a_e, b_s, b_e, ref_struct=None):
    st = parse_pdb_or_cif(path)
    ro = st["res_order"]
    c3a_r = {i for i, (c, r) in enumerate(ro) if c == "A" and (a_s + 1 <= r <= a_e)}
    c3b_r = {i for i, (c, r) in enumerate(ro) if c == "B" and (b_s + 1 <= r <= b_e)}
    c3_r = c3a_r | c3b_r
    pep_r = {i for i, (c, _) in enumerate(ro) if c == "P"}
    mhc_r = {i for i, (c, _) in enumerate(ro) if c == "M"}
    tcr_r = {i for i, (c, _) in enumerate(ro) if c in ("A", "B")}

    hc = st["heavy_xyz"][np.isin(st["heavy_res"], list(c3_r))]
    rc = st["heavy_res"][np.isin(st["heavy_res"], list(c3_r))]
    hp = st["heavy_xyz"][np.isin(st["heavy_res"], list(pep_r))]
    rp = st["heavy_res"][np.isin(st["heavy_res"], list(pep_r))]
    ht = st["heavy_xyz"][np.isin(st["heavy_res"], list(tcr_r))]
    hpm = st["heavy_xyz"][np.isin(st["heavy_res"], list(mhc_r | pep_r))]

    d_cp = cdist(hc, hp)
    min_c3_pep = float(d_cp.min())
    ai, aj = np.where(d_cp <= 5.0)
    n_res_contacts_5a = len({(int(rc[i]), int(rp[j])) for i, j in zip(ai, aj)})
    min_tcr_pmhc = float(cdist(ht, hpm).min())

    # CDR3 CA RMSD vs ref_struct (aligned on MHC CA)
    cdr3_rmsd_vs_ref = np.nan
    if ref_struct is not None:
        m_ca = st["ca_xyz"][np.isin(st["ca_res"], list(mhc_r))]
        ref_m_ca = ref_struct["ca_xyz"][np.isin(ref_struct["ca_res"], [i for i, (c, _) in enumerate(ref_struct["res_order"]) if c == "M"])]
        c3_ca = st["ca_xyz"][np.isin(st["ca_res"], list(c3_r))]
        ref_c3_r = {i for i, (c, r) in enumerate(ref_struct["res_order"]) if (c == "A" and a_s + 1 <= r <= a_e) or (c == "B" and b_s + 1 <= r <= b_e)}
        ref_c3_ca = ref_struct["ca_xyz"][np.isin(ref_struct["ca_res"], list(ref_c3_r))]
        if len(m_ca) == len(ref_m_ca) and len(c3_ca) == len(ref_c3_ca):
            R, tP, tQ = kabsch_align(m_ca, ref_m_ca)
            c3_al = (c3_ca - tP) @ R + tQ
            cdr3_rmsd_vs_ref = float(np.sqrt(((c3_al - ref_c3_ca) ** 2).sum(1).mean()))

    return {
        "min_c3_pep_A": min_c3_pep,
        "c3_pep_contacts_5a": int(n_res_contacts_5a),
        "min_tcr_pmhc_A": min_tcr_pmhc,
        "cdr3_rmsd_vs_boltz_A": cdr3_rmsd_vs_ref,
        "parsed": st,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--af3_out", default=f"{ROOT}/data/structures/showcase6_af3/out")
    ap.add_argument("--af3_fe", default=f"{ROOT}/data/structures/showcase6_af3/showcase6_af3_features.csv")
    ap.add_argument("--neg_cid", default="C5_00380")
    ap.add_argument("--art_dir", default="/home/jaeohshin/.gemini/antigravity/brain/aad426a7-f453-4681-a787-a148c1220f66")
    args = ap.parse_args()

    idx = pd.read_csv(f"{ROOT}/data/processed/vdjdb_af3_100.csv").set_index("complex_id")
    bt = pd.read_csv(f"{ROOT}/data/processed/tapas_iface_features_5k.csv").set_index("complex_id")
    af3_df = pd.read_csv(args.af3_fe).set_index("pair_id") if os.path.exists(args.af3_fe) else pd.DataFrame()

    rows = []
    panel_meta = []
    for role, cid in [("POS", "C5_00263"), ("NEG", args.neg_cid)]:
        r = idx.loc[cid]
        a_s, a_e, b_s, b_e = int(r.a_cdr3_start), int(r.a_cdr3_end), int(r.b_cdr3_start), int(r.b_cdr3_end)
        b_pdb = f"{ROOT}/data/structures/cplx_5k/predictions/{cid}/{cid}_model_0.pdb"
        b_met = metrics_for_structure(b_pdb, a_s, a_e, b_s, b_e, ref_struct=None)
        b_pdockq2 = float(bt.loc[cid, "tapas_best_pdockq2_pmhc"])
        b_conf = json.load(open(f"{ROOT}/data/structures/cplx_5k/predictions/{cid}/confidence_{cid}_model_0.json"))
        b_iptm = float(b_conf.get("iptm", np.nan))

        entries = [
            ("Boltz-2 (HLA MSA only)", f"{OUT_DIR}/{role}_{cid}_boltz2.png", b_pdockq2, b_iptm, b_met),
        ]
        for suffix, title in [("msa_on", "AlphaFold 3 + MSA"), ("msa_off", "AlphaFold 3 − MSA (No MSA)")]:
            jn = f"{cid}_{suffix}" if os.path.isdir(f"{args.af3_out}/{cid}_{suffix}") else f"{cid.lower()}_{suffix}"
            cif = f"{args.af3_out}/{jn}/{jn}_model.cif"
            sum_j = f"{args.af3_out}/{jn}/{jn}_summary_confidences.json"
            met = metrics_for_structure(cif, a_s, a_e, b_s, b_e, ref_struct=b_met["parsed"])
            summ = json.load(open(sum_j))
            pd2 = float(af3_df.loc[jn, "af3_best_pdockq2_pmhc"]) if jn in af3_df.index else np.nan
            entries.append((title, f"{OUT_DIR}/{role}_{cid}_{suffix.replace('msa_', 'af3_msa_')}.png", pd2, float(summ.get("iptm", np.nan)), met))

        for mname, img_p, pd2, iptm, met in entries:
            rec = {
                "role": role,
                "complex_id": cid,
                "peptide": r.peptide,
                "hla": r.hla,
                "cdr3a": r.cdr3a,
                "cdr3b": r.cdr3b,
                "method": mname,
                "pdockq2_pmhc": pd2,
                "iptm": iptm,
                "min_cdr3_pep_dist_A": met["min_c3_pep_A"],
                "cdr3_pep_contacts_5a": met["c3_pep_contacts_5a"],
                "min_tcr_pmhc_dist_A": met["min_tcr_pmhc_A"],
                "cdr3_rmsd_vs_boltz2_A": met["cdr3_rmsd_vs_boltz_A"],
                "img_path": img_p,
            }
            rows.append(rec)
            panel_meta.append(rec)

    res_df = pd.DataFrame(rows).drop(columns=["img_path"])
    res_df.to_csv(f"{OUT_DIR}/compare6_metrics.csv", index=False)
    print(res_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 11.5), dpi=220, facecolor="white")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.89, bottom=0.04, wspace=0.05, hspace=0.14)

    fig.suptitle(
        "TCR–pMHC Docking Comparison: Boltz-2 vs. AF3 (+MSA) vs. AF3 (−MSA)",
        fontsize=16, fontweight="bold", y=0.965, color="#111111",
    )
    fig.text(
        0.53, 0.932,
        "MHC-I (gray cartoon/surface, aligned)  |  Peptide GILGFVFTL (gold sticks)  |  CDR3α (orange)  |  CDR3β (magenta)  |  Red dashes: ≤3.6 Å polar contacts",
        ha="center", fontsize=10.5, color="#333333",
    )

    for idx_p, rec in enumerate(panel_meta):
        r_i, c_i = divmod(idx_p, 3)
        ax = axes[r_i, c_i]
        im = Image.open(rec["img_path"])
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])

        docked = rec["min_cdr3_pep_dist_A"] <= 5.0
        border_col = "#1b7837" if docked else "#c51b7d"
        for sp in ax.spines.values():
            sp.set_edgecolor("#d0d7de")
            sp.set_linewidth(1.2)

        if r_i == 0:
            ax.set_title(rec["method"], fontsize=13, fontweight="bold", pad=10, color="#111111")

        if c_i == 0:
            lbl = "TRUE BINDER (POS)" if rec["role"] == "POS" else "NON-BINDER (Within-HLA NEG)"
            col = "#0b5394" if rec["role"] == "POS" else "#990000"
            ax.set_ylabel(
                f"{lbl}\n{rec['complex_id']} ({rec['peptide']})\nCDR3α: {rec['cdr3a']}\nCDR3β: {rec['cdr3b']}",
                fontsize=9.5, fontweight="bold", color=col, labelpad=8,
            )

        rmsd_txt = f" | ΔCDR3 vs Boltz: {rec['cdr3_rmsd_vs_boltz2_A']:.1f} Å" if np.isfinite(rec["cdr3_rmsd_vs_boltz2_A"]) else ""
        pd_txt = f"{rec['pdockq2_pmhc']:.3f}" if np.isfinite(rec["pdockq2_pmhc"]) else f"iPTM {rec['iptm']:.2f}"
        status_txt = "DOCKED (≤5 Å)" if docked else f"UNDOCKED ({rec['min_cdr3_pep_dist_A']:.1f} Å)"
        badge = (
            f"pDockQ2: {pd_txt} | iPTM: {rec['iptm']:.2f}\n"
            f"CDR3–Pep min: {rec['min_cdr3_pep_dist_A']:.2f} Å | Contacts≤5Å: {rec['cdr3_pep_contacts_5a']} [{status_txt}]{rmsd_txt}"
        )
        ax.text(
            0.5, 0.02, badge,
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8.2, color="#111111",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=border_col, alpha=0.92, linewidth=1.3),
        )

    out_png = f"{OUT_DIR}/compare_6way_{args.neg_cid}.png"
    fig.savefig(out_png, dpi=220, facecolor="white")
    if args.art_dir and os.path.isdir(args.art_dir):
        shutil.copyfile(out_png, f"{args.art_dir}/compare_6way_{args.neg_cid}.png")
    print(f"Saved composite panel -> {out_png}")


if __name__ == "__main__":
    main()

