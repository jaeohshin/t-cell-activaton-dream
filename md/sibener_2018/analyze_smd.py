"""
Post-simulation analysis helper for Sibener et al. (2018) 6BJ3 vs 6BJ8 SMD runs.
Compares:
  1. Force-extension curve (pullf.xvg vs pullx.xvg): peak rupture force, rupture work
  2. Constant-force unbinding time (dZ threshold crossings)
  3. Dynamic interface H-bond / salt-bridge count (TCR <-> pMHC / Peptide) over time using MDTraj
"""
import argparse
import json
import os
import numpy as np
import mdtraj as md

ROOT = "/data/work/dream"
DATA_DIR = f"{ROOT}/data/md_sibener_2018"


def load_xvg(path):
    rows = []
    with open(path) as fh:
        for ln in fh:
            s = ln.strip()
            if not s or s.startswith(("#", "@")):
                continue
            rows.append([float(x) for x in s.split()])
    return np.asarray(rows, dtype=float)


def analyze_pull_xvg(sys_name, tag):
    wdir = f"{DATA_DIR}/sys_{sys_name}"
    px_path = f"{wdir}/{tag}_pullx.xvg"
    pf_path = f"{wdir}/{tag}_pullf.xvg"
    if not (os.path.exists(px_path) and os.path.exists(pf_path)):
        return None
    px = load_xvg(px_path)  # cols: t (ps), z_dist (nm)
    pf = load_xvg(pf_path)  # cols: t (ps), F (kJ/mol/nm)
    n = min(len(px), len(pf))
    t_ns = px[:n, 0] / 1000.0
    z_nm = px[:n, 1]
    dz_nm = z_nm - z_nm[0]
    f_kj = pf[:n, 1]
    f_pn = f_kj / 0.602214
    peak_idx = int(np.argmax(np.abs(f_pn)))
    work_kj = float(np.trapezoid(f_kj, dz_nm)) if hasattr(np, "trapezoid") else float(np.trapz(f_kj, dz_nm))
    rupt_mask = dz_nm >= 2.0
    t_rupt_ns = float(t_ns[rupt_mask][0]) if np.any(rupt_mask) else None
    return {
        "system": sys_name,
        "tag": tag,
        "duration_ns": round(float(t_ns[-1]), 3),
        "max_dz_nm": round(float(dz_nm.max()), 3),
        "peak_force_pN": round(float(np.abs(f_pn[peak_idx])), 1),
        "peak_dz_nm": round(float(dz_nm[peak_idx]), 3),
        "work_kJ_mol": round(work_kj, 1),
        "t_cross_2nm_ns": round(t_rupt_ns, 3) if t_rupt_ns is not None else None,
    }


def analyze_interface_contacts(sys_name, tag, meta):
    wdir = f"{DATA_DIR}/sys_{sys_name}"
    xtc = f"{wdir}/{tag}.xtc"
    top = f"{wdir}/em.gro"
    if not (os.path.exists(xtc) and os.path.exists(top)):
        return None
    traj = md.load(xtc, top=top)
    sr = meta[sys_name]["seq_ranges"]
    n_pmhc = sr["A"]["n_res"] + sr["B"]["n_res"] + sr["C"]["n_res"]
    pep_res = set(range(sr["A"]["n_res"] + sr["B"]["n_res"], n_pmhc))

    # Baker-Hubbard H-bonds across pMHC <-> TCR interface
    hb = md.baker_hubbard(traj, periodic=False)
    inter_hb_counts = []
    pep_hb_counts = []
    for frame_idx in range(traj.n_frames):
        # Count donor-acceptor cross-interface bonds satisfied at this frame
        d_res = traj.topology.atom(hb[:, 0]).residue.index if len(hb) else None
        break

    # Simpler per-frame distance + heavy-atom salt-bridge/H-bond polar contacts (< 0.35 nm)
    pmhc_pol = traj.topology.select(f"resid 0 to {n_pmhc - 1} and (element N or element O)")
    pep_pol = traj.topology.select(f"resid {sr['A']['n_res'] + sr['B']['n_res']} to {n_pmhc - 1} and (element N or element O)")
    tcr_pol = traj.topology.select(f"resid {n_pmhc} to {traj.n_residues - 1} and (element N or element O)")

    pairs_all = np.array([(i, j) for i in pmhc_pol for j in tcr_pol], dtype=int)
    pairs_pep = np.array([(i, j) for i in pep_pol for j in tcr_pol], dtype=int)
    d_all = md.compute_distances(traj, pairs_all, periodic=False)
    d_pep = md.compute_distances(traj, pairs_pep, periodic=False)
    n_pol_all = (d_all < 0.35).sum(axis=1)
    n_pol_pep = (d_pep < 0.35).sum(axis=1)
    return {
        "n_frames": int(traj.n_frames),
        "init_polar_contacts_3p5A": int(n_pol_all[0]),
        "mean_polar_contacts_3p5A": round(float(n_pol_all.mean()), 2),
        "max_polar_contacts_3p5A": int(n_pol_all.max()),
        "mean_pep_tcr_polar_3p5A": round(float(n_pol_pep.mean()), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="smd_cv", help="Simulation stage tag (eq, smd_cv, smd_cf200, smd_cf50)")
    args = ap.parse_args()
    with open(f"{DATA_DIR}/prepared/prep_metadata.json") as fh:
        meta = json.load(fh)
    out = {}
    for sys_name in ["6bj3", "6bj8"]:
        pull_stats = analyze_pull_xvg(sys_name, args.tag)
        iface_stats = analyze_interface_contacts(sys_name, args.tag, meta)
        out[sys_name] = {"pull": pull_stats, "interface": iface_stats}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

