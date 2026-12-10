"""
Render PyMOL showcase visualizations for the CASP-DREAM TAP Challenge:
  1. 01_ensemble_POS_C00028.png / .pse  : 5-seed Boltz-2 ensemble (positive responder)
  2. 02_ensemble_NEG_C00040.png / .pse  : 5-seed Boltz-2 ensemble (within-HLA hard negative, same camera)
  3. 03_interface_contacts_C00028.png / .pse : Zoomed CDR3a/b - peptide 5 A contacts & M12 pair energies
  4. 04_nma_stiffening_C00028.png / .pse : Bound-vs-Unbound NMA relative Delta-MSF map

Runs headless via OSMesa (/usr/bin/python3).
"""
import csv
import glob
import os
import numpy as np
from scipy.linalg import eigh

os.environ["PYOPENGL_PLATFORM"] = "osmesa"

import pymol  # noqa: E402
pymol.pymol_argv = ["pymol", "-cq"]
pymol.finish_launching()
from pymol import cmd, util  # noqa: E402

ROOT = "/data/work/dream"
PRED = f"{ROOT}/data/structures/cplx/out/boltz_results_yaml/predictions"
IDX = f"{ROOT}/data/structures/cplx/index.csv"
POT = f"{ROOT}/results/m12_potential.npz"
OUT = f"{ROOT}/results/pymol"
os.makedirs(OUT, exist_ok=True)

AA = "ACDEFGHIKLMNPQRSTVWY"
AIDX = {a: i for i, a in enumerate(AA)}
THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}


def load_index():
    with open(IDX) as f:
        return {r["complex_id"]: r for r in csv.DictReader(f)}


def parse_ca_and_heavy(path):
    order, res = [], {}
    with open(path) as fh:
        for ln in fh:
            if not ln.startswith(("ATOM  ", "HETATM")):
                continue
            aname = ln[12:16].strip()
            elem = (ln[76:78].strip() or aname[:1]).upper()
            if elem == "H":
                continue
            ch = ln[21]
            if ch not in ("A", "B", "M", "P"):
                continue
            aa = THREE2ONE.get(ln[17:20].strip())
            if aa is None:
                continue
            key = (ch, int(ln[22:26]))
            if key not in res:
                res[key] = [aa, None, []]
                order.append(key)
            xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            res[key][2].append(xyz)
            if aname == "CA":
                res[key][1] = xyz
    chains = {"A": [], "B": [], "M": [], "P": []}
    for k in order:
        aa, ca, pts = res[k]
        arr = np.asarray(pts, dtype=np.float32)
        if ca is None:
            ca = arr.mean(0)
        chains[k[0]].append((k[1], aa, np.asarray(ca, dtype=np.float64), arr))
    return chains


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    P0, Q0 = P - pc, Q - qc
    U, _, Vt = np.linalg.svd(P0.T @ Q0)
    R = Vt.T @ np.diag([1.0, 1.0, np.linalg.det(Vt.T @ U.T)]) @ U.T
    return (P0 @ R.T) + qc, R, pc, qc


def measure_ensemble_rmsd(cid, meta):
    pdbs = sorted(glob.glob(f"{PRED}/{cid}/{cid}_model_*.pdb"))
    ms = [parse_ca_and_heavy(p) for p in pdbs]
    a0, a1 = int(meta["a_cdr3_start"]), int(meta["a_cdr3_end"])
    b0, b1 = int(meta["b_cdr3_start"]), int(meta["b_cdr3_end"])
    vals = {k: [] for k in ("M", "P", "CDR3a", "CDR3b", "TCR_AB")}
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            m_i = np.stack([x[2] for x in ms[i]["M"]])
            m_j = np.stack([x[2] for x in ms[j]["M"]])
            m_al, R, pc, qc = kabsch(m_i, m_j)
            xf = lambda X: ((X - pc) @ R.T) + qc
            vals["M"].append(np.sqrt(((m_al - m_j) ** 2).sum(-1).mean()))
            p_i = xf(np.stack([x[2] for x in ms[i]["P"]]))
            p_j = np.stack([x[2] for x in ms[j]["P"]])
            vals["P"].append(np.sqrt(((p_i - p_j) ** 2).sum(-1).mean()))
            ca_i = xf(np.stack([x[2] for x in ms[i]["A"][a0:a1]]))
            ca_j = np.stack([x[2] for x in ms[j]["A"][a0:a1]])
            vals["CDR3a"].append(np.sqrt(((ca_i - ca_j) ** 2).sum(-1).mean()))
            cb_i = xf(np.stack([x[2] for x in ms[i]["B"][b0:b1]]))
            cb_j = np.stack([x[2] for x in ms[j]["B"][b0:b1]])
            vals["CDR3b"].append(np.sqrt(((cb_i - cb_j) ** 2).sum(-1).mean()))
            ab_i = xf(np.vstack([np.stack([x[2] for x in ms[i]["A"]]), np.stack([x[2] for x in ms[i]["B"]])]))
            ab_j = np.vstack([np.stack([x[2] for x in ms[j]["A"]]), np.stack([x[2] for x in ms[j]["B"]])])
            vals["TCR_AB"].append(np.sqrt(((ab_i - ab_j) ** 2).sum(-1).mean()))
    print(f"[RMSD {cid} label={meta['label']} ({meta['neg_type']})]")
    for k, arr in vals.items():
        print(f"  {k:8s}: mean={np.mean(arr):.2f} A  max={np.max(arr):.2f} A")


def setup_base_style():
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("depth_cue", 0)
    cmd.set("specular", 0.25)


def render_ensemble(cid, meta, ref_pdb=None, saved_view=None, out_name="ensemble"):
    cmd.reinitialize()
    setup_base_style()
    a_lo, a_hi = int(meta["a_cdr3_start"]) + 1, int(meta["a_cdr3_end"])
    b_lo, b_hi = int(meta["b_cdr3_start"]) + 1, int(meta["b_cdr3_end"])
    pdbs = sorted(glob.glob(f"{PRED}/{cid}/{cid}_model_*.pdb"))
    assert len(pdbs) == 5, f"Expected 5 models for {cid}"

    if ref_pdb is not None:
        cmd.load(ref_pdb, "ref_m0")
        assert cmd.count_atoms("ref_m0") > 0

    for k, p in enumerate(pdbs):
        obj = f"m{k}"
        cmd.load(p, obj)
        assert cmd.count_atoms(obj) > 0
        if ref_pdb is not None:
            cmd.align(f"{obj} and chain M", "ref_m0 and chain M")
        elif k > 0:
            cmd.align(f"{obj} and chain M", "m0 and chain M")

    if ref_pdb is not None:
        cmd.delete("ref_m0")

    cmd.hide("everything", "all")

    # Model 0: crisp main representation
    cmd.show("cartoon", "m0")
    cmd.color("gray85", "m0 and chain M")
    cmd.show("surface", "m0 and chain M")
    cmd.set("surface_color", "white", "m0 and chain M")
    cmd.set("transparency", 0.78, "m0 and chain M")

    cmd.color("gold", "m0 and chain P")
    cmd.show("sticks", "m0 and chain P")
    cmd.set("stick_radius", 0.16, "m0 and chain P")

    cmd.color("palecyan", "m0 and chain A")
    cmd.color("lightblue", "m0 and chain B")
    cmd.color("tv_orange", f"m0 and chain A and resi {a_lo}-{a_hi}")
    cmd.color("magenta", f"m0 and chain B and resi {b_lo}-{b_hi}")

    # Models 1..4: overlaid semi-transparent TCR ribbons + vivid CDR3 loops
    tint_a = ["aquamarine", "palegreen", "wheat", "lightteal"]
    tint_b = ["lightpink", "violet", "salmon", "lightorange"]
    for k in range(1, 5):
        obj = f"m{k}"
        cmd.show("cartoon", f"{obj} and (chain A or chain B or chain P)")
        cmd.set("cartoon_transparency", 0.62, f"{obj} and (chain A or chain B)")
        cmd.color(tint_a[k - 1], f"{obj} and chain A")
        cmd.color(tint_b[k - 1], f"{obj} and chain B")
        cmd.color("tv_orange", f"{obj} and chain A and resi {a_lo}-{a_hi}")
        cmd.color("magenta", f"{obj} and chain B and resi {b_lo}-{b_hi}")
        cmd.set("cartoon_transparency", 0.20, f"{obj} and ((chain A and resi {a_lo}-{a_hi}) or (chain B and resi {b_lo}-{b_hi}))")
        cmd.color("gold", f"{obj} and chain P")
        cmd.set("cartoon_transparency", 0.55, f"{obj} and chain P")

    if saved_view is None:
        cmd.orient("m0")
        cmd.turn("x", -80)
        cmd.turn("y", 15)
        cmd.zoom("m0", buffer=2.0)
        view = cmd.get_view()
    else:
        cmd.set_view(saved_view)
        view = saved_view

    png_path = f"{OUT}/{out_name}.png"
    pse_path = f"{OUT}/{out_name}.pse"
    cmd.png(png_path, width=1400, height=1100, dpi=200)
    cmd.save(pse_path)
    print(f"[pymol] saved {png_path} and {pse_path}")
    return view


def render_interface_contacts(cid, meta):
    pdb = f"{PRED}/{cid}/{cid}_model_0.pdb"
    z = np.load(POT, allow_pickle=True)
    energy = z["energy"]
    ch = parse_ca_and_heavy(pdb)
    a0, a1 = int(meta["a_cdr3_start"]), int(meta["a_cdr3_end"])
    b0, b1 = int(meta["b_cdr3_start"]), int(meta["b_cdr3_end"])
    a_lo, a_hi = a0 + 1, a1
    b_lo, b_hi = b0 + 1, b1

    print(f"\n[Contacts <= 5.0 A in {cid}_model_0 ({meta['peptide']})]")
    cdr3_a_hit, cdr3_b_hit, pep_hit = set(), set(), set()
    e_sum = 0.0
    for cname, loop in (("A", ch["A"][a0:a1]), ("B", ch["B"][b0:b1])):
        for r_t, aa_t, _, xyz_t in loop:
            for r_p, aa_p, _, xyz_p in ch["P"]:
                d = float(np.sqrt(((xyz_t[:, None, :] - xyz_p[None, :, :]) ** 2).sum(-1)).min())
                if d <= 5.0:
                    e = float(energy[AIDX[aa_t], AIDX[aa_p]])
                    e_sum += e
                    print(f"  {cname}:{aa_t}{r_t} <-> P:{aa_p}{r_p}  d={d:.2f} A  M12_e={e:+.3f}")
                    if cname == "A":
                        cdr3_a_hit.add(str(r_t))
                    else:
                        cdr3_b_hit.add(str(r_t))
                    pep_hit.add(str(r_p))
    print(f"  total unweighted M12 energy (model_0): {e_sum:+.3f}")

    cmd.reinitialize()
    setup_base_style()
    cmd.load(pdb, "cplx")
    assert cmd.count_atoms("cplx") > 0
    cmd.hide("everything", "all")

    cmd.show("cartoon", "cplx")
    cmd.color("gray88", "chain M")
    cmd.set("cartoon_transparency", 0.45, "chain M")
    cmd.color("palecyan", "chain A")
    cmd.color("lightblue", "chain B")
    cmd.set("cartoon_transparency", 0.55, "(chain A or chain B)")
    cmd.color("tv_orange", f"chain A and resi {a_lo}-{a_hi}")
    cmd.color("magenta", f"chain B and resi {b_lo}-{b_hi}")
    cmd.set("cartoon_transparency", 0.0, f"(chain A and resi {a_lo}-{a_hi}) or (chain B and resi {b_lo}-{b_hi})")

    cmd.color("gold", "chain P")
    cmd.show("sticks", "chain P")
    cmd.set("stick_radius", 0.18, "chain P")

    if cdr3_a_hit:
        sel_a = f"chain A and resi {'+'.join(sorted(cdr3_a_hit, key=int))}"
        cmd.select("cdr3a_contacts", sel_a)
        cmd.show("sticks", "cdr3a_contacts")
        cmd.color("tv_orange", "cdr3a_contacts")
        util.cnc("cdr3a_contacts")
    if cdr3_b_hit:
        sel_b = f"chain B and resi {'+'.join(sorted(cdr3_b_hit, key=int))}"
        cmd.select("cdr3b_contacts", sel_b)
        cmd.show("sticks", "cdr3b_contacts")
        cmd.color("magenta", "cdr3b_contacts")
        util.cnc("cdr3b_contacts")

    cmd.select("cdr3_all", f"(chain A and resi {a_lo}-{a_hi}) or (chain B and resi {b_lo}-{b_hi})")
    cmd.distance("hbonds", "cdr3_all", "chain P", cutoff=3.5, mode=2)
    cmd.color("cyan", "hbonds")
    cmd.set("dash_width", 2.5, "hbonds")

    cmd.orient("chain P")
    cmd.turn("x", -55)
    cmd.turn("y", 20)
    cmd.zoom("chain P or cdr3_all", buffer=5.0)

    png_path = f"{OUT}/03_interface_contacts_{cid}.png"
    pse_path = f"{OUT}/03_interface_contacts_{cid}.pse"
    cmd.png(png_path, width=1400, height=1100, dpi=200)
    cmd.save(pse_path)
    print(f"[pymol] saved {png_path} and {pse_path}")


def solve_anm_msf(ca):
    n = len(ca)
    diff = ca[:, None, :] - ca[None, :, :]
    dist2 = (diff ** 2).sum(-1)
    mask = (dist2 > 1e-8) & (dist2 <= 225.0)
    inv_d2 = np.zeros_like(dist2)
    inv_d2[mask] = -1.0 / dist2[mask]
    B = inv_d2[:, :, None, None] * (diff[:, :, :, None] * diff[:, :, None, :])
    idx = np.arange(n)
    B[idx, idx] = -B.sum(axis=1)
    H = B.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    evals, evecs = eigh(H, check_finite=False)
    nz = np.where(evals > 1e-5)[0]
    ev, V = evals[nz], evecs[:, nz]
    V_sq = (V.reshape(n, 3, -1) ** 2).sum(axis=1)
    return (V_sq / ev[None, :]).sum(axis=1)


def render_nma_stiffening(cid, meta, saved_view):
    pdb = f"{PRED}/{cid}/{cid}_model_0.pdb"
    ch = parse_ca_and_heavy(pdb)
    ca_A = np.stack([x[2] for x in ch["A"]])
    ca_B = np.stack([x[2] for x in ch["B"]])
    ca_M = np.stack([x[2] for x in ch["M"]])
    ca_P = np.stack([x[2] for x in ch["P"]])

    msf_b = solve_anm_msf(np.vstack([ca_A, ca_B, ca_M, ca_P]))
    msf_u = np.concatenate([
        solve_anm_msf(np.vstack([ca_A, ca_B])),
        solve_anm_msf(np.vstack([ca_M, ca_P])),
    ])
    rel_dmsf = (msf_b - msf_u) / np.maximum(msf_u, 1e-8)

    # Map (chain, resnum) -> relative Delta MSF
    res_map = {}
    offset = 0
    for c in ("A", "B", "M", "P"):
        for rnum, _, _, _ in ch[c]:
            res_map[(c, rnum)] = float(rel_dmsf[offset])
            offset += 1

    # Write PDB with rel_dmsf in B-factor column
    nma_pdb = f"{OUT}/{cid}_model_0_nma_dmsf.pdb"
    with open(pdb) as fin, open(nma_pdb, "w") as fout:
        for ln in fin:
            if ln.startswith(("ATOM  ", "HETATM")) and ln[21] in ("A", "B", "M", "P"):
                key = (ln[21], int(ln[22:26]))
                val = res_map.get(key, 0.0)
                val = max(-0.60, min(0.05, val))
                ln = ln[:60] + f"{val:6.2f}" + ln[66:]
            fout.write(ln)

    a_lo, a_hi = int(meta["a_cdr3_start"]) + 1, int(meta["a_cdr3_end"])
    b_lo, b_hi = int(meta["b_cdr3_start"]) + 1, int(meta["b_cdr3_end"])
    p_vals = [res_map[("P", x[0])] for x in ch["P"]]
    a_vals = [res_map[("A", x[0])] for x in ch["A"][a_lo - 1:a_hi]]
    b_vals = [res_map[("B", x[0])] for x in ch["B"][b_lo - 1:b_hi]]
    print(f"\n[NMA rel_DeltaMSF ({cid}_model_0)]")
    print(f"  Peptide mean={np.mean(p_vals):+.3f} (min={np.min(p_vals):+.3f})")
    print(f"  CDR3a   mean={np.mean(a_vals):+.3f} (min={np.min(a_vals):+.3f})")
    print(f"  CDR3b   mean={np.mean(b_vals):+.3f} (min={np.min(b_vals):+.3f})")

    cmd.reinitialize()
    setup_base_style()
    cmd.load(nma_pdb, "nma")
    assert cmd.count_atoms("nma") > 0
    cmd.hide("everything", "all")
    cmd.show("cartoon", "nma")
    cmd.show("sticks", "chain P")
    cmd.set("stick_radius", 0.15, "chain P")
    cmd.spectrum("b", "blue_white_red", "nma", minimum=-0.50, maximum=0.00)
    cmd.set_view(saved_view)

    png_path = f"{OUT}/04_nma_stiffening_{cid}.png"
    pse_path = f"{OUT}/04_nma_stiffening_{cid}.pse"
    cmd.png(png_path, width=1400, height=1100, dpi=200)
    cmd.save(pse_path)
    print(f"[pymol] saved {png_path} and {pse_path}")


def main():
    ix = load_index()
    pos_cid, neg_cid = "C00028", "C00040"
    measure_ensemble_rmsd(pos_cid, ix[pos_cid])
    measure_ensemble_rmsd(neg_cid, ix[neg_cid])

    view = render_ensemble(pos_cid, ix[pos_cid], ref_pdb=None, saved_view=None,
                           out_name=f"01_ensemble_POS_{pos_cid}")
    render_ensemble(neg_cid, ix[neg_cid], ref_pdb=f"{PRED}/{pos_cid}/{pos_cid}_model_0.pdb",
                    saved_view=view, out_name=f"02_ensemble_NEG_{neg_cid}")
    render_interface_contacts(pos_cid, ix[pos_cid])
    render_nma_stiffening(pos_cid, ix[pos_cid], view)
    cmd.quit()


if __name__ == "__main__":
    main()

