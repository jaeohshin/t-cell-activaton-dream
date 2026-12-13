"""
Render individual high-resolution PyMOL panels for 6-way structural comparison:
  Boltz-2 vs AF3+MSA vs AF3-MSA across a Positive binder (C5_00263) and Hard Negative.
All panels align chain M (HLA-A*02:01) onto the identical reference frame (C5_00263 Boltz-2 model_0)
and share the exact same camera view so any TCR tilt, shift, or undocked displacement is immediately visible.

Run with /usr/bin/python3 (PyMOL + OSMesa).
"""
import argparse
import glob
import os

os.environ["PYOPENGL_PLATFORM"] = "osmesa"

import pymol  # noqa: E402
pymol.pymol_argv = ["pymol", "-cq"]
pymol.finish_launching()
from pymol import cmd  # noqa: E402

ROOT = "/data/work/dream"
OUT_DIR = f"{ROOT}/results/pymol/compare6"
os.makedirs(OUT_DIR, exist_ok=True)


def setup_style():
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("depth_cue", 0)
    cmd.set("specular", 0.22)
    cmd.set("ray_shadow", 0)


def get_camera_view(ref_pdb):
    cmd.reinitialize()
    setup_style()
    cmd.load(ref_pdb, "ref_cam")
    # Frame primarily on pMHC + docked TCR without cutting off lifted/undocked poses
    cmd.orient("ref_cam")
    cmd.turn("x", -82)
    cmd.turn("y", 14)
    cmd.turn("z", 90)
    # Extra buffer above so lifted/undocked MSA-OFF TCR poses fit cleanly inside frame
    cmd.zoom("ref_cam", buffer=6.0)
    view = cmd.get_view()
    return view


def render_one(tag, model_files, a_lo, a_hi, b_lo, b_hi, ref_pdb, view):
    cmd.reinitialize()
    setup_style()
    cmd.load(ref_pdb, "ref_mhc")

    objs = []
    for k, fpath in enumerate(model_files):
        obj = f"mdl_{k}"
        cmd.load(fpath, obj)
        cmd.align(f"{obj} and chain M", "ref_mhc and chain M")
        objs.append(obj)

    cmd.delete("ref_mhc")
    cmd.hide("everything", "all")

    # Top-ranked structure (mdl_0)
    cmd.show("cartoon", "mdl_0")
    cmd.color("gray85", "mdl_0 and chain M")
    cmd.show("surface", "mdl_0 and chain M")
    cmd.set("surface_color", "gray90", "mdl_0 and chain M")
    cmd.set("transparency", 0.78, "mdl_0 and chain M")

    cmd.color("gold", "mdl_0 and chain P")
    cmd.show("sticks", "mdl_0 and chain P")
    cmd.set("stick_radius", 0.17, "mdl_0 and chain P")

    cmd.color("palecyan", "mdl_0 and chain A")
    cmd.color("lightblue", "mdl_0 and chain B")
    cmd.color("tv_orange", f"mdl_0 and chain A and resi {a_lo}-{a_hi}")
    cmd.color("magenta", f"mdl_0 and chain B and resi {b_lo}-{b_hi}")

    # Polar / H-bond interface contacts (<= 3.6 A) in top model
    cmd.select("c3_main", f"mdl_0 and ((chain A and resi {a_lo}-{a_hi}) or (chain B and resi {b_lo}-{b_hi}))")
    cmd.select("pep_main", "mdl_0 and chain P")
    cmd.distance("iface5a", "c3_main", "pep_main", cutoff=3.6, mode=2)
    cmd.color("firebrick", "iface5a")
    cmd.set("dash_width", 2.2, "iface5a")
    cmd.set("dash_gap", 0.30, "iface5a")
    cmd.hide("labels", "iface5a")

    # Remaining 4 ensemble models as translucent ghosts (shows pose spread/docking instability)
    tint_a = ["aquamarine", "palegreen", "wheat", "lightteal"]
    tint_b = ["lightpink", "violet", "salmon", "lightorange"]
    for k, obj in enumerate(objs[1:]):
        cmd.show("cartoon", f"{obj} and (chain A or chain B or chain P)")
        cmd.set("cartoon_transparency", 0.70, f"{obj} and (chain A or chain B)")
        cmd.color(tint_a[k % len(tint_a)], f"{obj} and chain A")
        cmd.color(tint_b[k % len(tint_b)], f"{obj} and chain B")
        cmd.color("tv_orange", f"{obj} and chain A and resi {a_lo}-{a_hi}")
        cmd.color("magenta", f"{obj} and chain B and resi {b_lo}-{b_hi}")
        cmd.set("cartoon_transparency", 0.30, f"{obj} and ((chain A and resi {a_lo}-{a_hi}) or (chain B and resi {b_lo}-{b_hi}))")
        cmd.color("gold", f"{obj} and chain P")
        cmd.set("cartoon_transparency", 0.65, f"{obj} and chain P")

    cmd.set_view(view)
    png_path = f"{OUT_DIR}/{tag}.png"
    pse_path = f"{OUT_DIR}/{tag}.pse"
    cmd.png(png_path, width=1300, height=1100, dpi=200)
    cmd.save(pse_path)
    print(f"[pymol] rendered {png_path}")


if __name__ == "__main__":
    import csv

    idx_map = {}
    with open(f"{ROOT}/data/processed/vdjdb_af3_100.csv") as fh:
        for r in csv.DictReader(fh):
            idx_map[r["complex_id"]] = r

    ref_pdb = f"{ROOT}/data/structures/cplx_5k/predictions/C5_00263/C5_00263_model_0.pdb"
    cam_view = get_camera_view(ref_pdb)

    ap = argparse.ArgumentParser()
    ap.add_argument("--af3_out", default=f"{ROOT}/data/structures/showcase6_af3/out")
    ap.add_argument("--neg_cid", default="C5_00380")
    args = ap.parse_args()

    pairs = [("POS", "C5_00263"), ("NEG", args.neg_cid)]
    for role, cid in pairs:
        meta = idx_map[cid]
        a_lo, a_hi = int(meta["a_cdr3_start"]) + 1, int(meta["a_cdr3_end"])
        b_lo, b_hi = int(meta["b_cdr3_start"]) + 1, int(meta["b_cdr3_end"])

        # 1. Boltz-2
        b_pdbs = sorted(glob.glob(f"{ROOT}/data/structures/cplx_5k/predictions/{cid}/{cid}_model_*.pdb"))
        if len(b_pdbs) == 5:
            render_one(f"{role}_{cid}_boltz2", b_pdbs, a_lo, a_hi, b_lo, b_hi, ref_pdb, cam_view)

        # 2. AF3 + MSA & 3. AF3 - MSA
        for suffix, tag in [("msa_on", "af3_msa_on"), ("msa_off", "af3_msa_off")]:
            jname = f"{cid}_{suffix}" if os.path.isdir(f"{args.af3_out}/{cid}_{suffix}") else f"{cid.lower()}_{suffix}"
            pdir = f"{args.af3_out}/{jname}"
            top_cif = f"{pdir}/{jname}_model.cif"
            cifs = []
            if os.path.exists(top_cif):
                cifs.append(top_cif)
                for k in range(1, 5):
                    sp = f"{pdir}/seed-1_sample-{k}/{jname}_seed-1_sample-{k}_model.cif"
                    if os.path.exists(sp):
                        cifs.append(sp)
            if cifs:
                render_one(f"{role}_{cid}_{tag}", cifs, a_lo, a_hi, b_lo, b_hi, ref_pdb, cam_view)

    cmd.quit()
