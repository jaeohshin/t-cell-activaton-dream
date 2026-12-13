"""
Render a high-detail PyMOL trajectory movie (MP4, animated GIF, keyframe PNG grid,
and multi-state .pse session) from a GROMACS PBC-fitted multi-model PDB trajectory.

Features:
  - Soft-lit ray-traced cartoons (ray_trace_mode=0) focused on TCR Vab + Peptide + MHC groove
  - Translucent HLA binding-cleft molecular surface (mhc_pocket)
  - Colored interface sidechain sticks (N=blue, O=red, S=yellow) + bold amber peptide
  - Per-frame dynamic polar contacts / H-bonds (< 3.5 A) between Peptide-TCR & MHC-TCR
  - Live timestamp, CA RMSD, and polar-contact count HUD bar

Usage:
  /usr/bin/python3 /data/work/dream/md/sibener_2018/render_pymol_movie.py --sys 6bj3 --tag eq_live_detail --dt 100
"""
import argparse
import os
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

os.environ["PYOPENGL_PLATFORM"] = "osmesa"

import pymol  # noqa: E402
pymol.pymol_argv = ["pymol", "-cq"]
pymol.finish_launching()
from pymol import cmd, util  # noqa: E402

ROOT = "/data/work/dream"
DATA_DIR = f"{ROOT}/data/md_sibener_2018"
OUT_DIR = f"{ROOT}/results/pymol"
ART_DIR = "/home/jaeohshin/.gemini/antigravity/brain/aad426a7-f453-4681-a787-a148c1220f66"


def tag_chains_and_measure_stats(raw_pdb, out_pdb, dt_fallback=100.0):
    """Add exact chain IDs A, B, C, D, H per model and compute CA RMSD & polar contact counts."""
    ordered_chains = ("A", "B", "C", "D", "H")
    chain_tags = []
    ch_idx = 0
    prev_res = None
    with open(raw_pdb) as fh:
        for ln in fh:
            if ln.startswith("ENDMDL"):
                break
            if ln.startswith("ATOM  "):
                resi = int(ln[22:26])
                if prev_res is not None and resi < prev_res:
                    ch_idx += 1
                prev_res = resi
                chain_tags.append(ordered_chains[ch_idx])

    models_ca = []
    models_pol = []
    cur_ca, cur_ch_ca = [], []
    cur_pol_pep, cur_pol_mhc, cur_pol_tcr = [], [], []
    atom_ptr = 0
    times_ps = []

    with open(raw_pdb) as fh, open(out_pdb, "w") as out:
        for ln in fh:
            if ln.startswith("TITLE"):
                if "t=" in ln:
                    try:
                        times_ps.append(float(ln.split("t=")[1].split()[0]))
                    except Exception:
                        pass
                out.write(ln)
            elif ln.startswith("MODEL"):
                atom_ptr = 0
                cur_ca, cur_ch_ca = [], []
                cur_pol_pep, cur_pol_mhc, cur_pol_tcr = [], [], []
                out.write(ln)
            elif ln.startswith("ENDMDL"):
                if cur_ca:
                    models_ca.append((np.array(cur_ca), np.array(cur_ch_ca)))
                    models_pol.append((
                        np.array(cur_pol_pep),
                        np.array(cur_pol_mhc),
                        np.array(cur_pol_tcr),
                    ))
                out.write(ln)
            elif ln.startswith("ATOM  "):
                ch = chain_tags[atom_ptr]
                atom_ptr += 1
                out.write(ln[:21] + ch + ln[22:])
                an = ln[12:16].strip()
                xyz = [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
                if an == "CA":
                    cur_ca.append(xyz)
                    cur_ch_ca.append(ch)
                if an[0] in ("N", "O"):
                    if ch == "C":
                        cur_pol_pep.append(xyz)
                    elif ch == "A":
                        cur_pol_mhc.append(xyz)
                    elif ch in ("D", "H"):
                        cur_pol_tcr.append(xyz)
            elif ln.startswith(("TER", "CRYST1", "END")):
                out.write(ln)

    n_frames = len(models_ca)
    if len(times_ps) != n_frames:
        times_ps = [i * dt_fallback for i in range(n_frames)]

    ref_xyz, ref_ch = models_ca[0]
    a_idx = np.where(ref_ch == "A")[0][:180]
    p_idx = np.where(ref_ch == "C")[0]
    tcr_idx = np.where(np.isin(ref_ch, ["D", "H"]))[0]

    stats = []
    for (xyz, _), (p_pep, p_mhc, p_tcr) in zip(models_ca, models_pol):
        r_grv = float(np.sqrt(np.mean(np.sum((xyz[a_idx] - ref_xyz[a_idx]) ** 2, axis=1))))
        r_pep = float(np.sqrt(np.mean(np.sum((xyz[p_idx] - ref_xyz[p_idx]) ** 2, axis=1))))
        r_tcr = float(np.sqrt(np.mean(np.sum((xyz[tcr_idx] - ref_xyz[tcr_idx]) ** 2, axis=1))))
        d_pt = np.linalg.norm(p_pep[:, None, :] - p_tcr[None, :, :], axis=2)
        d_mt = np.linalg.norm(p_mhc[:, None, :] - p_tcr[None, :, :], axis=2)
        n_pt = int((d_pt < 3.5).sum())
        n_mt = int((d_mt < 3.5).sum())
        stats.append({"groove": r_grv, "peptide": r_pep, "tcr": r_tcr, "hb_pt": n_pt, "hb_mt": n_mt})
    return n_frames, times_ps, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sys", default="6bj3")
    ap.add_argument("--tag", default="eq_live_detail")
    ap.add_argument("--raw_pdb", default=None)
    ap.add_argument("--dt", type=float, default=100.0)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    wdir = f"{DATA_DIR}/sys_{args.sys}"
    raw_pdb = args.raw_pdb or f"{wdir}/eq_preview_dt100_raw.pdb"
    chains_pdb = f"{wdir}/{args.tag}_chains.pdb"

    n_frames, times_ps, stats = tag_chains_and_measure_stats(raw_pdb, chains_pdb, dt_fallback=args.dt)
    print(f"Prepared {n_frames} frames ({times_ps[0]:.0f}..{times_ps[-1]:.0f} ps)")
    print(f"Final frame stats: groove={stats[-1]['groove']:.2f} A, pep={stats[-1]['peptide']:.2f} A, "
          f"tcr={stats[-1]['tcr']:.2f} A, hb_pt={stats[-1]['hb_pt']}, hb_mt={stats[-1]['hb_mt']}")

    frame_dir = f"{ART_DIR}/scratch/pymol_frames_{args.sys}_{args.tag}"
    os.makedirs(frame_dir, exist_ok=True)

    try:
        cmd.reinitialize()
        cmd.load(chains_pdb, "cplx")
        if cmd.count_atoms("all") == 0:
            print("ERROR: PyMOL loaded 0 atoms")
            return

        cmd.dss("cplx")
        cmd.bg_color("white")
        cmd.set("antialias", 1)
        cmd.set("ray_trace_mode", 0)
        cmd.set("ray_shadows", 1)
        cmd.set("ambient", 0.36)
        cmd.set("direct", 0.64)
        cmd.set("specular", 0.25)
        cmd.set("shininess", 22.0)
        cmd.set("depth_cue", 1)
        cmd.set("fog_start", 0.55)

        cmd.set("cartoon_smooth_loops", 1)
        cmd.set("cartoon_fancy_helices", 1)
        cmd.set("cartoon_highlight_color", "grey90")
        cmd.set("stick_ball", 1)
        cmd.set("stick_ball_ratio", 1.35)
        cmd.set("dash_radius", 0.08)
        cmd.set("dash_gap", 0.22)
        cmd.set("dash_length", 0.28)

        cmd.hide("everything", "all")
        cmd.hide("everything", "elem H")

        cmd.show("cartoon", "cplx and polymer")
        cmd.color("0x94A3B8", "cplx and chain A")
        cmd.color("0xCBD5E1", "cplx and chain B")
        cmd.color("0x2563EB", "cplx and chain D")
        cmd.color("0x0D9488", "cplx and chain H")
        cmd.set(
            "cartoon_transparency", 0.78,
            "cplx and (chain B or (chain A and resi 181-300) or (chain D and resi 116-250) or (chain H and resi 121-260))",
        )

        cmd.color("0xD97706", "cplx and chain C")
        cmd.color("0x1D4ED8", "cplx and chain D and resi 91-102")
        cmd.color("0x0F766E", "cplx and chain H and resi 92-104")

        # Translucent MHC binding cleft surface (computed once on frame 1 pocket)
        cmd.create("mhc_pocket", "cplx and chain A and resi 1-180 and not elem H", 1, 1)
        cmd.hide("everything", "mhc_pocket")
        cmd.show("surface", "mhc_pocket")
        cmd.set("surface_color", "0xE2E8F0", "mhc_pocket")
        cmd.set("transparency", 0.80, "mhc_pocket")
        cmd.set("surface_quality", 0)

        # Peptide in bold amber licorice + heteroatoms
        cmd.select("pep", "cplx and chain C and not elem H")
        cmd.show("sticks", "pep")
        cmd.set("stick_radius", 0.22, "pep")
        cmd.color("0xF59E0B", "pep and elem C")
        util.cnc("pep")

        # Interface sidechains
        cmd.select("iface_tcr_d", "byres ((cplx and chain D and not elem H) within 4.5 of (cplx and (chain A or chain C) and not elem H))")
        cmd.select("iface_tcr_h", "byres ((cplx and chain H and not elem H) within 4.5 of (cplx and (chain A or chain C) and not elem H))")
        cmd.select("iface_mhc", "byres ((cplx and chain A and resi 1-180 and not elem H) within 4.2 of (cplx and (chain D or chain H) and not elem H))")
        cmd.show("sticks", "(iface_tcr_d or iface_tcr_h or iface_mhc) and not elem H and (sidechain or name CA)")
        cmd.set("stick_radius", 0.13, "iface_tcr_d or iface_tcr_h or iface_mhc")
        cmd.color("0x60A5FA", "iface_tcr_d and elem C")
        cmd.color("0x2DD4BF", "iface_tcr_h and elem C")
        cmd.color("0x94A3B8", "iface_mhc and elem C")
        util.cnc("iface_tcr_d or iface_tcr_h or iface_mhc")

        # Frame camera cleanly on Vab + peptide + MHC cleft
        cmd.select("focus_core", "cplx and ((chain A and resi 1-180) or chain C or (chain D and resi 1-115) or (chain H and resi 1-120))")
        cmd.orient("focus_core")
        cmd.rotate("x", 72)
        cmd.rotate("y", -22)
        cmd.rotate("z", -10)
        cmd.zoom("focus_core", -2.5)

        # Save multi-state PSE with representative H-bonds from last state
        cmd.distance("hb_pep_tcr", "cplx and chain C and (elem N+O)", "cplx and (chain D or chain H) and (elem N+O)", cutoff=3.5, mode=0, state=n_frames)
        cmd.distance("hb_mhc_tcr", "cplx and chain A and (elem N+O)", "cplx and (chain D or chain H) and (elem N+O)", cutoff=3.5, mode=0, state=n_frames)
        for nm, col in [("hb_pep_tcr", "0xE11D48"), ("hb_mhc_tcr", "0x0284C7")]:
            if nm in cmd.get_names("objects"):
                cmd.hide("labels", nm)
                cmd.color(col, nm)
        cmd.set("state", 1)
        pse_path = f"{OUT_DIR}/{args.sys}_{args.tag}.pse"
        cmd.save(pse_path)
        print(f"Saved multi-state PyMOL session -> {pse_path}")

        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)

        frame_paths = []
        for st in range(1, n_frames + 1):
            cmd.set("state", st)
            for nm in ("hb_pep_tcr", "hb_mhc_tcr"):
                if nm in cmd.get_names("objects"):
                    cmd.delete(nm)
            cmd.distance("hb_pep_tcr", "cplx and chain C and (elem N+O)", "cplx and (chain D or chain H) and (elem N+O)", cutoff=3.5, mode=0, state=st)
            cmd.distance("hb_mhc_tcr", "cplx and chain A and (elem N+O)", "cplx and (chain D or chain H) and (elem N+O)", cutoff=3.5, mode=0, state=st)
            for nm, col in [("hb_pep_tcr", "0xE11D48"), ("hb_mhc_tcr", "0x0284C7")]:
                if nm in cmd.get_names("objects"):
                    cmd.hide("labels", nm)
                    cmd.color(col, nm)

            fp = f"{frame_dir}/frame_{st:04d}.png"
            cmd.png(fp, width=1280, height=720, ray=1)

            im = Image.open(fp).convert("RGB")
            draw = ImageDraw.Draw(im)
            s = stats[st - 1]
            t_ns = times_ps[st - 1] / 1000.0
            hud = (
                f"{args.sys.upper()} Live Eq MD (310 K, 1 bar) | t = {t_ns:.2f} ns | "
                f"CA RMSD (A): Groove {s['groove']:.2f}, Pep {s['peptide']:.2f}, TCR {s['tcr']:.2f} | "
                f"Polar <3.5A: Pep-TCR {s['hb_pt']}, MHC-TCR {s['hb_mt']}"
            )
            leg = "Amber = HIV Peptide (C) | Blue/Teal = TCRa/b (D/H) | Grey Surface = HLA-B35 Cleft (A) | Crimson/Sky Dashes = Pep-TCR / MHC-TCR Polar Contacts"
            draw.rectangle([0, 0, 1280, 66], fill=(248, 250, 252))
            draw.line([(0, 66), (1280, 66)], fill=(203, 213, 225), width=2)
            draw.text((18, 9), hud, fill=(17, 24, 39), font=font_title)
            draw.text((18, 37), leg, fill=(55, 65, 81), font=font_sub)
            im.save(fp)
            frame_paths.append(fp)
    finally:
        cmd.quit()

    mp4_res = f"{OUT_DIR}/{args.sys}_{args.tag}.mp4"
    mp4_art = f"{ART_DIR}/{args.sys}_{args.tag}.mp4"
    gif_art = f"{ART_DIR}/{args.sys}_{args.tag}.gif"
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "8",
            "-i", f"{frame_dir}/frame_%04d.png",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            mp4_res,
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(["cp", mp4_res, mp4_art], check=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "7",
            "-i", f"{frame_dir}/frame_%04d.png",
            "-vf", "scale=760:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",
            gif_art,
        ],
        check=True,
        capture_output=True,
    )

    picks = np.linspace(0, n_frames - 1, min(6, n_frames), dtype=int)
    w_tile, h_tile = 640, 360
    grid = Image.new("RGB", (w_tile * 3, h_tile * 2), (255, 255, 255))
    for k, idx in enumerate(picks):
        im = Image.open(frame_paths[idx]).resize((w_tile, h_tile), Image.LANCZOS)
        grid.paste(im, ((k % 3) * w_tile, (k // 3) * h_tile))
    grid_res = f"{OUT_DIR}/{args.sys}_{args.tag}_keyframes.png"
    grid_art = f"{ART_DIR}/{args.sys}_{args.tag}_keyframes.png"
    grid.save(grid_res)
    grid.save(grid_art)

    print(f"Saved MP4 -> {mp4_res}")
    print(f"Saved GIF -> {gif_art}")
    print(f"Saved Keyframes -> {grid_art}")


if __name__ == "__main__":
    main()
