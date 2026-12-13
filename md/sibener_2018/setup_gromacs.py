"""
Automated GROMACS 2024.5 system builder + dry-run verifier for Sibener et al. (2018):
  - 6bj3: TCR55 + HIV Pol448-456 (IPLTEEAEL) / HLA-B*35:01 (Non-agonist, slip bond)
  - 6bj8: TCR55 + Pep20 (VPLTEDAEL) / HLA-B*35:01 (Agonist, catch bond)

Builds:
  - amber99sb-ildn + TIP3P solvated box (9.6 x 8.8 x 20.5 nm) with 150 mM NaCl
  - posre_anchor.itp restraining only HLA-B35 C-terminal stalk (last 8 residues of chain A)
  - index.ndx with pMHC, MHC_Groove, Peptide, TCR, TCR_Vab, Anchor_pMHC_Cterm, Pull_TCR_Cterm
  - Personalized mdp/01_em..07_smd_cf_50pN.mdp with exact pull-group pbcatoms
  - Dry-run grompp validation (01_em.tpr and SMD pull-code grompp verification)
"""
import json
import os
import shutil
import subprocess
import numpy as np

ROOT = "/data/work/dream"
GMX = "/home/jaeohshin/miniconda3/envs/gro/bin/gmx"
FF_SRC = "/home/jaeohshin/miniconda3/envs/gro/share/gromacs/top/amber99sb-ildn.ff"
DATA_DIR = f"{ROOT}/data/md_sibener_2018"
MDP_TEMPLATE_DIR = f"{ROOT}/md/sibener_2018/mdp"


def run(cmd, cwd, input_text=None):
    print(f"  $ {' '.join(cmd)}")
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        input=input_text,
        text=True,
        capture_output=True,
        check=True,
    )
    return proc.stdout + "\n" + proc.stderr


def parse_gro_atoms(gro_path):
    with open(gro_path) as fh:
        lines = fh.readlines()
    n_atoms = int(lines[1].strip())
    atoms = []
    chains = ("A", "B", "C", "D", "H")
    ch_idx = 0
    prev_resnum = None
    in_protein = True
    for i in range(2, 2 + n_atoms):
        ln = lines[i]
        resnum = int(ln[0:5])
        resname = ln[5:10].strip()
        atomname = ln[10:15].strip()
        atomid = int(ln[15:20])
        x = float(ln[20:28])
        y = float(ln[28:36])
        z = float(ln[36:44])
        if in_protein and resname in ("SOL", "NA", "CL"):
            in_protein = False
        if in_protein:
            if prev_resnum is not None and resnum < prev_resnum:
                ch_idx += 1
            ch = chains[ch_idx]
            prev_resnum = resnum
        else:
            ch = None
        atoms.append((atomid, resnum, resname, atomname, np.array([x, y, z]), ch))
    return atoms


def build_posre_anchor(top_path, atoms, anchor_res_start, anchor_res_end, out_itp):
    anchor_heavy = [
        a[0] for a in atoms
        if a[5] == "A" and anchor_res_start <= a[1] <= anchor_res_end and not a[3].startswith("H")
    ]
    with open(out_itp, "w") as fh:
        fh.write("; Position restraints on HLA-B35 C-terminal stalk only (membrane anchor)\n")
        fh.write("[ position_restraints ]\n")
        fh.write("; atom  funct     fx        fy        fz\n")
        for aid in anchor_heavy:
            fh.write(f"{aid:6d}    1    1000.0    1000.0    1000.0\n")

    with open(top_path) as fh:
        top_txt = fh.read()
    marker = '#include "posre_anchor.itp"'
    if marker not in top_txt:
        insert_block = (
            '\n; Membrane-proximal HLA-B35 C-terminal stalk restraint for SMD\n'
            '#ifdef POSRES_ANCHOR\n'
            '#include "posre_anchor.itp"\n'
            '#endif\n'
        )
        # Insert right before "; Include water topology"
        anchor = "; Include water topology"
        if anchor in top_txt:
            top_txt = top_txt.replace(anchor, insert_block + "\n" + anchor, 1)
        else:
            top_txt += insert_block
        with open(top_path, "w") as fh:
            fh.write(top_txt)
    return len(anchor_heavy)


def write_wrapped_ndx_group(fh, name, indices):
    fh.write(f"\n[ {name} ]\n")
    for i in range(0, len(indices), 15):
        fh.write(" ".join(f"{x:6d}" for x in indices[i:i+15]) + "\n")


def setup_one(pdb_id, info):
    wdir = f"{DATA_DIR}/sys_{pdb_id}"
    if os.path.exists(wdir):
        shutil.rmtree(wdir)
    os.makedirs(wdir, exist_ok=True)
    os.makedirs(f"{wdir}/mdp", exist_ok=True)

    # Local symlink prevents GROMACS conda double-path force-field error
    os.symlink(FF_SRC, f"{wdir}/amber99sb-ildn.ff")

    print(f"\n==================== Setting up {pdb_id.upper()} ({info['label']}) ====================")
    # 1. pdb2gmx
    run(
        [
            GMX, "pdb2gmx",
            "-f", info["aligned_pdb"],
            "-o", "processed.gro",
            "-p", "topol.top",
            "-i", "posre.itp",
            "-ff", "amber99sb-ildn",
            "-water", "tip3p",
            "-ignh", "-merge", "all", "-ss",
        ],
        cwd=wdir,
        input_text="y\n" * 16,
    )

    # 2. Elongated rectangular box aligned with +Z pulling axis
    # span ~ 6.2 x 5.4 x 13.4 nm -> box 9.6 x 8.8 x 20.5 nm leaves ~1.5 nm bottom + ~5.5 nm Z pull space
    run(
        [
            GMX, "editconf",
            "-f", "processed.gro",
            "-o", "boxed.gro",
            "-box", "9.6", "8.8", "20.5",
            "-center", "4.8", "4.4", "8.2",
        ],
        cwd=wdir,
    )

    # 3. Solvate
    run(
        [
            GMX, "solvate",
            "-cp", "boxed.gro",
            "-cs", "spc216.gro",
            "-o", "solvated.gro",
            "-p", "topol.top",
        ],
        cwd=wdir,
    )

    # 4. Neutralize + 150 mM NaCl
    shutil.copyfile(f"{MDP_TEMPLATE_DIR}/01_em.mdp", f"{wdir}/mdp/01_em.mdp")
    run(
        [
            GMX, "grompp",
            "-f", "mdp/01_em.mdp",
            "-c", "solvated.gro",
            "-p", "topol.top",
            "-o", "ions.tpr",
            "-maxwarn", "1",
        ],
        cwd=wdir,
    )
    run(
        [
            GMX, "genion",
            "-s", "ions.tpr",
            "-o", "solv_ions.gro",
            "-p", "topol.top",
            "-pname", "NA",
            "-nname", "CL",
            "-neutral",
            "-conc", "0.15",
        ],
        cwd=wdir,
        input_text="SOL\n",
    )

    # 5. Build custom anchor restraints + index groups using exact (chain, orig_resnum)
    atoms = parse_gro_atoms(f"{wdir}/solv_ions.gro")
    sr = info["seq_ranges"]
    a_min, a_max = sr["A"]["orig_min"], sr["A"]["orig_max"]
    d_max = sr["D"]["orig_max"]
    h_max = sr["H"]["orig_max"]

    anchor_res0, anchor_res1 = a_max - 7, a_max  # Last 8 residues of HLA-B35 C-term stalk
    n_anchor_heavy = build_posre_anchor(
        f"{wdir}/topol.top", atoms, anchor_res0, anchor_res1, f"{wdir}/posre_anchor.itp"
    )

    # Standard index.ndx first
    run(
        [GMX, "make_ndx", "-f", "solv_ions.gro", "-o", "index.ndx"],
        cwd=wdir,
        input_text="q\n",
    )

    protein_atoms = [a for a in atoms if a[5] is not None]

    grp_pmhc = [a[0] for a in protein_atoms if a[5] in ("A", "B", "C")]
    grp_mhc_groove = [a[0] for a in protein_atoms if a[5] == "A" and a[1] <= 180]
    grp_pep = [a[0] for a in protein_atoms if a[5] == "C"]
    grp_tcr = [a[0] for a in protein_atoms if a[5] in ("D", "H")]
    grp_tcr_vab = [a[0] for a in protein_atoms if (a[5] == "D" and a[1] <= 115) or (a[5] == "H" and a[1] <= 120)]

    anchor_ca = [a for a in protein_atoms if a[5] == "A" and anchor_res0 <= a[1] <= anchor_res1 and a[3] == "CA"]
    pull_ca = [
        a for a in protein_atoms
        if ((a[5] == "D" and d_max - 5 <= a[1] <= d_max) or (a[5] == "H" and h_max - 5 <= a[1] <= h_max)) and a[3] == "CA"
    ]
    grp_anchor = [a[0] for a in anchor_ca]
    grp_pull = [a[0] for a in pull_ca]

    # Pick central CA atom as pbcatom for clean PBC COM computation
    def pick_pbcatom(ca_list):
        pts = np.array([a[4] for a in ca_list])
        com = pts.mean(axis=0)
        idx = int(np.argmin(np.linalg.norm(pts - com, axis=1)))
        return ca_list[idx][0], pts[idx], com

    pbcatom1, _, com1 = pick_pbcatom(anchor_ca)
    pbcatom2, _, com2 = pick_pbcatom(pull_ca)
    init_z_dist = float(com2[2] - com1[2])

    with open(f"{wdir}/index.ndx", "a") as fh:
        write_wrapped_ndx_group(fh, "pMHC", grp_pmhc)
        write_wrapped_ndx_group(fh, "MHC_Groove", grp_mhc_groove)
        write_wrapped_ndx_group(fh, "Peptide", grp_pep)
        write_wrapped_ndx_group(fh, "TCR", grp_tcr)
        write_wrapped_ndx_group(fh, "TCR_Vab", grp_tcr_vab)
        write_wrapped_ndx_group(fh, "Anchor_pMHC_Cterm", grp_anchor)
        write_wrapped_ndx_group(fh, "Pull_TCR_Cterm", grp_pull)

    # 6. Copy & personalize all MDP files
    for fname in sorted(os.listdir(MDP_TEMPLATE_DIR)):
        if not fname.endswith(".mdp"):
            continue
        with open(f"{MDP_TEMPLATE_DIR}/{fname}") as fh:
            txt = fh.read()
        txt = txt.replace("__PBCATOM1__", str(pbcatom1)).replace("__PBCATOM2__", str(pbcatom2))
        with open(f"{wdir}/mdp/{fname}", "w") as out:
            out.write(txt)

    # 7. Dry-run grompp validation for ALL stages (01_em .. 07_smd_cf_50pN)
    run(
        [GMX, "grompp", "-f", "mdp/01_em.mdp", "-c", "solv_ions.gro", "-p", "topol.top", "-o", "em.tpr"],
        cwd=wdir,
    )
    run(
        [GMX, "grompp", "-f", "mdp/02_nvt.mdp", "-c", "solv_ions.gro", "-r", "solv_ions.gro", "-p", "topol.top", "-n", "index.ndx", "-o", "nvt_check.tpr"],
        cwd=wdir,
    )
    run(
        [GMX, "grompp", "-f", "mdp/03_npt.mdp", "-c", "solv_ions.gro", "-r", "solv_ions.gro", "-p", "topol.top", "-n", "index.ndx", "-o", "npt_check.tpr", "-maxwarn", "1"],
        cwd=wdir,
    )
    run(
        [GMX, "grompp", "-f", "mdp/04_eq.mdp", "-c", "solv_ions.gro", "-p", "topol.top", "-n", "index.ndx", "-o", "eq_check.tpr", "-maxwarn", "1"],
        cwd=wdir,
    )
    run(
        [GMX, "grompp", "-f", "mdp/05_smd_cv.mdp", "-c", "solv_ions.gro", "-r", "solv_ions.gro", "-p", "topol.top", "-n", "index.ndx", "-o", "smd_cv_check.tpr", "-maxwarn", "1"],
        cwd=wdir,
    )
    run(
        [GMX, "grompp", "-f", "mdp/06_smd_cf_200pN.mdp", "-c", "solv_ions.gro", "-r", "solv_ions.gro", "-p", "topol.top", "-n", "index.ndx", "-o", "smd_cf200_check.tpr", "-maxwarn", "1"],
        cwd=wdir,
    )
    run(
        [GMX, "grompp", "-f", "mdp/07_smd_cf_50pN.mdp", "-c", "solv_ions.gro", "-r", "solv_ions.gro", "-p", "topol.top", "-n", "index.ndx", "-o", "smd_cf50_check.tpr", "-maxwarn", "1"],
        cwd=wdir,
    )
    for fn in ("nvt_check.tpr", "npt_check.tpr", "eq_check.tpr", "smd_cv_check.tpr", "smd_cf200_check.tpr", "smd_cf50_check.tpr"):
        p = f"{wdir}/{fn}"
        if os.path.exists(p):
            os.remove(p)

    n_total = len(atoms)
    n_prot = len(protein_atoms)
    n_na = sum(1 for a in atoms[n_prot:] if a[2] == "NA")
    n_cl = sum(1 for a in atoms[n_prot:] if a[2] == "CL")
    print(f"  [OK] total_atoms={n_total:,} (prot={n_prot:,}, ions={n_na} NA + {n_cl} CL)")
    print(f"  [OK] anchor_heavy={n_anchor_heavy}, pbcatom1={pbcatom1}, pbcatom2={pbcatom2}, init_dZ={init_z_dist:.2f} nm")
    print(f"  [OK] Dry-run grompp passed for em.tpr, nvt_check.tpr, smd_cv_check.tpr, smd_cf200_check.tpr")
    return {
        "workdir": wdir,
        "total_atoms": n_total,
        "protein_atoms": n_prot,
        "n_na": n_na,
        "n_cl": n_cl,
        "pbcatom1": pbcatom1,
        "pbcatom2": pbcatom2,
        "init_dz_nm": round(init_z_dist, 3),
    }


def main():
    with open(f"{DATA_DIR}/prepared/prep_metadata.json") as fh:
        meta = json.load(fh)
    summary = {}
    for pdb_id in ["6bj3", "6bj8"]:
        summary[pdb_id] = setup_one(pdb_id, meta[pdb_id])
    with open(f"{DATA_DIR}/gromacs_setup_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nAll setups verified! Summary -> {DATA_DIR}/gromacs_setup_summary.json")


if __name__ == "__main__":
    main()
