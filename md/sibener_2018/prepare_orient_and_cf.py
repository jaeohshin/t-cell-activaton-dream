"""
Generate posre_eq_orient.itp in a prepared GROMACS sys_* directory and register #ifdef POSRES_ORIENT in topol.top.
Restrains HLA-B35 C-terminal stalk heavy atoms (269-276) in XYZ (1000) + alpha3 base CA atoms (185-268)
in XY only (200, 200, 0) so the complex stays aligned along +Z without constraining Z motion, peptide groove,
or TCR-pMHC dynamics.
"""
import argparse


def parse_chain_a_atoms(gro_path):
    with open(gro_path) as fh:
        lines = fh.readlines()
    n_atoms = int(lines[1].strip())
    chain_a = []
    prev_resnum = None
    for i in range(2, 2 + n_atoms):
        ln = lines[i]
        resnum = int(ln[0:5])
        resname = ln[5:10].strip()
        atomname = ln[10:15].strip()
        atomid = int(ln[15:20])
        if resname in ("SOL", "NA", "CL"):
            break
        if prev_resnum is not None and resnum < prev_resnum:
            break  # Left Chain A
        prev_resnum = resnum
        chain_a.append((atomid, resnum, atomname))
    return chain_a


def patch_dir(wdir):
    gro = f"{wdir}/npt.gro"
    atoms_a = parse_chain_a_atoms(gro)
    itp_path = f"{wdir}/posre_eq_orient.itp"
    n_stalk = 0
    n_a3 = 0
    with open(itp_path, "w") as fh:
        fh.write("; Orientation-stabilizing restraints for HLA-B35 C-term stalk + alpha3 XY base\n")
        fh.write("[ position_restraints ]\n")
        fh.write("; atom  funct     fx        fy        fz\n")
        for aid, rnum, aname in atoms_a:
            if 269 <= rnum <= 276 and not aname.startswith("H"):
                fh.write(f"{aid:6d}    1    1000.0    1000.0    1000.0\n")
                n_stalk += 1
            elif 185 <= rnum <= 268 and aname == "CA":
                fh.write(f"{aid:6d}    1     200.0     200.0       0.0\n")
                n_a3 += 1

    top_path = f"{wdir}/topol.top"
    with open(top_path) as fh:
        txt = fh.read()
    marker = '#include "posre_eq_orient.itp"'
    if marker not in txt:
        block = (
            '\n; Orientation-stabilized equilibration restraint (C-term stalk + alpha3 XY)\n'
            '#ifdef POSRES_ORIENT\n'
            '#include "posre_eq_orient.itp"\n'
            '#endif\n'
        )
        target = "; Include water topology"
        if target in txt:
            txt = txt.replace(target, block + "\n" + target, 1)
        else:
            txt += block
        with open(top_path, "w") as fh:
            fh.write(txt)
    print(f"[OK] {wdir}: wrote posre_eq_orient.itp (stalk_heavy={n_stalk}, alpha3_CA_XY={n_a3})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wdir")
    args = ap.parse_args()
    patch_dir(args.wdir)

