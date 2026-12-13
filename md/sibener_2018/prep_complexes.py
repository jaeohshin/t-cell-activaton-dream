"""
Clean PDB preparation for Sibener et al. (Cell 2018) TCR55-HLA-B*35:01 complexes:
  - 6BJ3: TCR55 + HIV Pol448-456 (IPLTEEAEL) / HLA-B*35:01 (Non-agonist, slip bond)
  - 6BJ8: TCR55 + Pep20 (VPLTEDAEL) / HLA-B*35:01 (Agonist, catch bond)

Steps:
  1. Extract chains A (HLA-B35), B (beta2m), C (peptide), D (TCRalpha), H (TCRbeta).
  2. Keep only altloc ' ' or 'A' (preserves all 8 intact disulfides at ~2.03 A).
  3. Rebuild only missing heavy sidechain atoms via PDBFixer (no terminal loop fabrication).
  4. Align complex so Anchor(pMHC C-term) -> Pull(TCR C-term) points along +Z.
  5. Write cleaned PDB and residue-range metadata JSON for GROMACS setup.
"""
import gzip
import json
import os
import tempfile
import numpy as np
from pdbfixer import PDBFixer
from openmm.app import PDBFile

ROOT = "/data/work/dream"
RAW_DIR = f"{ROOT}/data/md_sibener_2018/raw_pdb"
OUT_DIR = f"{ROOT}/data/md_sibener_2018/prepared"
KEEP_CHAINS = ("A", "B", "C", "D", "H")


def extract_clean_protein(raw_pdb_gz: str, tmp_pdb: str):
    lines = []
    seen_chains = set()
    with gzip.open(raw_pdb_gz, "rt") as fh:
        for ln in fh:
            if not ln.startswith("ATOM  "):
                continue
            ch = ln[21]
            if ch not in KEEP_CHAINS:
                continue
            alt = ln[16]
            if alt not in (" ", "A"):
                continue
            # Clear altloc marker so PDBFixer / GROMACS see a single conformation
            ln_clean = ln[:16] + " " + ln[17:]
            lines.append(ln_clean)
            seen_chains.add(ch)
    with open(tmp_pdb, "w") as out:
        for ch in KEEP_CHAINS:
            ch_lines = [l for l in lines if l[21] == ch]
            if ch_lines:
                out.writelines(ch_lines)
                out.write("TER\n")
        out.write("END\n")
    return sorted(seen_chains)


def fix_missing_sidechains(tmp_in: str, tmp_out: str):
    fixer = PDBFixer(filename=tmp_in)
    fixer.findMissingResidues()
    # Do not fabricate missing terminal residues; preserve crystal chain ends
    fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    missing_summary = {str(res): [a.name for a in atoms] for res, atoms in fixer.missingAtoms.items()}
    fixer.addMissingAtoms()
    with open(tmp_out, "w") as fh:
        PDBFile.writeFile(fixer.topology, fixer.positions, fh, keepIds=True)
    return missing_summary


def align_long_axis_to_z(in_pdb: str, out_pdb: str):
    """Orient complex so Anchor(A C-term) -> Pull(D+H C-terms) points along +Z."""
    with open(in_pdb) as fh:
        lines = fh.readlines()

    atoms = []
    by_chain_res = {}
    for idx, ln in enumerate(lines):
        if not ln.startswith("ATOM  "):
            continue
        ch = ln[21]
        resi = int(ln[22:26])
        aname = ln[12:16].strip()
        xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
        atoms.append((idx, ch, resi, aname, xyz))
        by_chain_res.setdefault(ch, set()).add(resi)

    res_ranges = {ch: (min(rs), max(rs)) for ch, rs in by_chain_res.items()}
    a_max = res_ranges["A"][1]
    d_max = res_ranges["D"][1]
    h_max = res_ranges["H"][1]

    anchor_pts = [xyz for _, ch, resi, aname, xyz in atoms
                  if ch == "A" and resi >= a_max - 8 and aname == "CA"]
    pull_pts = [xyz for _, ch, resi, aname, xyz in atoms
                if ((ch == "D" and resi >= d_max - 6) or (ch == "H" and resi >= h_max - 6)) and aname == "CA"]

    p0 = np.mean(anchor_pts, axis=0)
    p1 = np.mean(pull_pts, axis=0)
    vec = p1 - p0
    vec /= np.linalg.norm(vec)

    # Rotate vec onto +Z = [0, 0, 1] using Rodrigues rotation formula
    z_axis = np.array([0.0, 0.0, 1.0])
    v = np.cross(vec, z_axis)
    c = float(np.dot(vec, z_axis))
    if np.linalg.norm(v) < 1e-8:
        rot = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
        rot = np.eye(3) + vx + (vx @ vx) * (1.0 / (1.0 + c))

    all_xyz = np.array([a[4] for a in atoms])
    center = all_xyz.mean(axis=0)
    rot_xyz = (all_xyz - center) @ rot.T

    # Shift so min z is +1.5 nm (15 A) for clean box indexing
    rot_xyz[:, 2] -= rot_xyz[:, 2].min() - 15.0

    # Replace coordinates in PDB lines
    atom_ptr = 0
    new_lines = []
    for ln in lines:
        if ln.startswith("ATOM  "):
            x, y, z = rot_xyz[atom_ptr]
            atom_ptr += 1
            ln = f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}"
        new_lines.append(ln)

    with open(out_pdb, "w") as fh:
        fh.writelines(new_lines)

    # Compute sequential GROMACS residue numbering (1-based continuous across A, B, C, D, H)
    seq_ranges = {}
    cursor = 1
    for ch in KEEP_CHAINS:
        n_res = len(by_chain_res[ch])
        seq_ranges[ch] = {
            "orig_min": int(res_ranges[ch][0]),
            "orig_max": int(res_ranges[ch][1]),
            "n_res": int(n_res),
            "gmx_start": int(cursor),
            "gmx_end": int(cursor + n_res - 1),
        }
        cursor += n_res

    span_nm = (rot_xyz.max(axis=0) - rot_xyz.min(axis=0)) / 10.0
    return {
        "span_nm": [round(float(x), 3) for x in span_nm],
        "n_atoms_noH": int(len(atoms)),
        "seq_ranges": seq_ranges,
        "total_res": int(cursor - 1),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    meta = {}
    for pdb_id, label in [("6bj3", "TCR55_HIV_slip"), ("6bj8", "TCR55_Pep20_catch")]:
        raw_gz = f"{RAW_DIR}/pdb_0000{pdb_id}.pdb.gz"
        with tempfile.TemporaryDirectory() as tmpd:
            tmp_extract = f"{tmpd}/{pdb_id}_extract.pdb"
            tmp_fixed = f"{tmpd}/{pdb_id}_fixed.pdb"
            chains = extract_clean_protein(raw_gz, tmp_extract)
            missing_fixed = fix_missing_sidechains(tmp_extract, tmp_fixed)
            out_pdb = f"{OUT_DIR}/{pdb_id}_aligned.pdb"
            geom = align_long_axis_to_z(tmp_fixed, out_pdb)
        meta[pdb_id] = {
            "label": label,
            "chains": chains,
            "rebuilt_sidechains": len(missing_fixed),
            **geom,
            "aligned_pdb": out_pdb,
        }
        print(f"[{pdb_id.upper()} - {label}] atoms_noH={geom['n_atoms_noH']}, "
              f"total_res={geom['total_res']}, rebuilt_sidechains={len(missing_fixed)}, "
              f"span_nm={geom['span_nm']}")

    with open(f"{OUT_DIR}/prep_metadata.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"Saved {OUT_DIR}/prep_metadata.json")


if __name__ == "__main__":
    main()

