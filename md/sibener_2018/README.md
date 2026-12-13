# Sibener et al. (Cell 2018) — TCR55–HLA-B*35:01 All-Atom MD / Steered MD Setup

Reference: Sibener LV, Fernandes RA, Kolawole EM, ..., Vale RD, Garcia KC. *Isolation of a Structural Mechanism for Uncoupling T Cell Receptor Signaling from Peptide-MHC Binding.* **Cell** 174(3): 672–687.e27 (2018), PMID `30053426`.

---

## 1. Benchmark Comparison Pair Ready to Run

Both complexes share **identical `TCR55` (`D`/`H`) and `HLA-B*35:01` (`A`) + `β2m` (`B`)** and have **0 internal missing crystal loops**:

| System | Peptide (`C`, 9-mer) | Role in Sibener et al. (2018) | Atoms (`150 mM NaCl`) | Setup Dir |
| :--- | :--- | :--- | :---: | :--- |
| **`6BJ3`** | `IPLTEEAEL` (`HIV Pol448–456`) | High affinity, **non-agonist (Slip bond)** | `185,533` (`13,021` prot) | `/data/work/dream/data/md_sibener_2018/sys_6bj3` |
| **`6BJ8`** | `VPLTEDAEL` (`Pep20`, P1 I→V, P6 E→D) | Matched affinity, **potent agonist (Catch bond)** | `185,343` (`12,958` prot) | `/data/work/dream/data/md_sibener_2018/sys_6bj8` |

---

## 2. Physics & Setup Decisions

- **Engine & Force Field:** GROMACS `2024.5` (`gro` conda env) with CUDA GPU acceleration, `amber99sb-ildn`, `TIP3P` water, `150 mM NaCl`, temperature `310 K` (`V-rescale`), pressure `1 bar` (`C-rescale` during equilibration).
- **Crystal Cleanup (`prep_complexes.py`):** Kept `altloc A` (preserving all 8 intact disulfide bonds at ~2.03 Å, including the `D161–H171` interchain Cα–Cβ disulfide) and rebuilt missing surface sidechains (`21` in `6BJ3`, `11` in `6BJ8`) via `PDBFixer` without fabricating terminal extensions.
- **Pulling Axis & Box (`9.6 × 8.8 × 20.5 nm`):** Complex rotated so `Anchor(HLA C-term) → Pull(TCR C-term)` aligns with `+Z`, providing `~5.5 nm` Z pulling headroom without periodic self-interaction.
- **Membrane-Proximal Anchor & Unrestrained Interface:** During SMD (`05_smd_cv`, `06_smd_cf_200pN`, `07_smd_cf_50pN`), **only** the last 8 residues of HLA-B\*35 C-terminal stalk (`posre_anchor.itp`, `72` heavy atoms) are position-restrained (`-DPOSRES_ANCHOR`). The MHC groove, peptide, and entire TCRαβ remain unrestrained to tilt and form force-induced catch bonds.
- **Constant-Force Sign Convention:** Verified GROMACS `pull-coord1-type = constant-force` uses $F_{\text{applied}} = -\text{k} \cdot \vec{v}$ (`1 pN = 0.602214 kJ/mol/nm`), so negative `pull-coord1-k` pulls `Pull_TCR_Cterm` in `+Z` away from `Anchor_pMHC_Cterm`.

---

## 3. Directory Layout & How to Run When Ready

- `prep_complexes.py` — Extracts clean chains, repairs missing sidechains, aligns long axis to `+Z`.
- `setup_gromacs.py` — Builds `topol.top`, `posre_anchor.itp`, `index.ndx`, solvent/ions, personalized `.mdp` files, and runs `grompp` validation across all 7 stages.
- `mdp/` — `01_em`, `02_nvt` (100 ps), `03_npt` (500 ps), `04_eq` (20 ns), `05_smd_cv` (10 ns @ 0.5 nm/ns), `06_smd_cf_200pN` (20 ns @ 200 pN), `07_smd_cf_50pN` (50 ns @ 50 pN).
- `run_md_pipeline.sh` — Executes equilibration & SMD on RTX 4090.
- `analyze_smd.py` — Summarizes peak rupture force, rupture work, `dZ` unbinding time, and 3.5 Å polar contacts across trajectories.

```bash
chmod +x /data/work/dream/md/sibener_2018/run_md_pipeline.sh

# 1) Equilibrate both systems (EM -> NVT -> NPT -> 20 ns Eq)
/data/work/dream/md/sibener_2018/run_md_pipeline.sh 6bj3 eq
/data/work/dream/md/sibener_2018/run_md_pipeline.sh 6bj8 eq

# 2) Run Steered MD (e.g., Constant Velocity or 200 pN / 50 pN Constant Force)
/data/work/dream/md/sibener_2018/run_md_pipeline.sh 6bj3 smd_cv
/data/work/dream/md/sibener_2018/run_md_pipeline.sh 6bj8 smd_cv

# 3) Compare 6BJ3 (Slip) vs 6BJ8 (Catch)
/home/jaeohshin/miniconda3/envs/gro/bin/python /data/work/dream/md/sibener_2018/analyze_smd.py --tag smd_cv
```

