#!/usr/bin/env bash
set -euo pipefail

# Sibener et al. (Cell 2018) TCR55-HLA-B*35:01 MD + Steered MD runner for RTX 4090
# Usage:
#   ./run_md_pipeline.sh <6bj3|6bj8> <stage>
# Stages:
#   eq         : EM -> 100 ps NVT -> 500 ps NPT -> 20 ns Equilibrium MD
#   smd_cv     : 10 ns Constant-Velocity SMD (0.5 nm/ns along +Z) from eq.gro/cpt
#   smd_cf200  : 20 ns Constant-Force SMD (200 pN along +Z) from eq.gro/cpt
#   smd_cf50   : 50 ns Constant-Force SMD (50 pN along +Z) from eq.gro/cpt
#   all        : eq + smd_cv + smd_cf200

SYS="${1:-}"
STAGE="${2:-eq}"
if [[ "$SYS" != "6bj3" && "$SYS" != "6bj8" ]]; then
  echo "Usage: $0 <6bj3|6bj8> <eq|smd_cv|smd_cf200|smd_cf50|all>"
  exit 1
fi

GMX="/home/jaeohshin/miniconda3/envs/gro/bin/gmx"
WDIR="/data/work/dream/data/md_sibener_2018/sys_${SYS}"
NTOMP="${NTOMP:-16}"
GPU_MD_FLAGS=(-ntmpi 1 -ntomp "$NTOMP" -nb gpu -pme gpu -bonded gpu)

cd "$WDIR"

run_eq() {
  echo "=== [$SYS] Stage 1: Energy Minimization ==="
  "$GMX" grompp -f mdp/01_em.mdp -c solv_ions.gro -p topol.top -o em.tpr
  "$GMX" mdrun -v -deffnm em -ntmpi 1 -ntomp "$NTOMP" -nb gpu

  echo "=== [$SYS] Stage 2: 100 ps NVT (310 K, POSRES) ==="
  "$GMX" grompp -f mdp/02_nvt.mdp -c em.gro -r em.gro -p topol.top -n index.ndx -o nvt.tpr
  "$GMX" mdrun -v -deffnm nvt "${GPU_MD_FLAGS[@]}" -update gpu

  echo "=== [$SYS] Stage 3: 500 ps NPT (310 K, 1 bar, POSRES) ==="
  "$GMX" grompp -f mdp/03_npt.mdp -c nvt.gro -r nvt.gro -t nvt.cpt -p topol.top -n index.ndx -o npt.tpr
  "$GMX" mdrun -v -deffnm npt "${GPU_MD_FLAGS[@]}" -update gpu

  echo "=== [$SYS] Stage 4: 20 ns Equilibrium MD (Unrestrained) ==="
  "$GMX" grompp -f mdp/04_eq.mdp -c npt.gro -t npt.cpt -p topol.top -n index.ndx -o eq.tpr
  "$GMX" mdrun -v -deffnm eq "${GPU_MD_FLAGS[@]}" -update gpu
}

run_smd() {
  local mdp_file="$1"
  local tag="$2"
  if [[ ! -f eq.gro || ! -f eq.cpt ]]; then
    echo "ERROR: eq.gro / eq.cpt missing in $WDIR. Run 'eq' first."
    exit 1
  fi
  echo "=== [$SYS] Steered MD: $tag ==="
  "$GMX" grompp -f "$mdp_file" -c eq.gro -r eq.gro -t eq.cpt -p topol.top -n index.ndx -o "${tag}.tpr"
  # Note: pull=yes runs integrator update on CPU while NB/PME/bonded stay on RTX 4090 GPU
  "$GMX" mdrun -v -deffnm "$tag" "${GPU_MD_FLAGS[@]}" -px "${tag}_pullx.xvg" -pf "${tag}_pullf.xvg"
}

case "$STAGE" in
  eq)        run_eq ;;
  smd_cv)    run_smd "mdp/05_smd_cv.mdp" "smd_cv" ;;
  smd_cf200) run_smd "mdp/06_smd_cf_200pN.mdp" "smd_cf200" ;;
  smd_cf50)  run_smd "mdp/07_smd_cf_50pN.mdp" "smd_cf50" ;;
  all)
    run_eq
    run_smd "mdp/05_smd_cv.mdp" "smd_cv"
    run_smd "mdp/06_smd_cf_200pN.mdp" "smd_cf200"
    ;;
  *)
    echo "Unknown stage: $STAGE"
    exit 1
    ;;
esac

