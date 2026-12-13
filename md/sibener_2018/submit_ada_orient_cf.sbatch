#!/bin/bash
#SBATCH --job-name=md_orient_cf
#SBATCH --partition=normal
#SBATCH --gres=gpu:RTX4090:1
#SBATCH --exclude=ada-004
#SBATCH --cpus-per-task=12
#SBATCH --output=/gpfs/jaeohshin/work/dream/data/md_sibener_2018/slurm_%x_%j.out
#SBATCH --error=/gpfs/jaeohshin/work/dream/data/md_sibener_2018/slurm_%x_%j.err

set -euo pipefail

SYS_NAME="${1:?Usage: sbatch submit_ada_orient_cf.sbatch <6bj3|6bj8> <eq_orient|smd_cf200|smd_cf50>}"
STAGE="${2:?Usage: sbatch submit_ada_orient_cf.sbatch <6bj3|6bj8> <eq_orient|smd_cf200|smd_cf50>}"

GMX="/home/jaeohshin/miniforge3/envs/gro2026/bin/gmx"
WDIR="/gpfs/jaeohshin/work/dream/data/md_sibener_2018/sys_${SYS_NAME}"
NTOMP="${SLURM_CPUS_PER_TASK:-12}"
cd "$WDIR"

case "$STAGE" in
  eq_orient)
    "$GMX" grompp -f mdp/04b_eq_orient.mdp -c npt.gro -r npt.gro -t npt.cpt -p topol.top -n index.ndx -o eq_orient.tpr -maxwarn 1
    "$GMX" mdrun -v -deffnm eq_orient -ntmpi 1 -ntomp "$NTOMP" -nb gpu -pme gpu -bonded gpu
    ;;
  smd_cf200)
    "$GMX" grompp -f mdp/06_smd_cf_200pN.mdp -c eq_orient.gro -r eq_orient.gro -t eq_orient.cpt -p topol.top -n index.ndx -o smd_cf200.tpr -maxwarn 1
    "$GMX" mdrun -v -deffnm smd_cf200 -ntmpi 1 -ntomp "$NTOMP" -nb gpu -pme gpu -bonded gpu -px smd_cf200_pullx.xvg -pf smd_cf200_pullf.xvg
    ;;
  smd_cf50)
    "$GMX" grompp -f mdp/07_smd_cf_50pN.mdp -c eq_orient.gro -r eq_orient.gro -t eq_orient.cpt -p topol.top -n index.ndx -o smd_cf50.tpr -maxwarn 1
    "$GMX" mdrun -v -deffnm smd_cf50 -ntmpi 1 -ntomp "$NTOMP" -nb gpu -pme gpu -bonded gpu -px smd_cf50_pullx.xvg -pf smd_cf50_pullf.xvg
    ;;
  *)
    echo "Unknown stage: $STAGE"; exit 1 ;;
esac

