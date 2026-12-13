#!/bin/bash
#SBATCH --job-name=md_6bj8_smd
#SBATCH --partition=normal
#SBATCH --gres=gpu:RTX6000:1
#SBATCH --cpus-per-task=12
#SBATCH --output=/gpfs/jaeohshin/work/dream/data/md_sibener_2018/sys_6bj8/slurm_smd_%j.out
#SBATCH --error=/gpfs/jaeohshin/work/dream/data/md_sibener_2018/sys_6bj8/slurm_smd_%j.err

set -euo pipefail

TAG="${1:-smd_cv}"
case "$TAG" in
  smd_cv)    MDP="mdp/05_smd_cv.mdp" ;;
  smd_cf200) MDP="mdp/06_smd_cf_200pN.mdp" ;;
  smd_cf50)  MDP="mdp/07_smd_cf_50pN.mdp" ;;
  *) echo "Unknown tag: $TAG"; exit 1 ;;
esac

GMX="/home/jaeohshin/miniforge3/envs/gro2026/bin/gmx"
WDIR="/gpfs/jaeohshin/work/dream/data/md_sibener_2018/sys_6bj8"
NTOMP="${SLURM_CPUS_PER_TASK:-12}"
cd "$WDIR"

"$GMX" grompp -f "$MDP" -c eq.gro -r eq.gro -t eq.cpt -p topol.top -n index.ndx -o "${TAG}.tpr"
"$GMX" mdrun -v -deffnm "$TAG" -ntmpi 1 -ntomp "$NTOMP" -nb gpu -pme gpu -bonded gpu -px "${TAG}_pullx.xvg" -pf "${TAG}_pullf.xvg"
