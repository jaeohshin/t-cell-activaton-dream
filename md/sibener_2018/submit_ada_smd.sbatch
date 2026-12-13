#!/bin/bash
#SBATCH --job-name=md_smd
#SBATCH --partition=normal
#SBATCH --gres=gpu:RTX6000:1
#SBATCH --cpus-per-task=12
#SBATCH --output=/gpfs/jaeohshin/work/dream/data/md_sibener_2018/slurm_smd_%j.out
#SBATCH --error=/gpfs/jaeohshin/work/dream/data/md_sibener_2018/slurm_smd_%j.err

set -euo pipefail

SYS="${1:-6bj3}"
TAG="${2:-smd_cv}"

case "$SYS" in
  6bj3|6bj8) ;;
  *) echo "Unknown system: $SYS (expected 6bj3 or 6bj8)"; exit 1 ;;
esac

case "$TAG" in
  smd_cv)    MDP="mdp/05_smd_cv.mdp" ;;
  smd_cf200) MDP="mdp/06_smd_cf_200pN.mdp" ;;
  smd_cf50)  MDP="mdp/07_smd_cf_50pN.mdp" ;;
  *) echo "Unknown SMD tag: $TAG"; exit 1 ;;
esac

GMX="/home/jaeohshin/miniforge3/envs/gro2026/bin/gmx"
WDIR="/gpfs/jaeohshin/work/dream/data/md_sibener_2018/sys_${SYS}"
NTOMP="${SLURM_CPUS_PER_TASK:-12}"

cd "$WDIR"
echo "Host: $(hostname) | System: $SYS | Tag: $TAG | CPUs: $NTOMP | GPUs: ${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

"$GMX" grompp -f "$MDP" -c eq.gro -r eq.gro -t eq.cpt -p topol.top -n index.ndx -o "${TAG}.tpr"
"$GMX" mdrun -v -deffnm "$TAG" -ntmpi 1 -ntomp "$NTOMP" -nb gpu -pme gpu -bonded gpu -px "${TAG}_pullx.xvg" -pf "${TAG}_pullf.xvg"
echo "=== [$SYS] Completed $TAG ==="

