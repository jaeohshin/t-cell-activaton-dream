#!/bin/bash
#SBATCH --job-name=md_6bj8_eq
#SBATCH --partition=normal
#SBATCH --gres=gpu:RTX6000:1
#SBATCH --cpus-per-task=12
#SBATCH --output=/gpfs/jaeohshin/work/dream/data/md_sibener_2018/sys_6bj8/slurm_%j.out
#SBATCH --error=/gpfs/jaeohshin/work/dream/data/md_sibener_2018/sys_6bj8/slurm_%j.err

set -euo pipefail

GMX="/home/jaeohshin/miniforge3/envs/gro2026/bin/gmx"
WDIR="/gpfs/jaeohshin/work/dream/data/md_sibener_2018/sys_6bj8"
NTOMP="${SLURM_CPUS_PER_TASK:-12}"
GPU_MD_FLAGS=(-ntmpi 1 -ntomp "$NTOMP" -nb gpu -pme gpu -bonded gpu)

cd "$WDIR"
echo "Node: $(hostname) | GPUs: ${CUDA_VISIBLE_DEVICES:-unset} | CPUs: $NTOMP"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

echo "=== [6bj8] Stage 1: Energy Minimization ==="
"$GMX" grompp -f mdp/01_em.mdp -c solv_ions.gro -p topol.top -o em.tpr
"$GMX" mdrun -v -deffnm em -ntmpi 1 -ntomp "$NTOMP" -nb gpu

echo "=== [6bj8] Stage 2: 100 ps NVT (310 K, POSRES) ==="
"$GMX" grompp -f mdp/02_nvt.mdp -c em.gro -r em.gro -p topol.top -n index.ndx -o nvt.tpr
"$GMX" mdrun -v -deffnm nvt "${GPU_MD_FLAGS[@]}" -update gpu

echo "=== [6bj8] Stage 3: 500 ps NPT (310 K, 1 bar, POSRES) ==="
"$GMX" grompp -f mdp/03_npt.mdp -c nvt.gro -r nvt.gro -t nvt.cpt -p topol.top -n index.ndx -o npt.tpr
"$GMX" mdrun -v -deffnm npt "${GPU_MD_FLAGS[@]}" -update gpu

echo "=== [6bj8] Stage 4: 20 ns Equilibrium MD (Unrestrained) ==="
"$GMX" grompp -f mdp/04_eq.mdp -c npt.gro -t npt.cpt -p topol.top -n index.ndx -o eq.tpr
"$GMX" mdrun -v -deffnm eq "${GPU_MD_FLAGS[@]}" -update gpu

echo "=== [6bj8] Completed 20 ns Equilibrium MD ==="
