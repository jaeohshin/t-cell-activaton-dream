#!/bin/bash
sbatch -p a100,h100 -c 2 -t 00:05:00 --gres=gpu:1 -o /gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/logs/pycheck.%j.out --wrap="ls -la /gpfs/deepfold/anaconda3/bin/python3 /gpfs/deepfold/casp/casp17/Bio-TRT/.venv-jax/bin/python /home/deepfold/.local/share/uv/python/ /gpfs/deepfold/containers/protenix.sif; ls -la /gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/ 2>/dev/null; apptainer exec -B /gpfs:/gpfs /gpfs/deepfold/containers/protenix.sif python3 -c 'import torch, jax; print(\"torch\", torch.__version__, \"jax\", jax.__version__)'"

