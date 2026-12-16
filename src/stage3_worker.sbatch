#!/bin/bash
# Stage 3 shared-pool worker (docs/08 §8.8).
#
# One worker pool for BOTH cluster engines instead of one array per engine.
# Fixed shards end when the slowest worker ends; a queue lets a fast GPU take
# more chunks so every worker finishes together. Measured per complex in stage 2
# and in the dedicated timing job 497760:
#
#     AF3   H100 NVL  15.9 s   <- 2.9x faster than A40, 3.5x faster than A10
#     AF3   A40       45.5 s
#     AF3   A10       55.6 s
#     PT2   H100      22.3 s   (50 rows in 18.6 min)
#     PT2   A100      24.3 s   (50 rows in 20.2 min)
#     Boltz 4090      19.5 s
#
# So AF3 is strongly GPU-bound and Protenix is not. Submit AF3-preferring
# workers to the fast partitions only, and Protenix-preferring workers to every
# partition, since for Protenix an A40 costs almost nothing extra.
#
# Boltz-2 runs here from /gpfs/jaeohshin/work/dream/boltz_wheel, a byte-identical
# copy of the local 2.2.1 package (all 107 .py files md5-matched). The venv's own
# editable install is a different commit (b1ebfc4) whose confidence.py,
# confidencev2.py and boltz2.py differ from the wheel, so PYTHONPATH must point
# at the copy and the job logs which file it imported.
#
# Each worker prefers the engine it started on and only switches when that
# engine's queue is empty, so the per-invocation start-up cost (AF3 JAX compile,
# Protenix checkpoint load) is paid once per worker per engine, not per chunk.
# Every complex is 402-420 tokens, so --buckets=512 means ONE AF3 compile.
#
#SBATCH -J s3w
#SBATCH -p h100,h200,a100,a100_pcie
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 2-00:00:00
#SBATCH --array=0-4%5
#SBATCH -o /gpfs/jaeohshin/work/dream/immrep25_full10k/stage3/logs/w_%A_%a.out
#SBATCH -e /gpfs/jaeohshin/work/dream/immrep25_full10k/stage3/logs/w_%A_%a.err
set -uo pipefail          # NOT -e: a failed chunk must be recorded, not kill the worker

S=/gpfs/jaeohshin/work/dream/immrep25_full10k/stage3
ID=${SLURM_ARRAY_TASK_ID:-0}
NODE=$(hostname -s)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
echo "WORKER=$ID NODE=$NODE GPU=$GPU START=$(date -Is)"

SIF=/gpfs/deepfold/containers/alphafold3.sif
DB=/gpfs/database/af3
PTX_REPO=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/external/Protenix
PTX_PY=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin/python
export PROTENIX_ROOT_DIR=/gpfs/jaeohshin/work/dream/vdjdb_af3_100/pt2_test100/protenix_root
export PATH="/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/protenix/bin:$PATH"
export PYTHONPATH="$PTX_REPO:${PYTHONPATH:-}"
export LAYERNORM_TYPE=torch
BOLTZ_PY=/gpfs/jaeohshin/casp17_mosaic/mosaic-pl/.venvs/boltz/bin/python
BOLTZ_PKG=/gpfs/jaeohshin/work/dream/boltz_wheel
BOLTZ_CACHE_DIR=$HOME/.boltz
PYTHONPATH="$BOLTZ_PKG" "$BOLTZ_PY" -c "import boltz; print('boltz imported from:', boltz.__file__)"

mkdir -p "$S/jc/$ID"
SRC=/gpfs/jaeohshin/work/dream/immrep25_af3/fast_bench/jax_cache
if [ -d "$SRC" ] && [ ! -f "$S/jc/$ID/.copied" ]; then
  cp -rn "$SRC"/* "$S/jc/$ID/" 2>/dev/null || true
  touch "$S/jc/$ID/.copied"
fi

# Claim the next unclaimed chunk of one engine. mkdir is atomic on GPFS, so of
# two workers racing for the same chunk exactly one wins and the other moves on.
claim() {
  local e=$1 c n
  [ -d "$S/queue/$e" ] || return 1
  for c in "$S/queue/$e"/chunk_*; do
    [ -e "$c" ] || continue
    n=$(basename "$c"); n=${n%.json}
    if mkdir "$S/claims/$e/$n" 2>/dev/null; then
      printf '%s %s %s\n' "$NODE" "$GPU" "$(date -Is)" > "$S/claims/$e/$n/start"
      echo "$n"; return 0
    fi
  done
  return 1
}

run_af3() {
  apptainer exec --nv -B /gpfs:/gpfs "$SIF" \
    python /app/alphafold/run_alphafold.py \
      --input_dir="$S/queue/af3/$1" \
      --output_dir="$S/af3_out" \
      --db_dir="$DB" --model_dir="$DB" \
      --jax_compilation_cache_dir="$S/jc/$ID" \
      --buckets=512 --num_diffusion_samples=5 \
      --norun_data_pipeline --run_inference --force_output_dir
}

run_boltz() {
  ( cd "$S" && PYTHONPATH="$BOLTZ_PKG" "$BOLTZ_PY" -c "from boltz.main import cli; cli()" \
      predict "queue/boltz/$1" \
      --out_dir out \
      --cache "$BOLTZ_CACHE_DIR" \
      --model boltz2 \
      --recycling_steps 3 \
      --sampling_steps 200 \
      --diffusion_samples 5 \
      --output_format pdb \
      --write_full_pae \
      --num_workers 2 )
}

run_pt2() {
  ( cd "$PTX_REPO" && "$PTX_PY" "$PTX_REPO/runner/inference.py" \
      --model_name protenix-v2 \
      --input_json_path "$S/queue/pt2/$1.json" \
      --dump_dir "$S/pt2_out" \
      --load_checkpoint_dir "$PROTENIX_ROOT_DIR/checkpoint" \
      --use_msa true --use_template false --use_seeds_in_json true \
      --model.N_cycle 10 --sample_diffusion.N_sample 5 --sample_diffusion.N_step 200 \
      --triangle_attention cuequivariance --triangle_multiplicative cuequivariance \
      --need_atom_confidence false )
}

# PREFER comes from --export on the sbatch line; see src/launch_stage3.sh.
# ENGINES is the fallback order once the preferred engine's queue is empty.
PREFER=${PREFER:-af3}
ENGINES=${ENGINES:-af3 pt2 boltz}
NDONE=0; NFAIL=0

while true; do
  ENG=""; CH=""
  for e in $PREFER $ENGINES; do
    if CH=$(claim "$e"); then ENG=$e; break; fi
  done
  [ -z "$ENG" ] && break
  [ -z "${CH:-}" ] && break
  PREFER=$ENG

  T0=$(date +%s)
  echo "CLAIM worker=$ID engine=$ENG chunk=$CH at=$(date -Is)"
  case "$ENG" in
    af3)   run_af3   "$CH"; RC=$? ;;
    pt2)   run_pt2   "$CH"; RC=$? ;;
    boltz) run_boltz "$CH"; RC=$? ;;
  esac
  EL=$(( $(date +%s) - T0 ))

  if [ "$RC" -eq 0 ]; then
    printf '%s %s %s %s\n' "$NODE" "$GPU" "$EL" "$(date -Is)" > "$S/claims/$ENG/$CH/done"
    NDONE=$((NDONE+1))
    echo "DONE worker=$ID engine=$ENG chunk=$CH elapsed=${EL}s"
  else
    printf '%s %s rc=%s %s\n' "$NODE" "$GPU" "$RC" "$(date -Is)" > "$S/claims/$ENG/$CH/failed"
    NFAIL=$((NFAIL+1))
    echo "FAIL worker=$ID engine=$ENG chunk=$CH rc=$RC elapsed=${EL}s"
  fi
done

echo "WORKER=$ID EXIT chunks_done=$NDONE chunks_failed=$NFAIL at=$(date -Is)"
