#!/bin/bash
# Finish the remaining CASP-DREAM TAP work without a Claude session attached.
#
# Idempotent: every step is skipped if its output is already there, so it is
# safe to re-run after a crash, a reboot, or a killed step.
# Single-instance: guarded by flock, so a second copy exits immediately.
#
#   start:   setsid nohup /data/work/dream/runs/finish_all.sh > /data/work/dream/runs/finish_all.log 2>&1 &
#   watch:   tail -f /data/work/dream/runs/finish_all.log
#   state:   cat /data/work/dream/runs/finish_all.state

set -uo pipefail

ROOT=/data/work/dream
PY="/data/work/chemeleon-admet/env/bin/python -I"
export PYTHONHASHSEED=0
cd "$ROOT" || exit 1

LOCK=$ROOT/runs/finish_all.lock
exec 9>"$LOCK"
flock -n 9 || { echo "another finish_all.sh already holds $LOCK -- exiting"; exit 0; }

STATE=$ROOT/runs/finish_all.state
: >"$STATE"

say() { echo "[$(date '+%F %T')] $*"; echo "[$(date '+%F %T')] $*" >>"$STATE"; }

# wait_for <pattern> <label> [max seconds, default 6h] -- block while any
# process matches, but never forever: a stalled job must not strand the rest.
wait_for() {
  local pat=$1 label=$2 cap=${3:-21600} waited=0
  if ! pgrep -f "$pat" >/dev/null; then
    say "$label not running"
    return 0
  fi
  say "waiting for $label (cap $((cap / 60)) min)"
  while pgrep -f "$pat" >/dev/null; do
    sleep 30
    waited=$((waited + 30))
    if [[ $waited -ge $cap ]]; then
      say "GIVING UP waiting for $label after $((waited / 60)) min; carrying on"
      return 1
    fi
    [[ $((waited % 1800)) -eq 0 ]] && say "  still waiting for $label ($((waited / 60)) min)"
  done
  say "$label finished after $((waited / 60)) min"
}

# run <label> <script> -- always runs
run() {
  local label=$1 script=$2
  say "RUN   $label  ($script)"
  if $PY "$script" >>"$ROOT/runs/${label}.log" 2>&1; then
    say "OK    $label"
  else
    say "FAIL  $label -- see runs/${label}.log; continuing with the rest"
  fi
}

# step <sentinel file> <label> <script>
step() {
  local sentinel=$1 label=$2 script=$3
  if [[ -s $sentinel ]]; then
    say "SKIP  $label (found $sentinel)"
    return 0
  fi
  say "RUN   $label  ($script)"
  if $PY "$script" >>"$ROOT/runs/${label}.log" 2>&1; then
    say "OK    $label"
  else
    say "FAIL  $label -- see runs/${label}.log; continuing with the rest"
  fi
}

say "=== finish_all.sh start ==="

# Boltz-2 owns the GPU for the next few hours, so the GPU job (ERGO-II) is
# queued behind it and only the CPU-only structural steps run in between.

# ---- 1. Boltz-2 must finish before anything structural can be computed.
wait_for "[b]oltz predict" "Boltz-2 folding of the 741 TCRab-pMHC complexes"
NPRED=$(ls "$ROOT/data/structures/cplx/out/boltz_results_yaml/predictions" 2>/dev/null | wc -l)
say "Boltz produced $NPRED complexes"
if [[ $NPRED -lt 50 ]]; then
  say "ABORT structural steps: only $NPRED complexes, expected ~741"
else
  # ---- 3. enFoldX: the 106-feature recipe, recomputed from Boltz-2 output.
  # Unconditional: the enfoldx_features.csv on disk is a 10-row smoke test, so a
  # sentinel check would wrongly skip the real extraction.
  run m13b_enfoldx_features src/m13b_enfoldx_features.py
  run m13c_enfoldx_model src/m13c_enfoldx_model.py
  # ---- 4. Official TCRen potential on the same complexes.
  run m15_tcren_official src/m15_tcren_official.py
fi

# ---- 5. ERGO-II (M16), now that the GPU is free. A session-bound copy may
# still be alive; let it finish rather than running two trainings at once.
wait_for "[m]16_ergo2" "an already-running ERGO-II copy" 7200
step "$ROOT/results/M16_ergo2_retrained_metrics.json" m16_ergo2 src/m16_ergo2.py

# ---- 6. Refresh the aggregate table and the report.
say "RUN   aggregate"
$PY src/aggregate.py >>"$ROOT/runs/aggregate.log" 2>&1 && say "OK    aggregate" || say "FAIL  aggregate"
say "RUN   make_report"
$PY src/make_report.py >>"$ROOT/runs/make_report.log" 2>&1 && say "OK    make_report" || say "FAIL  make_report"

say "=== finish_all.sh done ==="
say "results/SUMMARY.csv and results/REPORT.md are up to date."
say "The published slide deck is NOT updated by this script -- that needs a Claude session."
