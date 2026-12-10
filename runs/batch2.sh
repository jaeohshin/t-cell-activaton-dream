#!/bin/bash
cd /data/work/dream
PY=/data/work/chemeleon-admet/env/bin/python
export PYTHONHASHSEED=0
run () { echo "### START $1 $(date +%T)"; timeout "$2" $PY -I -u "src/$1" "${@:3}" 2>&1 | grep -viE "warning|futurew|^\s*$" | tail -60; echo "### END $1 $(date +%T)"; }
run m6_retrieval.py 3600
run m8_interaction_cnn.py 7200
run m7_contrastive.py 5400
run m10_nettcr.py 5400
run m5_tulip.py 3600 --mode pretrained
run m5_tulip.py 10800 --mode retrained --epochs 10
echo "### BATCH2 COMPLETE $(date +%T)"
