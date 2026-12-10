#!/bin/bash
cd /data/work/dream
PY=/data/work/chemeleon-admet/env/bin/python
while pgrep -f "[b]oltz predict" >/dev/null; do sleep 20; done
echo "=== boltz done: $(find data/structures/out -name '*_model_0.pdb' | wc -l) structures"
$PY -I -u src/m11b_struct_features.py 2>&1 | tail -20
$PY -I -u src/m11c_struct_model.py 2>&1 | tail -40
echo "=== M11 CHAIN DONE"
