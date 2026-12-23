#!/usr/bin/env bash
# The controlled study of the paper, on CPU (about three hours for the six worlds, three more for the ablations).
set -euo pipefail
cd "$(dirname "$0")/.."
python3 scripts/build_notebook.py
export POLARIS_PRESET=synth POLARIS_WORK="${POLARIS_WORK:-$PWD/build/runs}" POLARIS_DATA="${POLARIS_DATA:-$PWD/build/data}"
PY="${PYTHON:-python3}"
for w in 11 12 13 14 15 16; do
  POLARIS_EXP=new$w POLARIS_OVERRIDES="{\"seed\": $w, \"syn_world\": $w}" POLARIS_STAGES=prepare,train,eval,ledger,infer,report "$PY" build/polaris_cell.py
done
POLARIS_ABLATION_SEEDS=0,1,2 POLARIS_EXP=new11 POLARIS_OVERRIDES='{"seed": 11, "syn_world": 11}' POLARIS_STAGES=prepare,ablate,report "$PY" build/polaris_cell.py
for w in 11 12 13 14 15 16; do "$PY" studies/compass_followup.py placement $w; "$PY" studies/compass_followup.py selftrain $w; done
"$PY" scripts/build_paper.py --synth "$POLARIS_WORK"/new1{1,2,3,4,5,6}/paper_bundle.zip
