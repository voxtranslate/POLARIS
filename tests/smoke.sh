#!/usr/bin/env bash
# Runs the whole single cell (every stage, ablations and report included) on a tiny synthetic world.  CPU, about four minutes.
# It checks the plumbing, not the quality: scores of this preset are close to zero.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 scripts/build_notebook.py
W=$(mktemp -d)
echo "output: $W"
POLARIS_PRESET=synth_tiny POLARIS_EXP=smoke POLARIS_WORK="$W/runs" POLARIS_DATA="$W/data" "${PYTHON:-python3}" build/polaris_cell.py > "$W/log.txt" 2>&1 || { tail -30 "$W/log.txt"; exit 1; }
R="$W/runs/smoke"
for t in init main placement fidelity displacement gate ablation retrieval forgetting ledger images; do test -s "$R/tables/$t.tex" || { echo "missing table: $t"; exit 1; }; done
test -s "$R/paper_bundle.zip"
n=$(ls "$R"/checkpoints/step_*.pt 2>/dev/null | wc -l); [ "$n" -le 2 ] || { echo "$n step checkpoints, expected at most 2"; exit 1; }
if grep -n "skipped (" "$W/log.txt"; then echo "a block was skipped"; exit 1; fi
"${PYTHON:-python3}" tests/check_init.py
"${PYTHON:-python3}" tests/check_gpu_path.py 2>&1 | grep -v "%|" | grep "PASSED\|Error"
"${PYTHON:-python3}" tests/check_ablation.py 2>&1 | grep "PASSED\|Error"
"${PYTHON:-python3}" tests/check_compass.py 2>&1 | grep "PASSED\|Error"
echo "smoke test passed"
