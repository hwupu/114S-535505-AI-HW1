#!/bin/bash
# Run all experiment scripts and save their output to results/

set -e  # stop immediately if any script fails

SCRIPTS_DIR="$(dirname "$0")/scripts"
RESULTS_DIR="$(dirname "$0")/results"

mkdir -p "$RESULTS_DIR"

run() {
    local script=$1
    local name=$(basename "$script" .py)
    local logfile="$RESULTS_DIR/${name}.txt"

    echo "▶ Running $name ..."
    uv run "$script" 2>&1 | tee "$logfile"
    echo "  Output saved to results/${name}.txt"
    echo ""
}

run "$SCRIPTS_DIR/main.py"
run "$SCRIPTS_DIR/exp1_datasize.py"
run "$SCRIPTS_DIR/exp2_smote.py"
run "$SCRIPTS_DIR/exp3_feature_importance.py"

echo "✓ All scripts finished. Results saved to results/"
