#!/usr/bin/env bash
# Run ecg_pipeline.py on every timestamp CSV in all three patch directories.
# Outputs go to RESULTS/<PatchName>/<timestamp_stem>/

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE="$SCRIPT_DIR/preprocessing/ecg_pipeline.py"

DATA_BASE="/home2/mahimakopalley/projects/Emed/DATA"
OUT_BASE="/home2/mahimakopalley/projects/Emed/RESULTS"
VENV_PATH="/home2/mahimakopalley/projects/Emed/venv/bin/python"

PATCHES=(
    "Patch_1836AA"
    "Patch_1844AC"
    "Patch_183594"
)

# Optional: pass --parallel to use multiprocessing within each patch batch
EXTRA_ARGS="--parallel --skip-existing ${*}"

mkdir -p "$OUT_BASE"

for PATCH in "${PATCHES[@]}"; do
    INPUT_DIR="$DATA_BASE/$PATCH"
    OUTPUT_DIR="$OUT_BASE/$PATCH"

    echo "============================================================"
    echo "  Processing patch: $PATCH"
    echo "  Input : $INPUT_DIR"
    echo "  Output: $OUTPUT_DIR"
    echo "============================================================"

    "$VENV_PATH" "$PIPELINE" \
        --input  "$INPUT_DIR" \
        --output "$OUTPUT_DIR" \
        $EXTRA_ARGS \
        2>&1 | tee -a "$OUT_BASE/logs/${PATCH}.log"

    echo ""
    echo "  Done with $PATCH. Log: $OUT_BASE/logs/${PATCH}.log"
    echo ""
done

echo "============================================================"
echo "  All patches processed. Results in: $OUT_BASE"
echo "============================================================"
