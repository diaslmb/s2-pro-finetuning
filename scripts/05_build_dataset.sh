#!/usr/bin/env bash
set -euo pipefail

echo "=== S2-Pro Kazakh Fine-Tuning: Protobuf Packing ==="

DATA_DIR="${1:-data}"
OUTPUT="${2:-data/protos}"
NUM_WORKERS="${3:-16}"

if [ ! -d "$DATA_DIR" ]; then
    echo "ERROR: Data directory not found: $DATA_DIR"
    exit 1
fi

NPY_COUNT=$(find "$DATA_DIR" -name "*.npy" | wc -l)
LAB_COUNT=$(find "$DATA_DIR" -name "*.lab" | wc -l)

echo "  .npy files: $NPY_COUNT"
echo "  .lab files: $LAB_COUNT"

if [ "$NPY_COUNT" -eq 0 ]; then
    echo "ERROR: No .npy files found. Run scripts/04_extract_vq.sh first"
    exit 1
fi

if [ "$LAB_COUNT" -eq 0 ]; then
    echo "ERROR: No .lab files found. Run scripts/03_convert_data.py first"
    exit 1
fi

if [ "$NPY_COUNT" -ne "$LAB_COUNT" ]; then
    echo "WARNING: .npy count ($NPY_COUNT) != .lab count ($LAB_COUNT)"
    echo "Some files may be missing pairs"
fi

echo ""
echo "Building protobuf dataset..."
echo "  Input: $DATA_DIR"
echo "  Output: $OUTPUT"
echo "  Workers: $NUM_WORKERS"
echo ""

cd fish-speech

python tools/llama/build_dataset.py \
    --input "../$DATA_DIR" \
    --output "../$OUTPUT" \
    --text-extension .lab \
    --num-workers "$NUM_WORKERS"

cd ..

if [ -f "$OUTPUT" ]; then
    SIZE=$(du -h "$OUTPUT" | cut -f1)
    echo ""
    echo "Packing complete: $OUTPUT ($SIZE)"
    echo ""
    echo "Next: bash scripts/06_train.sh"
else
    echo "ERROR: Output file not created: $OUTPUT"
    exit 1
fi
