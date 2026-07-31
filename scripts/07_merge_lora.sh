#!/usr/bin/env bash
set -euo pipefail

echo "=== S2-Pro Kazakh Fine-Tuning: LoRA Merge ==="

BASE_WEIGHT="${1:-checkpoints/s2-pro}"
LORA_CONFIG="${2:-r_8_alpha_16}"
PROJECT="${3:-kazakh_s2pro_lora}"
OUTPUT="${4:-checkpoints/s2-pro-kazakh-lora}"

LORA_DIR="results/$PROJECT/checkpoints"

if [ ! -d "$LORA_DIR" ]; then
    echo "ERROR: LoRA checkpoints not found: $LORA_DIR"
    echo "Run scripts/06_train.sh first"
    exit 1
fi

CHECKPOINT=$(ls -1 "$LORA_DIR"/step_*.ckpt 2>/dev/null | sort -V | tail -1)
if [ -z "$CHECKPOINT" ]; then
    echo "ERROR: No checkpoint files found in $LORA_DIR"
    exit 1
fi

echo "Merging LoRA weights:"
echo "  Base: $BASE_WEIGHT"
echo "  LoRA config: $LORA_CONFIG"
echo "  Checkpoint: $CHECKPOINT"
echo "  Output: $OUTPUT"
echo ""

cd fish-speech

python tools/llama/merge_lora.py \
    --lora-config "$LORA_CONFIG" \
    --base-weight "../$BASE_WEIGHT" \
    --lora-weight "../$CHECKPOINT" \
    --output "../$OUTPUT"

cd ..

if [ -d "$OUTPUT" ]; then
    echo ""
    echo "Merge complete: $OUTPUT"
    echo ""
    echo "Next: python scripts/08_evaluate.py"
else
    echo "ERROR: Output directory not created: $OUTPUT"
    exit 1
fi
