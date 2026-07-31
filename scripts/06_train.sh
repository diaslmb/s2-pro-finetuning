#!/usr/bin/env bash
set -euo pipefail

echo "=== S2-Pro Kazakh Fine-Tuning: LoRA Training ==="

PROJECT="${1:-kazakh_s2pro_lora}"
MAX_STEPS="${2:-5000}"
GRAD_ACCUM="${3:-16}"
BASE_MODEL="${4:-checkpoints/s2-pro}"

if [ ! -d "$BASE_MODEL" ]; then
    echo "ERROR: Base model not found: $BASE_MODEL"
    echo "Run scripts/01_setup.sh first"
    exit 1
fi

if [ ! -f "data/protos" ]; then
    echo "ERROR: Protobuf dataset not found: data/protos"
    echo "Run scripts/05_build_dataset.sh first"
    exit 1
fi

echo "Training configuration:"
echo "  Project: $PROJECT"
echo "  Base model: $BASE_MODEL"
echo "  LoRA: r=8, alpha=16"
echo "  Learning rate: 1e-5"
echo "  Max steps: $MAX_STEPS"
echo "  Gradient accumulation: $GRAD_ACCUM"
echo "  Batch size: 1 (effective: $GRAD_ACCUM)"
echo "  dtype: bf16"
echo "  Gradient checkpointing: enabled"
echo ""

nvidia-smi --query-gpu=memory.total,memory.free --format=csv

echo ""
echo "Starting training..."
echo ""

cd fish-speech

python fish_speech/train.py \
    --config-name text2semantic_finetune \
    project="$PROJECT" \
    +lora@model.model.lora_config=r_8_alpha_16 \
    trainer.gradient_accumulation_steps="$GRAD_ACCUM" \
    trainer.max_steps="$MAX_STEPS" \
    trainer.precision="bf16-mixed"

cd ..

echo ""
echo "Training complete!"
echo "Checkpoints: results/$PROJECT/checkpoints/"
echo ""
echo "Next: bash scripts/07_merge_lora.sh"
