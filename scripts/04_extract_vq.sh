#!/usr/bin/env bash
set -euo pipefail

echo "=== S2-Pro Kazakh Fine-Tuning: VQ Token Extraction ==="

DATA_DIR="${1:-data}"
CODEC_PATH="${2:-checkpoints/s2-pro/codec.pth}"
CONFIG_NAME="${3:-modded_dac_vq}"

if [ ! -d "$DATA_DIR" ]; then
    echo "ERROR: Data directory not found: $DATA_DIR"
    exit 1
fi

if [ ! -f "$CODEC_PATH" ]; then
    echo "ERROR: Codec weights not found: $CODEC_PATH"
    echo "Run scripts/01_setup.sh first"
    exit 1
fi

AUDIO_COUNT=$(find "$DATA_DIR" -name "*.wav" -o -name "*.mp3" -o -name "*.flac" | wc -l)
echo "Found $AUDIO_COUNT audio files in $DATA_DIR"

if [ "$AUDIO_COUNT" -eq 0 ]; then
    echo "ERROR: No audio files found. Run scripts/03_convert_data.py first"
    exit 1
fi

echo "Running VQ extraction..."
echo "  Config: $CONFIG_NAME"
echo "  Codec: $CODEC_PATH"
echo ""

cd fish-speech

python tools/vqgan/extract_vq.py "../$DATA_DIR" \
    --num-workers 1 \
    --batch-size 16 \
    --config-name "$CONFIG_NAME" \
    --checkpoint-path "../$CODEC_PATH"

cd ..

NPY_COUNT=$(find "$DATA_DIR" -name "*.npy" | wc -l)
echo ""
echo "Extraction complete: $NPY_COUNT .npy files created"

if [ "$NPY_COUNT" -ne "$AUDIO_COUNT" ]; then
    echo "WARNING: Expected $AUDIO_COUNT .npy files, got $NPY_COUNT"
    echo "Some audio files may have failed extraction"
else
    echo "All audio files processed successfully"
fi

echo ""
echo "Next: bash scripts/05_build_dataset.sh"
