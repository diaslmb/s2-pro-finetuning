#!/usr/bin/env bash
set -euo pipefail

echo "=== S2-Pro Kazakh Fine-Tuning: Environment Setup ==="

# Check GPU
echo "--- Checking GPU ---"
nvidia-smi || { echo "ERROR: No GPU detected"; exit 1; }

# Check disk space (need ~200GB)
echo "--- Checking disk space ---"
AVAILABLE_GB=$(df -BG . | awk 'NR==2 {print $4}' | tr -d 'G')
echo "Available disk: ${AVAILABLE_GB}GB"
if [ "$AVAILABLE_GB" -lt 150 ]; then
    echo "ERROR: Need at least 150GB free disk space, have ${AVAILABLE_GB}GB"
    exit 1
fi

# Install system dependencies
echo "--- Installing system dependencies ---"
sudo apt-get update -qq
sudo apt-get install -y -qq git git-lfs python3.10 python3.10-venv python3-pip ffmpeg

# Clone fish-speech
echo "--- Cloning fish-speech ---"
if [ ! -d "fish-speech" ]; then
    git clone https://github.com/fishaudio/fish-speech.git
else
    echo "fish-speech already cloned, skipping"
fi

# Install fish-speech dependencies
echo "--- Installing fish-speech Python dependencies ---"
cd fish-speech
pip install -e . 2>/dev/null || pip install -r requirements.txt 2>/dev/null || echo "WARNING: Could not install all deps automatically, check fish-speech docs"
cd ..

# Install audio preprocessing tool
echo "--- Installing fish-audio-preprocess ---"
pip install fish-audio-preprocess || echo "WARNING: fish-audio-preprocess install failed"

# Install huggingface hub (provides `hf` CLI)
echo "--- Installing huggingface_hub ---"
pip install -U huggingface_hub

# Download S2-Pro model
echo "--- Downloading fishaudio/s2-pro model (11 GB) ---"
if [ ! -d "checkpoints/s2-pro" ]; then
    mkdir -p checkpoints
    hf download fishaudio/s2-pro --local-dir checkpoints/s2-pro
else
    echo "S2-Pro model already downloaded, skipping"
fi

echo "--- Verifying model files ---"
for f in codec.pth config.json tokenizer.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
    if [ ! -f "checkpoints/s2-pro/$f" ]; then
        echo "ERROR: Missing file: checkpoints/s2-pro/$f"
        exit 1
    fi
    echo "  OK: $f"
done

echo ""
echo "=== Setup complete! ==="
echo "Model: checkpoints/s2-pro/"
echo "Next: python scripts/02_download_data.py --output /data/kazakhtts_raw"
