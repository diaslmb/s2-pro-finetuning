# S2-Pro Kazakh Fine-Tuning

Fine-tuning Fish Audio S2-Pro on the KazakhTTS dataset for Kazakh text-to-speech.

## Quick Start

Rent an A40 48GB (or larger) cloud instance with Ubuntu 22.04, CUDA 12.x, and 200GB+ disk.

```bash
git clone https://github.com/diaslmb/s2-pro-finetuning.git
cd s2-pro-finetuning

# 1. Setup environment + download S2-Pro model (~11 GB)
bash scripts/01_setup.sh

# 2. Download KazakhTTS dataset (~47.6 GB)
python scripts/02_download_data.py --output /data/kazakhtts_raw

# 3. Convert to fish-speech format (5-10 hour subset)
python scripts/03_convert_data.py --input /data/kazakhtts_raw --output /data --max-hours 1.5

# 4. Extract VQ tokens from audio
bash scripts/04_extract_vq.sh

# 5. Pack into protobuf dataset
bash scripts/05_build_dataset.sh

# 6. LoRA fine-tuning
bash scripts/06_train.sh

# 7. Merge LoRA weights
bash scripts/07_merge_lora.sh

# 8. Evaluate
python scripts/08_evaluate.py --interactive
```

## Documentation

- [Design spec](docs/superpowers/specs/2026-07-31-s2-pro-kazakh-finetune-design.md)
- [Implementation plan](docs/superpowers/plans/2026-07-31-s2-pro-kazakh-finetune-plan.md)
- [Research doc](fishaudio-s2-pro-kazakh-finetuning.md)
