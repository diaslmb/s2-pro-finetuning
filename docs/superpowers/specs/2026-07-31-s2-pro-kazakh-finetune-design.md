# Fish Audio S2-Pro: Kazakh LoRA Fine-Tuning Design Spec

> **Date:** 2026-07-31
> **Model:** [fishaudio/s2-pro](https://huggingface.co/fishaudio/s2-pro) (4.56B params, Dual-AR)
> **Dataset:** [issai/KazakhTTS](https://huggingface.co/datasets/issai/KazakhTTS) (271h, 5 speakers)
> **Framework:** [fishaudio/fish-speech](https://github.com/fishaudio/fish-speech) official fine-tuning pipeline
> **Research doc:** `fishaudio-s2-pro-kazakh-finetuning.md` (in project root)

---

## 1. Goal

Fine-tune Fish Audio S2-Pro on Kazakh TTS data to improve Kazakh pronunciation, prosody, and voice cloning quality. Start with a minimal subset (5-10 hours) as a proof-of-concept. Evaluate whether expressive tags (whisper, angry, laugh, etc.) still function after fine-tuning on plain (untagged) Kazakh audio-text pairs. If quality is insufficient, scale up data or fall back to `openaudio-s1-mini`.

## 2. Approach

**LoRA fine-tune S2-Pro directly** using the fish-speech official pipeline.

- LoRA touches <1% of parameters, minimizing the risk of distribution shift from the RL post-training phase.
- Conservative learning rate (1e-5) and limited epochs further reduce risk.
- The official fish-speech docs warn against fine-tuning RL-trained models. We accept this risk because LoRA is a light-touch adaptation, and the research doc (`fishaudio-s2-pro-kazakh-finetuning.md`) concludes that tag behavior survives plain fine-tuning.
- **Fallback:** If TAR < 0.7 or WER > 10% after fine-tuning, switch to `openaudio-s1-mini` (pre-RL, officially supported for fine-tuning).

### Why not other approaches?

| Alternative | Why not |
|-------------|---------|
| Full fine-tuning | Too expensive on A40 48GB, higher risk of RL distribution shift |
| openaudio-s1-mini (first choice) | Lower baseline quality than S2-Pro; S2-Pro already supports Kazakh |
| Custom training code | Must reimplement codec tokenization, Dual-AR loss masking, codebook weighting — high bug risk |
| General LLM frameworks (axolotl, etc.) | Don't support Dual-AR audio architecture |

## 3. Hardware & Cloud Setup

| Resource | Spec | Rationale |
|----------|------|-----------|
| GPU | 1x A40 48GB | Sufficient for 4.56B model + LoRA with gradient checkpointing; ~$0.50-1.50/hr |
| Disk | 200 GB SSD | Model 11GB + dataset 47.6GB + extracted ~50GB + tokens + checkpoints ~30GB |
| OS | Ubuntu 22.04 | Standard for fish-speech Docker/dev setup |
| CUDA | 12.x | Required by PyTorch 2.x + fish-speech |
| Python | 3.10+ | fish-speech requirement |

### A40 48GB memory budget

| Component | Memory |
|-----------|--------|
| Model weights (bf16) | ~9.1 GB |
| LoRA params (r=8) | <100 MB |
| AdamW optimizer states (LoRA only) | <300 MB |
| Activations (gradient checkpointing, batch=1) | ~15-25 GB |
| **Total** | **~25-35 GB** (fits in 48 GB) |

### Estimated cost

| Phase | Time | Cost (A40) |
|-------|------|------------|
| Setup + downloads | ~1-2h | ~$1-3 |
| Data conversion + VQ extraction | ~30 min | ~$0.50 |
| Training (5-10h data, 5-10 epochs) | ~30-60 min | ~$0.50-1.50 |
| Evaluation + inference testing | ~1h | ~$0.50-1.50 |
| **Total** | **~3-5h** | **~$2-8** |

## 4. Pipeline (9 stages)

```
1. Cloud setup         → Rent A40 48GB, clone fish-speech, install deps
2. Download model      → fishaudio/s2-pro (11 GB: weights + codec.pth + tokenizer)
3. Download dataset    → issai/KazakhTTS (47.6 GB tar.gz) → extract
4. Data conversion     → KazakhTTS format → fish-speech speaker-folder format (.wav + .lab)
5. VQ token extraction → codec.pth encodes audio → .npy semantic tokens
6. Protobuf packing    → build_dataset.py packs .npy + .lab → trainable protos
7. LoRA training       → train.py with text2semantic_finetune config
8. Evaluate            → WER + TAR + listening tests
9. Merge & deploy      → merge_lora.py → inference testing
```

## 5. Data Preparation

### 5.1 KazakhTTS source structure

```
ISSAI_KazakhTTS/
  M1_Iseke/              ← Speaker 1 (Male, "Iseke")
    Books/
      Audio/             ← .wav files
      Transcripts/       ← .txt files (matching filenames)
    Khabar/
      Audio/
      Transcripts/
    Inform/
      Audio/
      Transcripts/
  M2/                    ← Speaker 2 (Male)
  F1/                    ← Speaker 3 (Female)
  F2/                    ← Speaker 4 (Female)
  F3/                    ← Speaker 5 (Female)
```

- 5 speakers total: 3 females (F1, F2, F3), 2 males (M1_Iseke, M2)
- 271 hours total across all speakers
- Plain audio-text pairs — no expressive tags
- Distributed as single `ISSAI_KazakhTTS.tar.gz` (47.6 GB) on HuggingFace

### 5.2 fish-speech target format

```
data/
  M1_Iseke/
    khabar_6_04.wav      ← audio file
    khabar_6_04.lab      ← plain text transcript (one line)
    inform_730_12.wav
    inform_730_12.lab
  M2/
    ...
  F1/
    ...
```

### 5.3 Conversion script (`scripts/03_convert_data.py`)

1. Walk the KazakhTTS directory tree recursively
2. Find all audio files (`.wav`, `.mp3`, `.flac`)
3. For each audio file, find the matching transcript (same basename, `.txt` extension)
4. Copy audio + create `.lab` file (plain text, one line) into `data/{Speaker}/`
5. Apply loudness normalization: `fap loudness-norm data-raw data --clean`
6. Report stats: total files, total duration, per-speaker breakdown

### 5.4 Data subset selection

For the initial proof-of-concept run:

- **Volume:** 5-10 hours total (1-2 hours per speaker, balanced across all 5 speakers)
- **Selection criteria:** Prefer shorter utterances (5-30 seconds), clean audio, diverse topics
- **Rationale:** The research doc states 1-10 hours is sufficient for LoRA fine-tuning. A small subset lets us validate the entire pipeline quickly and cheaply before committing to full-scale training.
- **Phase 2 (if needed):** Scale to 20-30 hours, then to full 271 hours if quality is still insufficient.

## 6. VQ Token Extraction

After data conversion, extract semantic tokens from audio using S2-Pro's codec:

```bash
python tools/vqgan/extract_vq.py data \
    --num-workers 1 --batch-size 16 \
    --config-name "modded_dac_vq" \
    --checkpoint-path "checkpoints/s2-pro/codec.pth"
```

- This creates `.npy` files alongside each `.wav` file
- The codec operates at 44.1 kHz with 10-codebook RVQ
- Estimated time for 5-10 hours of audio: ~5-10 minutes on A40
- Adjust `--num-workers` and `--batch-size` to stay within GPU memory

## 7. Protobuf Packing

Pack the `.npy` token files + `.lab` text files into a single protobuf dataset:

```bash
python tools/llama/build_dataset.py \
    --input "data" \
    --output "data/protos" \
    --text-extension .lab \
    --num-workers 16
```

- Output: `data/protos` file containing all packed examples
- This format is what `fish_speech/train.py` expects as input

## 8. Training Configuration

### 8.1 Hyperparameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Base model | `fishaudio/s2-pro` | User's chosen approach; best baseline quality |
| LoRA rank (r) | 8 | fish-speech default (`r_8_alpha_16`) |
| LoRA alpha (a) | 16 | Matches r=8 (a = 2r) |
| Learning rate | 1e-5 | Conservative — minimizes RL distribution shift |
| LR schedule | Warmup-Stable-Decay (WSD) | Matches paper's strategy |
| Epochs | 5-10 | Small dataset can afford more epochs |
| Batch size | 1 | A40 memory constraint |
| Gradient accumulation | 16 | Effective batch size = 16 |
| Max sequence length | 8192 tokens | Paper's Stage 1 context length |
| dtype | bf16 | As recommended by research doc |
| Gradient checkpointing | Enabled | Required for A40 memory budget |
| Optimizer | AdamW | Standard for LoRA fine-tuning |
| Checkpoint frequency | Every 500 steps | Frequent saves for evaluation |

### 8.2 Training command

```bash
python fish_speech/train.py --config-name text2semantic_finetune \
    project=kazakh_s2pro_lora \
    +lora@model.model.lora_config=r_8_alpha_16 \
    trainer.gradient_accumulation_steps=16 \
    trainer.max_steps=5000
```

Note: Exact config overrides will be finalized after inspecting `fish_speech/configs/text2semantic_finetune.yaml` on the cloud instance. The config file name and available parameters may differ slightly from the documentation.

### 8.3 Windows considerations

If running locally on Windows for data prep (not training):
- Use `trainer.strategy.process_group_backend=gloo` to avoid NCCL issues
- Data conversion and VQ extraction scripts can run on Windows
- Training should run on the cloud Linux instance

### 8.4 What gets fine-tuned

Only the "LLAMA" part (Slow AR / Qwen3-4B text backbone) is fine-tuned via LoRA. The Fast AR (400M) and audio codec are not modified. We use the fish-speech default LoRA config (`r_8_alpha_16`), which is regular LoRA (not rsLoRA). The paper's rsLoRA (r=16, a=64, MLP layers only) was used for RL post-training, which is a different stage than our SFT fine-tuning. The exact layers targeted by the default config will be verified by inspecting the config on the cloud instance.

## 9. Evaluation

### 9.1 Metrics

| Metric | Method | Target | Fallback trigger |
|--------|--------|--------|------------------|
| WER | Generate speech from 50 Kazakh test sentences, transcribe with Kazakh ASR, compare with reference | < 5% | > 10% → switch to s1-mini |
| TAR | Generate 50 utterances with inline tags, subjective listening for tag activation at correct position | > 0.85 | < 0.7 → switch to s1-mini |
| Naturalness | 1-5 scale, self-evaluation or listener panel | > 4.0 | < 3.0 → scale up data |
| A/B comparison | Zero-shot S2-Pro vs fine-tuned, blind comparison | Fine-tuned wins | — |

### 9.2 Test sentences

Prepare a held-out test set of 50 Kazakh sentences NOT in the training data:
- 30 plain sentences (various lengths, topics)
- 20 sentences with expressive tags:
  - `[whisper]` — soft, breathy voice
  - `[angry]` — sharper, louder delivery
  - `[laugh]` — laughing prosody
  - `[emphasis]` — stress on specific words
  - `[pause]` — deliberate pause

### 9.3 Tag test examples

```
Сәлем! Мен [excited] өте қуаныштымын! Сен [whisper] қалайсың?
[angry] Бұл дұрыс эмес!
Бұл [emphasis] маңызды хабарлама. [pause] Тыңдаңыз. [whisper] Біз бәрін жасаймыз.
```

## 10. Inference & Deployment

### 10.1 Merge LoRA weights

After training, merge LoRA adapters into the base model for inference:

```bash
python tools/llama/merge_lora.py \
    --lora-config r_8_alpha_16 \
    --base-weight checkpoints/s2-pro \
    --lora-weight results/kazakh_s2pro_lora/checkpoints/step_000000500.ckpt \
    --output checkpoints/s2-pro-kazakh-lora/
```

Note: Use the earliest checkpoint that meets quality requirements, as it often performs better on out-of-distribution data (per fish-speech docs).

### 10.2 Inference testing

1. **Plain Kazakh TTS:** Generate speech from Kazakh text without tags
2. **Voice cloning:** Provide 10-30s Kazakh reference audio, generate speech in the same voice
3. **Expressive tags:** Test `[whisper]`, `[angry]`, `[laugh]`, `[emphasis]`, `[pause]` in Kazakh sentences
4. **Multi-speaker:** Test `<|speaker:0|>` and `<|speaker:1|>` tokens with Kazakh dialogue

## 11. Decision Gates

```
After fine-tuning:
├── WER < 5% AND TAR > 0.85?
│   ├── YES → Deploy. Quality is production-ready.
│   └── NO → WER < 10% AND TAR > 0.7?
│       ├── YES → Scale up to 20-30h data, retrain. Re-evaluate.
│       └── NO → Fall back to openaudio-s1-mini (Approach 2). Retrain.
```

## 12. Script Structure

All scripts will be created in `research-stt/scripts/`:

| Script | Purpose |
|--------|---------|
| `01_setup.sh` | Clone fish-speech, install dependencies, download model |
| `02_download_data.py` | Download + extract KazakhTTS dataset from HuggingFace |
| `03_convert_data.py` | Convert KazakhTTS to fish-speech speaker-folder format |
| `04_extract_vq.sh` | Run VQ token extraction using codec.pth |
| `05_build_dataset.sh` | Pack tokens + transcripts into protobuf |
| `06_train.sh` | LoRA training with config overrides |
| `07_merge_lora.sh` | Merge LoRA weights into base model |
| `08_evaluate.py` | WER + TAR evaluation suite |

## 13. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| RL distribution shift degrades quality | Medium | High | Low LR (1e-5), LoRA (<1% params), frequent checkpoints, fallback to s1-mini |
| KazakhTTS data format differs from expected | Medium | Medium | Conversion script handles recursive directory walking + filename matching |
| A40 48GB OOM during training | Low | High | batch_size=1, gradient checkpointing, reduce context length to 4096 if needed |
| Expressive tags don't work in Kazakh | Medium | Medium | Expected — research doc estimates 70-90% reliability. Acceptable for POC. |
| codec.pth incompatible with extract_vq.py | Low | High | Verify config-name "modded_dac_vq" matches S2-Pro codec architecture |
| Dataset download fails (47.6 GB) | Low | Medium | Use `huggingface-cli download` with resume capability |

## 14. References

1. **Fish Audio S2 Technical Report** — [arXiv:2603.08823](https://arxiv.org/abs/2603.08823)
2. **fish-speech repo** — [github.com/fishaudio/fish-speech](https://github.com/fishaudio/fish-speech)
3. **fish-speech fine-tuning docs** — [speech.fish.audio/finetune](https://speech.fish.audio/finetune/)
4. **S2-Pro model** — [huggingface.co/fishaudio/s2-pro](https://huggingface.co/fishaudio/s2-pro)
5. **KazakhTTS dataset** — [huggingface.co/datasets/issai/KazakhTTS](https://huggingface.co/datasets/issai/KazakhTTS)
6. **KazakhTTS GitHub** — [github.com/IS2AI/Kazakh_TTS](https://github.com/IS2AI/Kazakh_TTS)
7. **KazakhTTS2 paper** — [aclanthology.org/2022.lrec-1.578](https://aclanthology.org/2022.lrec-1.578/)
8. **Research doc** — `fishaudio-s2-pro-kazakh-finetuning.md` (project root)
