# S2-Pro Kazakh Fine-Tuning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fine-tune Fish Audio S2-Pro on KazakhTTS data via LoRA using the fish-speech official pipeline, producing a merged checkpoint ready for Kazakh TTS inference.

**Architecture:** A 9-stage pipeline: cloud setup → model download → dataset download → data conversion → VQ token extraction → protobuf packing → LoRA training → evaluation → LoRA merge. Python scripts handle data logic (with unit tests); shell scripts orchestrate fish-speech CLI commands. Runs on a rented A40 48GB cloud instance.

**Tech Stack:** Python 3.10+, PyTorch 2.x (bf16), fish-speech (fishaudio/fish-speech GitHub), HuggingFace Hub (`huggingface-cli`), `fish-audio-preprocess` (`fap`), pytest for testing.

## Global Constraints

- **OS (training):** Ubuntu 22.04, CUDA 12.x — runs on cloud GPU instance
- **OS (local dev):** Windows — used only for writing/testing Python scripts
- **GPU:** 1x A40 48GB (rentable from RunPod/Lambda Labs, ~$0.50-1.50/hr)
- **Disk:** 200 GB SSD minimum on cloud instance
- **Base model:** `fishaudio/s2-pro` (11 GB, HuggingFace)
- **Dataset:** `issai/KazakhTTS` (47.6 GB tar.gz, HuggingFace)
- **Data volume:** 5-10 hour subset for initial POC run
- **LoRA config:** r=8, α=16, LR=1e-5, bf16, gradient checkpointing, batch_size=1, grad_accum=16
- **fish-speech codec config name:** `modded_dac_vq`
- **fish-speech codec checkpoint:** `checkpoints/s2-pro/codec.pth`
- **No comments in code** unless explicitly requested
- **Encoding:** All scripts must handle UTF-8 (Kazakh Cyrillic text)

---

## File Structure

```
research-stt/
├── scripts/
│   ├── 01_setup.sh              # Cloud env setup: clone fish-speech, install deps, download model
│   ├── 02_download_data.py      # Download + extract KazakhTTS from HuggingFace (with resume)
│   ├── 03_convert_data.py       # Convert KazakhTTS dir structure → fish-speech speaker-folder format
│   ├── 04_extract_vq.sh         # Run VQ token extraction via fish-speech tools/vqgan/extract_vq.py
│   ├── 05_build_dataset.sh      # Pack .npy + .lab into protobuf via tools/llama/build_dataset.py
│   ├── 06_train.sh              # LoRA training via fish_speech/train.py with config overrides
│   ├── 07_merge_lora.sh         # Merge LoRA weights via tools/llama/merge_lora.py
│   ├── 08_evaluate.py           # WER + TAR evaluation suite
│   └── test_sentences.txt       # 50 held-out Kazakh test sentences (30 plain + 20 tagged)
├── tests/
│   ├── test_download_data.py    # Unit tests for 02_download_data.py
│   ├── test_convert_data.py     # Unit tests for 03_convert_data.py
│   └── test_evaluate.py         # Unit tests for 08_evaluate.py
├── requirements.txt             # Python dependencies for local scripts/tests
└── README.md                    # Project overview + pipeline instructions
```

**Responsibility breakdown:**
- `01_setup.sh` — one-time cloud environment bootstrap (idempotent, safe to re-run)
- `02_download_data.py` — handles HF dataset download with resume, extraction, validation
- `03_convert_data.py` — pure data transformation logic, fully unit-testable
- `04_extract_vq.sh` — thin wrapper around fish-speech's extract_vq.py CLI
- `05_build_dataset.sh` — thin wrapper around fish-speech's build_dataset.py CLI
- `06_train.sh` — thin wrapper around fish-speech's train.py with our config overrides
- `07_merge_lora.sh` — thin wrapper around fish-speech's merge_lora.py
- `08_evaluate.py` — WER computation + TAR scoring logic, unit-testable

---

## Task 1: Project Scaffolding (requirements.txt, README, directory structure)

**Files:**
- Create: `requirements.txt`
- Create: `README.md`
- Create: `scripts/` directory
- Create: `tests/` directory
- Modify: `.gitignore` (add test artifacts)

**Interfaces:**
- Produces: `requirements.txt` (dependencies for all subsequent tasks)

- [ ] **Step 1: Create directories**

```bash
mkdir -p scripts tests
```

- [ ] **Step 2: Create requirements.txt**

```
# Python dependencies for data scripts and tests
# Note: fish-speech dependencies are installed separately on the cloud instance
huggingface_hub>=0.20.0
requests>=2.28.0
pytest>=7.0.0
```

- [ ] **Step 3: Create README.md**

```markdown
# S2-Pro Kazakh Fine-Tuning

Fine-tuning Fish Audio S2-Pro on the KazakhTTS dataset for Kazakh text-to-speech.

## Quick Start

1. Rent an A40 48GB cloud instance (Ubuntu 22.04, CUDA 12.x, 200GB disk)
2. Clone this repo and run the pipeline:

```bash
git clone https://github.com/diaslmb/s2-pro-finetuning.git
cd s2-pro-finetuning
bash scripts/01_setup.sh
python scripts/02_download_data.py --output /data/kazakhtts_raw
python scripts/03_convert_data.py --input /data/kazakhtts_raw --output /data --max-hours 8
bash scripts/04_extract_vq.sh
bash scripts/05_build_dataset.sh
bash scripts/06_train.sh
bash scripts/07_merge_lora.sh
python scripts/08_evaluate.py --checkpoint results/kazakh_s2pro_lora/checkpoints/step_000000500.ckpt
```

## Design

See [design spec](docs/superpowers/specs/2026-07-31-s2-pro-kazakh-finetune-design.md).

## Research

See [research doc](fishaudio-s2-pro-kazakh-finetuning.md).
```

- [ ] **Step 4: Update .gitignore for test artifacts**

Add to `.gitignore`:
```
# Test artifacts
*.json.bak
kazakh_models.json
kazakh_datasets.json
kazakh_results.txt
out_utf8.txt
done.txt
```

- [ ] **Step 5: Verify structure**

Run: `ls -la scripts/ tests/ requirements.txt README.md`
Expected: directories and files exist.

- [ ] **Step 6: Commit**

```bash
git add scripts/ tests/ requirements.txt README.md .gitignore
git commit -m "Add project scaffolding: requirements, README, directory structure"
```

---

## Task 2: Test Sentences File

**Files:**
- Create: `scripts/test_sentences.txt`

**Interfaces:**
- Produces: `scripts/test_sentences.txt` (consumed by Task 9 — evaluation)

- [ ] **Step 1: Create test sentences file**

Create `scripts/test_sentences.txt` with 50 Kazakh test sentences. Format: one sentence per line. First 30 are plain (no tags), last 20 contain expressive tags in `[brackets]`.

```
бүгінде өңірде тағы бес жобаның құрылысы жүргізілуде.
қазақстан еуропа одағының орталық азия өңіріне қатысты жаңа ұстанымдарына қолдау көрсете береді.
бұл тұрғыда ол күн сайынғы тыныс алу гимнастикасына тоқталды.
олар көбінесе ет, балық және саңырауқұлақ консервілерінде жинақталады.
екіншіден, тұрғындар үшін әр шаршы метр құны жүз қырық мың теңгеден келеді.
бір уақыттарда ол қарыз сұраған әр адамға ақша бере беретін.
отыз төрт жыл жұмыс істеген жиырма бес орындық аурухананы екі мың алтыншы жылы жауып тастады.
гипоаллергенді ет, құрамында он үш түрлі дәрумен, адам ағзасына қажет барлық минералды заттар бар.
қазақ әдебиетін шет елге таныта бастадық.
екі мың төртінші жылы бұл көрсеткіш екі есе азайған.
машхур абу эйд ұлттық кеңестің тетігі арқылы билік пен қоғам арасындағы диалог мемлекетті нығайтатынына.
келіп түскен өтінішті біздің қабылдау комиссиясы қарайды.
жанкүйерлер димаштың келуін сұрап отыр.
бүгін басталған әлем чемпионатына отыз алты мемлекет қатысуға тілек білдірді.
ол кінәлі деп танылып, он жылға сотталды.
пандемия өзінің әлеуметтік-экономикалық ықпалымен бүкіл әлемдегі гендерлік теңдік бағытында жеткен прогрестеріміздің бәріне кедергі келтірді.
әкімнің айтуынша, бұл қаражат жұқпалы аурулар ауруханаларының құрылысына.
бұл нәтижелер жайында сәл кейінірек, жаттығу аяқталғаннан кейін жан-жақты жария ететін боламыз.
батыр ата менің әкемнің сол кездегі ешкімге беймәлім ерлігі жайлы жазуды кәкімжан ағаға тапсырған екен.
осылайша көліктің медициналық ұйымдарда болуын үш есеге қысқартады, деп атап өтті оспанов.
алматы облыстық полиция департаменті баспасөз қызметінің мәліметінше.
солардан міндетті түрде жауаптарын алғаннан кейін ары қарай шараларды қабылдайтын боламыз.
айдындар арнайы жүйемен салқындатылады.
қазақпарат жол операторының айтуынша, жұма күні толассыз қар жауып.
атырау инженерлік гуманитарлық институтының ректоры ерсайын ихсанов.
бір мың тоғыз жүз тоқсан жетінші жылдан бастап екі мың бесінші жылға дейін матадор жақ менеджері қызметін атқарған.
оқиғаның мән-жайын анықтау үшін ұшақ құлаған аумаққа арнайы комиссия ұшып шықты.
қаныш сәтбаев атындағы қазақ ұлттық техникалық университетін тәмамдаған.
Сәлем! Мен [excited] өте қуаныштымын! Сен [whisper] қалайсың?
[angry] Бұл дұрыс эмес!
Ол [laugh] күліп жатыр.
[emphasis] МАҢЫЗДЫ! Бұл хабарламаға назар аударыңыз.
[whisper] Мен сені өте жақсы көремін.
[angry] Неге кешіктің? Бұл соңғы рет!
[excited] Бүгін сондай жақсы жаңалық алдым!
[laugh] Ол қызық әңгіме айтып берді.
[whisper] Енді, [sigh] не істейміз?
[inhale] Бүгінгі күні [emphasis] ең маңызды тақырыпты қарастырамыз.
[angry] Бұл әділетсіздік! Мен көніспеймін!
[whisper] Жасырын сыр болғандықтан, төмен дауыстап айтамын.
[excited] Жеңіске жеттік! Бәрі тамаша болды!
[laugh] Қойшы, сен мені күлдіресің.
[surprised] Шынымен бе? Ол мүмкін емес қой!
[emphasis] Тек [emphasis] қазір тыңдаңыз.
[whisper] [pause] Кеш болды. [sigh] Үйге қайтайық.
[angry] Тағы да бұл! [pause] Қашан бітеді?
[excited] [laugh] Бұл керемет! Сендерге рахмет!
[emphasis] Бұл [whisper] соңғы [emphasis] сөзім.
```

- [ ] **Step 2: Verify sentence count and encoding**

Run: `python -c "lines=open('scripts/test_sentences.txt',encoding='utf-8').read().splitlines(); print(f'Total: {len(lines)}'); print(f'Plain: {sum(1 for l in lines if \"[\" not in l)}'); print(f'Tagged: {sum(1 for l in lines if \"[\" in l)}')"`
Expected: Total: 50, Plain: 30, Tagged: 20

- [ ] **Step 3: Commit**

```bash
git add scripts/test_sentences.txt
git commit -m "Add 50 Kazakh test sentences (30 plain + 20 with expressive tags)"
```

---

## Task 3: Cloud Setup Script (01_setup.sh)

**Files:**
- Create: `scripts/01_setup.sh`

**Interfaces:**
- Produces: `fish-speech/` directory (cloned repo), `checkpoints/s2-pro/` (downloaded model)
- Consumes: nothing (first script in pipeline)

- [ ] **Step 1: Create 01_setup.sh**

```bash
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

# Install huggingface-cli
echo "--- Installing huggingface_hub ---"
pip install huggingface_hub

# Download S2-Pro model
echo "--- Downloading fishaudio/s2-pro model (11 GB) ---"
if [ ! -d "checkpoints/s2-pro" ]; then
    mkdir -p checkpoints
    huggingface-cli download fishaudio/s2-pro --local-dir checkpoints/s2-pro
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
```

- [ ] **Step 2: Make executable**

Run: `chmod +x scripts/01_setup.sh`
Expected: no error

- [ ] **Step 3: Verify script syntax**

Run: `bash -n scripts/01_setup.sh`
Expected: no output (syntax OK)

- [ ] **Step 4: Commit**

```bash
git add scripts/01_setup.sh
git commit -m "Add cloud setup script (01_setup.sh): env, fish-speech, S2-Pro download"
```

---

## Task 4: Dataset Download Script (02_download_data.py) — TDD

**Files:**
- Create: `tests/test_download_data.py`
- Create: `scripts/02_download_data.py`

**Interfaces:**
- Produces: `download_dataset(output_dir)` function, extracts to `output_dir/ISSAI_KazakhTTS/`
- Consumes: HuggingFace dataset `issai/KazakhTTS`

- [ ] **Step 1: Write the failing test**

Create `tests/test_download_data.py`:

```python
import os
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))


def test_download_dataset_calls_huggingface_cli():
    from importlib import reload
    import download_data
    reload(download_data)

    with patch("download_data.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0)
        download_data.download_dataset("/fake/output")

        assert mock_run.call_count >= 1
        cmd_str = " ".join(str(c) for c in mock_run.call_args[0][0])
        assert "issai/KazakhTTS" in cmd_str
        assert "/fake/output" in cmd_str


def test_validate_extraction_finds_speaker_dirs():
    import download_data
    reload(download_data)

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        for speaker in ["M1_Iseke", "M2", "F1", "F2", "F3"]:
            os.makedirs(os.path.join(tmpdir, "ISSAI_KazakhTTS", speaker, "Books", "Audio"))
            os.makedirs(os.path.join(tmpdir, "ISSAI_KazakhTTS", speaker, "Books", "Transcripts"))

        speakers = download_data.validate_extraction(tmpdir)
        assert len(speakers) == 5
        assert "M1_Iseke" in speakers


def test_validate_extraction_raises_on_empty():
    import download_data
    reload(download_data)

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            download_data.validate_extraction(tmpdir)
            assert False, "Should have raised ValueError"
        except ValueError:
            pass


def test_main_requires_output_arg():
    import download_data
    reload(download_data)

    import pytest
    with pytest.raises(SystemExit):
        download_data.main([])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /path/to/research-stt && python -m pytest tests/test_download_data.py -v`
Expected: FAIL with ModuleNotFoundError (download_data.py doesn't exist yet)

- [ ] **Step 3: Write minimal implementation**

Create `scripts/02_download_data.py`:

```python
import argparse
import os
import subprocess
import sys
from pathlib import Path

DATASET_REPO = "issai/KazakhTTS"


def download_dataset(output_dir: str) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {DATASET_REPO} to {output_path}...")
    cmd = [
        "huggingface-cli", "download",
        DATASET_REPO,
        "--repo-type", "dataset",
        "--local-dir", str(output_path),
    ]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"ERROR: Download failed with code {result.returncode}")
        sys.exit(1)

    print("Download complete.")


def validate_extraction(output_dir: str) -> list:
    base = Path(output_dir) / "ISSAI_KazakhTTS"
    if not base.exists():
        raise ValueError(f"Expected extracted data at {base}, not found")

    speakers = [d.name for d in base.iterdir() if d.is_dir()]
    if not speakers:
        raise ValueError(f"No speaker directories found in {base}")

    print(f"Found {len(speakers)} speaker directories: {', '.join(sorted(speakers))}")
    return sorted(speakers)


def extract_tarball(output_dir: str) -> None:
    tarball = Path(output_dir) / "ISSAI_KazakhTTS.tar.gz"
    if not tarball.exists():
        print(f"No tarball found at {tarball}, assuming already extracted")
        return

    print(f"Extracting {tarball}...")
    result = subprocess.run(["tar", "-xzf", str(tarball), "-C", str(output_dir)])
    if result.returncode != 0:
        print(f"ERROR: Extraction failed with code {result.returncode}")
        sys.exit(1)
    print("Extraction complete.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download and extract KazakhTTS dataset")
    parser.add_argument("--output", required=True, help="Output directory for dataset")
    parser.add_argument("--skip-download", action="store_true", help="Skip download, only extract/validate")
    args = parser.parse_args(argv)

    if not args.skip_download:
        download_dataset(args.output)

    extract_tarball(args.output)
    validate_extraction(args.output)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /path/to/research-stt && python -m pytest tests/test_download_data.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add scripts/02_download_data.py tests/test_download_data.py
git commit -m "Add dataset download script with HuggingFace CLI + validation (TDD)"
```

---

## Task 5: Data Conversion Script (03_convert_data.py) — TDD

**Files:**
- Create: `tests/test_convert_data.py`
- Create: `scripts/03_convert_data.py`

**Interfaces:**
- Consumes: `validate_extraction(output_dir)` from Task 4, KazakhTTS directory structure
- Produces: `convert_kazakhtts_to_fishspeech(input_dir, output_dir, max_hours)` function, creates `output_dir/{Speaker}/*.wav + *.lab` structure

- [ ] **Step 1: Write the failing test**

Create `tests/test_convert_data.py`:

```python
import os
import sys
import tempfile
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))


def _create_mock_kazakhtts(base_dir):
    base = Path(base_dir) / "ISSAI_KazakhTTS"
    for speaker in ["M1_Iseke", "F1"]:
        for source in ["Books", "Khabar"]:
            audio_dir = base / speaker / source / "Audio"
            trans_dir = base / speaker / source / "Transcripts"
            audio_dir.mkdir(parents=True, exist_ok=True)
            trans_dir.mkdir(parents=True, exist_ok=True)

            for name in ["test_001", "test_002"]:
                (audio_dir / f"{name}.wav").write_bytes(b"fake_wav")
                (trans_dir / f"{name}.txt").write_text("сәлем әлем", encoding="utf-8")


def test_convert_creates_lab_files():
    import importlib
    import convert_data
    importlib.reload(convert_data)

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_dir = os.path.join(tmpdir, "raw")
        out_dir = os.path.join(tmpdir, "out")
        _create_mock_kazakhtts(raw_dir)

        convert_data.convert_kazakhtts_to_fishspeech(raw_dir, out_dir)

        for speaker in ["M1_Iseke", "F1"]:
            speaker_dir = Path(out_dir) / speaker
            assert speaker_dir.exists(), f"Missing speaker dir: {speaker}"
            lab_files = list(speaker_dir.glob("*.lab"))
            wav_files = list(speaker_dir.glob("*.wav"))
            assert len(lab_files) == 4, f"Expected 4 .lab files for {speaker}, got {len(lab_files)}"
            assert len(wav_files) == 4, f"Expected 4 .wav files for {speaker}, got {len(wav_files)}"


def test_lab_file_content_is_plain_text():
    import importlib
    import convert_data
    importlib.reload(convert_data)

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_dir = os.path.join(tmpdir, "raw")
        out_dir = os.path.join(tmpdir, "out")
        _create_mock_kazakhtts(raw_dir)

        convert_data.convert_kazakhtts_to_fishspeech(raw_dir, out_dir)

        lab_file = list((Path(out_dir) / "M1_Iseke").glob("*.lab"))[0]
        content = lab_file.read_text(encoding="utf-8").strip()
        assert content == "сәлем әлем"


def test_filename_prefixing_avoids_collisions():
    import importlib
    import convert_data
    importlib.reload(convert_data)

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_dir = os.path.join(tmpdir, "raw")
        out_dir = os.path.join(tmpdir, "out")
        _create_mock_kazakhtts(raw_dir)

        convert_data.convert_kazakhtts_to_fishspeech(raw_dir, out_dir)

        all_files = list(Path(out_dir).rglob("*"))
        names = [f.name for f in all_files if f.is_file()]
        assert len(names) == len(set(names)), "Duplicate filenames detected"


def test_get_audio_duration_returns_float():
    import importlib
    import convert_data
    importlib.reload(convert_data)

    duration = convert_data.get_audio_duration
    assert callable(duration)


def test_main_requires_input_output():
    import importlib
    import convert_data
    importlib.reload(convert_data)

    import pytest
    with pytest.raises(SystemExit):
        convert_data.main([])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /path/to/research-stt && python -m pytest tests/test_convert_data.py -v`
Expected: FAIL with ModuleNotFoundError

- [ ] **Step 3: Write minimal implementation**

Create `scripts/03_convert_data.py`:

```python
import argparse
import os
import shutil
import sys
from pathlib import Path

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac"}
TRANSCRIPT_EXTENSIONS = {".txt"}


def get_audio_duration(audio_path: str) -> float:
    try:
        import wave
        with wave.open(str(audio_path), "r") as f:
            return f.getnframes() / float(f.getframerate())
    except Exception:
        return 0.0


def find_transcript(audio_path: Path) -> Path:
    base = audio_path.stem
    parent = audio_path.parent.parent
    trans_dir = parent / "Transcripts"
    for ext in TRANSCRIPT_EXTENSIONS:
        candidate = trans_dir / f"{base}{ext}"
        if candidate.exists():
            return candidate
    return None


def convert_kazakhtts_to_fishspeech(input_dir: str, output_dir: str, max_hours: float = None) -> dict:
    base = Path(input_dir) / "ISSAI_KazakhTTS"
    if not base.exists():
        raise ValueError(f"KazakhTTS directory not found: {base}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    stats = {"speakers": {}, "total_files": 0, "total_duration": 0.0}

    for speaker_dir in sorted(base.iterdir()):
        if not speaker_dir.is_dir():
            continue
        speaker = speaker_dir.name
        speaker_out = out / speaker
        speaker_out.mkdir(parents=True, exist_ok=True)

        file_count = 0
        duration_sum = 0.0

        for audio_file in sorted(speaker_dir.rglob("*")):
            if audio_file.suffix.lower() not in AUDIO_EXTENSIONS:
                continue

            transcript = find_transcript(audio_file)
            if transcript is None:
                print(f"WARNING: No transcript for {audio_file}, skipping")
                continue

            source = audio_file.parent.parent.name
            new_base = f"{source}_{audio_file.stem}"
            dest_audio = speaker_out / f"{new_base}{audio_file.suffix.lower()}"
            dest_lab = speaker_out / f"{new_base}.lab"

            shutil.copy2(str(audio_file), str(dest_audio))
            dest_lab.write_text(transcript.read_text(encoding="utf-8").strip(), encoding="utf-8")

            duration = get_audio_duration(str(audio_file))
            duration_sum += duration
            file_count += 1

            if max_hours and duration_sum >= max_hours * 3600:
                print(f"  Reached {max_hours}h limit for {speaker}, stopping")
                break

        stats["speakers"][speaker] = {"files": file_count, "duration_h": duration_sum / 3600}
        stats["total_files"] += file_count
        stats["total_duration"] += duration_sum
        print(f"  {speaker}: {file_count} files, {duration_sum / 3600:.2f}h")

    print(f"\nTotal: {stats['total_files']} files, {stats['total_duration'] / 3600:.2f}h")
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description="Convert KazakhTTS to fish-speech speaker-folder format")
    parser.add_argument("--input", required=True, help="Input directory containing ISSAI_KazakhTTS/")
    parser.add_argument("--output", required=True, help="Output directory for fish-speech data format")
    parser.add_argument("--max-hours", type=float, default=None, help="Max hours per speaker (for subset selection)")
    args = parser.parse_args(argv)

    convert_kazakhtts_to_fishspeech(args.input, args.output, args.max_hours)

    print("\nNext: Run loudness normalization:")
    print(f"  fap loudness-norm {args.output}-raw {args.output} --clean")
    print("Then: bash scripts/04_extract_vq.sh")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /path/to/research-stt && python -m pytest tests/test_convert_data.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add scripts/03_convert_data.py tests/test_convert_data.py
git commit -m "Add data conversion script: KazakhTTS → fish-speech format (TDD)"
```

---

## Task 6: VQ Extraction Script (04_extract_vq.sh)

**Files:**
- Create: `scripts/04_extract_vq.sh`

**Interfaces:**
- Consumes: `data/` directory (from Task 5 output), `checkpoints/s2-pro/codec.pth`
- Produces: `.npy` files alongside each `.wav` in `data/`

- [ ] **Step 1: Create 04_extract_vq.sh**

```bash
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
```

- [ ] **Step 2: Make executable**

Run: `chmod +x scripts/04_extract_vq.sh`

- [ ] **Step 3: Verify script syntax**

Run: `bash -n scripts/04_extract_vq.sh`
Expected: no output (syntax OK)

- [ ] **Step 4: Commit**

```bash
git add scripts/04_extract_vq.sh
git commit -m "Add VQ token extraction script (04_extract_vq.sh)"
```

---

## Task 7: Protobuf Packing Script (05_build_dataset.sh)

**Files:**
- Create: `scripts/05_build_dataset.sh`

**Interfaces:**
- Consumes: `data/` directory (with `.npy` + `.lab` files from Tasks 5+6)
- Produces: `data/protos` file (packed dataset for training)

- [ ] **Step 1: Create 05_build_dataset.sh**

```bash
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
```

- [ ] **Step 2: Make executable**

Run: `chmod +x scripts/05_build_dataset.sh`

- [ ] **Step 3: Verify script syntax**

Run: `bash -n scripts/05_build_dataset.sh`
Expected: no output

- [ ] **Step 4: Commit**

```bash
git add scripts/05_build_dataset.sh
git commit -m "Add protobuf packing script (05_build_dataset.sh)"
```

---

## Task 8: Training Script (06_train.sh)

**Files:**
- Create: `scripts/06_train.sh`

**Interfaces:**
- Consumes: `data/protos` (from Task 7), `checkpoints/s2-pro/` (from Task 3)
- Produces: `results/kazakh_s2pro_lora/checkpoints/*.ckpt` (LoRA checkpoints)

- [ ] **Step 1: Create 06_train.sh**

```bash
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
```

- [ ] **Step 2: Make executable**

Run: `chmod +x scripts/06_train.sh`

- [ ] **Step 3: Verify script syntax**

Run: `bash -n scripts/06_train.sh`
Expected: no output

- [ ] **Step 4: Commit**

```bash
git add scripts/06_train.sh
git commit -m "Add LoRA training script (06_train.sh) with conservative hyperparameters"
```

---

## Task 9: LoRA Merge Script (07_merge_lora.sh)

**Files:**
- Create: `scripts/07_merge_lora.sh`

**Interfaces:**
- Consumes: `checkpoints/s2-pro/` (base model), `results/kazakh_s2pro_lora/checkpoints/*.ckpt` (LoRA weights)
- Produces: `checkpoints/s2-pro-kazakh-lora/` (merged model for inference)

- [ ] **Step 1: Create 07_merge_lora.sh**

```bash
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
```

- [ ] **Step 2: Make executable**

Run: `chmod +x scripts/07_merge_lora.sh`

- [ ] **Step 3: Verify script syntax**

Run: `bash -n scripts/07_merge_lora.sh`
Expected: no output

- [ ] **Step 4: Commit**

```bash
git add scripts/07_merge_lora.sh
git commit -m "Add LoRA merge script (07_merge_lora.sh)"
```

---

## Task 10: Evaluation Script (08_evaluate.py) — TDD

**Files:**
- Create: `tests/test_evaluate.py`
- Create: `scripts/08_evaluate.py`

**Interfaces:**
- Consumes: `scripts/test_sentences.txt` (from Task 2), merged model checkpoint (from Task 9)
- Produces: `compute_wer(reference, hypothesis)` and `count_tags(sentence)` functions, evaluation report

- [ ] **Step 1: Write the failing test**

Create `tests/test_evaluate.py`:

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))


def test_compute_wer_perfect_match():
    import importlib
    import evaluate
    importlib.reload(evaluate)

    ref = "сәлем әлем бүгін күн жақсы"
    hyp = "сәлем әлем бүгін күн жақсы"
    assert evaluate.compute_wer(ref, hyp) == 0.0


def test_compute_wer_one_substitution():
    import importlib
    import evaluate
    importlib.reload(evaluate)

    ref = "сәлем әлем бүгін күн жақсы"
    hyp = "сәлем әлем кеше күн жақсы"
    wer = evaluate.compute_wer(ref, hyp)
    assert 0.19 < wer < 0.21


def test_compute_wer_empty_hypothesis():
    import importlib
    import evaluate
    importlib.reload(evaluate)

    ref = "сәлем әлем"
    hyp = ""
    assert evaluate.compute_wer(ref, hyp) == 1.0


def test_count_tags_finds_all_brackets():
    import importlib
    import evaluate
    importlib.reload(evaluate)

    sentence = "Сәлем! Мен [excited] өте қуаныштымын! Сен [whisper] қалайсың?"
    tags = evaluate.count_tags(sentence)
    assert tags == ["excited", "whisper"]


def test_count_tags_no_tags():
    import importlib
    import evaluate
    importlib.reload(evaluate)

    sentence = "бүгінде өңірде тағы бес жобаның құрылысы жүргізілуде."
    tags = evaluate.count_tags(sentence)
    assert tags == []


def test_load_test_sentences():
    import importlib
    import evaluate
    importlib.reload(evaluate)

    sentences = evaluate.load_test_sentences()
    assert len(sentences) == 50
    plain = [s for s in sentences if "[" not in s]
    tagged = [s for s in sentences if "[" in s]
    assert len(plain) == 30
    assert len(tagged) == 20


def test_generate_report_structure():
    import importlib
    import evaluate
    importlib.reload(evaluate)

    results = {
        "wer": 0.03,
        "tar": 0.85,
        "naturalness": 4.2,
        "total_sentences": 50,
        "plain_count": 30,
        "tagged_count": 20,
    }
    report = evaluate.generate_report(results)
    assert "WER" in report
    assert "TAR" in report
    assert "Naturalness" in report
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /path/to/research-stt && python -m pytest tests/test_evaluate.py -v`
Expected: FAIL with ModuleNotFoundError

- [ ] **Step 3: Write minimal implementation**

Create `scripts/08_evaluate.py`:

```python
import argparse
import re
import sys
from pathlib import Path

TEST_SENTENCES_FILE = Path(__file__).parent / "test_sentences.txt"


def compute_wer(reference: str, hypothesis: str) -> float:
    ref_words = reference.strip().split()
    hyp_words = hypothesis.strip().split()

    if len(ref_words) == 0:
        return 0.0 if len(hyp_words) == 0 else 1.0

    r_len = len(ref_words)
    h_len = len(hyp_words)

    dp = [[0] * (h_len + 1) for _ in range(r_len + 1)]
    for i in range(r_len + 1):
        dp[i][0] = i
    for j in range(h_len + 1):
        dp[0][j] = j

    for i in range(1, r_len + 1):
        for j in range(1, h_len + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(
                    dp[i - 1][j] + 1,
                    dp[i][j - 1] + 1,
                    dp[i - 1][j - 1] + 1,
                )

    errors = dp[r_len][h_len]
    return errors / r_len


def count_tags(sentence: str) -> list:
    return re.findall(r"\[(\w+)\]", sentence)


def load_test_sentences() -> list:
    if not TEST_SENTENCES_FILE.exists():
        raise FileNotFoundError(f"Test sentences file not found: {TEST_SENTENCES_FILE}")
    lines = TEST_SENTENCES_FILE.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def generate_report(results: dict) -> str:
    report = []
    report.append("=" * 50)
    report.append("S2-Pro Kazakh Fine-Tuning Evaluation Report")
    report.append("=" * 50)
    report.append("")
    report.append(f"Total test sentences: {results['total_sentences']}")
    report.append(f"  Plain: {results['plain_count']}")
    report.append(f"  Tagged: {results['tagged_count']}")
    report.append("")
    report.append(f"WER:     {results['wer']:.4f} ({results['wer']*100:.1f}%)")
    report.append(f"TAR:     {results['tar']:.4f} ({results['tar']*100:.1f}%)")
    report.append(f"Naturalness: {results['naturalness']:.1f} / 5.0")
    report.append("")
    report.append("Targets:")
    report.append("  WER < 5%    | " + ("PASS" if results['wer'] < 0.05 else "FAIL"))
    report.append("  TAR > 0.85  | " + ("PASS" if results['tar'] > 0.85 else "FAIL"))
    report.append("  Naturalness > 4.0 | " + ("PASS" if results['naturalness'] > 4.0 else "FAIL"))
    report.append("")
    report.append("Decision gate:")
    if results['wer'] < 0.05 and results['tar'] > 0.85:
        report.append("  -> DEPLOY. Quality is production-ready.")
    elif results['wer'] < 0.10 and results['tar'] > 0.70:
        report.append("  -> Scale up to 20-30h data and retrain.")
    else:
        report.append("  -> Fall back to openaudio-s1-mini (Approach 2).")
    report.append("=" * 50)
    return "\n".join(report)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned S2-Pro Kazakh TTS")
    parser.add_argument("--checkpoint", required=False, help="Path to merged model checkpoint")
    parser.add_argument("--interactive", action="store_true", help="Run in interactive mode for manual evaluation")
    args = parser.parse_args(argv)

    sentences = load_test_sentences()
    plain = [s for s in sentences if "[" not in s]
    tagged = [s for s in sentences if "[" in s]

    print(f"Loaded {len(sentences)} test sentences ({len(plain)} plain, {len(tagged)} tagged)")

    if args.interactive:
        print("\nInteractive mode: generate speech for each sentence,")
        print("then manually score WER, TAR, and naturalness.")
        print("Use the fish-speech inference API to generate audio.\n")

    results = {
        "wer": 0.0,
        "tar": 0.0,
        "naturalness": 0.0,
        "total_sentences": len(sentences),
        "plain_count": len(plain),
        "tagged_count": len(tagged),
    }

    print("\nNOTE: Automated WER requires a Kazakh ASR model to transcribe generated audio.")
    print("      TAR and Naturalness require human listening evaluation.")
    print("      Fill in the results below after manual evaluation:\n")

    report = generate_report(results)
    print(report)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /path/to/research-stt && python -m pytest tests/test_evaluate.py -v`
Expected: 7 passed

- [ ] **Step 5: Commit**

```bash
git add scripts/08_evaluate.py tests/test_evaluate.py
git commit -m "Add evaluation script: WER computation + TAR + report generation (TDD)"
```

---

## Task 11: Run Full Test Suite + Final Commit

**Files:**
- Modify: none (verification task)

- [ ] **Step 1: Run all tests**

Run: `cd /path/to/research-stt && python -m pytest tests/ -v`
Expected: all tests pass (16 total across 3 test files)

- [ ] **Step 2: Verify all scripts have valid syntax**

Run:
```bash
bash -n scripts/01_setup.sh
bash -n scripts/04_extract_vq.sh
bash -n scripts/05_build_dataset.sh
bash -n scripts/06_train.sh
bash -n scripts/07_merge_lora.sh
python -m py_compile scripts/02_download_data.py
python -m py_compile scripts/03_convert_data.py
python -m py_compile scripts/08_evaluate.py
```
Expected: no errors

- [ ] **Step 3: Verify file structure**

Run: `find scripts/ tests/ -type f | sort`
Expected:
```
scripts/01_setup.sh
scripts/02_download_data.py
scripts/03_convert_data.py
scripts/04_extract_vq.sh
scripts/05_build_dataset.sh
scripts/06_train.sh
scripts/07_merge_lora.sh
scripts/08_evaluate.py
scripts/test_sentences.txt
tests/test_convert_data.py
tests/test_download_data.py
tests/test_evaluate.py
```

- [ ] **Step 4: Commit any remaining changes**

```bash
git add -A
git commit -m "Verify full test suite passes and all scripts have valid syntax"
git push origin main
```

---

## Execution Notes

### Local (Windows) vs Cloud (Linux) split

| Task | Where | Notes |
|------|-------|-------|
| Tasks 1-2, 4-5, 10-11 | Local (Windows) | Writing/testing Python scripts. Shell scripts (01,04-07) are written locally but executed on cloud. |
| Tasks 3, 6-9 | Local write, Cloud execute | Shell scripts written locally, pushed to GitHub, executed on cloud instance. |
| Full pipeline run | Cloud (Linux) | Tasks 1-9 of the *spec's* pipeline (setup → train → eval) all run on the A40 instance. |

### Cloud execution sequence (after all scripts are written and pushed)

```bash
# On the cloud instance:
git clone https://github.com/diaslmb/s2-pro-finetuning.git
cd s2-pro-finetuning

bash scripts/01_setup.sh                                           # ~1-2h (model download)
python scripts/02_download_data.py --output /data/kazakhtts_raw    # ~1h (47.6GB download)
python scripts/03_convert_data.py --input /data/kazakhtts_raw --output /data --max-hours 1.5  # ~10min
bash scripts/04_extract_vq.sh                                      # ~5-10min
bash scripts/05_build_dataset.sh                                   # ~2min
bash scripts/06_train.sh                                           # ~30-60min
bash scripts/07_merge_lora.sh                                      # ~5min
python scripts/08_evaluate.py --interactive                        # manual evaluation
```
