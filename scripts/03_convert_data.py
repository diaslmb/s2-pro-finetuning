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
