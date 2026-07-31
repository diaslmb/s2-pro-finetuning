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
