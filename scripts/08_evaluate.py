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
