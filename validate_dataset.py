# validate_dataset.py - standalone validation report over prepared JSONL splits.
import json
import os
from data_prep import validate_dataset

DATA_DIR = "data"


def load_split(name: str) -> list:
    path = os.path.join(DATA_DIR, f"{name}.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    all_examples = []
    for split in ("train", "val", "test"):
        examples = load_split(split)
        all_examples.extend(examples)
        report = validate_dataset(examples)
        print(
            f"{split:>5}: {report['valid_examples']}/{report['total_examples']} valid, "
            f"{report['error_count']} errors, {report['warning_count']} warnings, "
            f"tokens={report['min_tokens']}-{report['max_tokens']} (avg {report['avg_tokens']})"
        )

    if not all_examples:
        raise SystemExit("No data found. Run `python data_prep.py` first.")

    combined = validate_dataset(all_examples)
    print("\n=== COMBINED VALIDATION SUMMARY ===")
    print(f"Total examples : {combined['total_examples']}")
    print(f"Valid examples : {combined['valid_examples']}")
    print(f"Errors         : {combined['error_count']}")
    print(f"Warnings       : {combined['warning_count']}")
    print(
        f"Token range    : {combined['min_tokens']}-{combined['max_tokens']} "
        f"(avg {combined['avg_tokens']}, ceiling 2048)"
    )
