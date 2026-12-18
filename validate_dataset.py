# validate_dataset.py - standalone validation report over prepared JSONL splits.
import json
import os
from data_prep import validate_dataset

DATA_DIR = "data"


def load_split(name):
    path = os.path.join(DATA_DIR, f"{name}.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    total = 0
    for split in ("train", "val", "test"):
        examples = load_split(split)
        total += len(examples)
        report = validate_dataset(examples)
        print(f"{split:>5}: {report['valid_examples']}/{report['total_examples']} valid, "
              f"{report['error_count']} errors, {report['warning_count']} warnings")
    if total == 0:
        print("No data found. Run `python data_prep.py` first.")
    else:
        print(f"\nTotal examples: {total}")
