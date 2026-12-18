# data_prep.py - load -> format -> validate -> 80/10/10 split into JSONL.
import json
import os
import random

SYSTEM_PROMPT = """You are the AfyaPlus operational assistant. You help clinicians and patients navigate clinical workflows, appointment scheduling, and internal triage protocols. Your responses must be:
- Precise and aligned with standard operating procedures (SOPs)
- Focused on administrative guidance
- Safety-conscious, always directing patients to appropriate clinical staff for medical diagnostics
- Clear, professional, and empathetic
Do not provide medical diagnoses or treatment plans; instead, guide users to the correct AfyaPlus clinical service or provider."""


def load_and_validate_data(file_path: str) -> list:
    with open(file_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    data = payload["records"] if isinstance(payload, dict) else payload
    if len(data) < 5:
        raise ValueError("Dataset too small: please provide at least 5 records.")
    return data


def format_example(qa: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": qa["question"]},
            {"role": "assistant", "content": qa["answer"]},
        ]
    }


def validate_dataset(examples: list) -> dict:
    errors, warnings = [], []
    seen_questions = set()
    token_counts = []

    for i, example in enumerate(examples):
        msgs = example.get("messages", [])
        if len(msgs) != 3:
            errors.append(f"Example {i}: expected 3 messages, got {len(msgs)}")
            continue
        roles = [m.get("role") for m in msgs]
        if roles != ["system", "user", "assistant"]:
            errors.append(f"Example {i}: wrong role order {roles}")
            continue
        for msg in msgs:
            if not msg.get("content", "").strip():
                errors.append(f"Example {i}: empty content in role '{msg['role']}'")

        user_content = msgs[1]["content"]
        if user_content in seen_questions:
            warnings.append(f"Example {i}: duplicate question")
        seen_questions.add(user_content)

        # Approximate token count (chars / 4 + template overhead)
        tokens = sum(len(m.get("content", "")) for m in msgs) // 4 + 30
        token_counts.append(tokens)
        if tokens > 2048:
            errors.append(f"Example {i}: too long ({tokens} tokens)")

    return {
        "total_examples": len(examples),
        "errors": errors,
        "warnings": warnings,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "avg_tokens": round(sum(token_counts) / len(token_counts), 1) if token_counts else 0,
        "min_tokens": min(token_counts) if token_counts else 0,
        "max_tokens": max(token_counts) if token_counts else 0,
        "valid_examples": len(examples) - len(errors),
    }


def split_and_save(examples: list, output_dir: str = "data") -> None:
    os.makedirs(output_dir, exist_ok=True)
    random.seed(42)
    shuffled = examples[:]
    random.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * 0.80)
    n_val = int(n * 0.10)

    splits = [
        ("train", shuffled[:n_train]),
        ("val", shuffled[n_train:n_train + n_val]),
        ("test", shuffled[n_train + n_val:]),
    ]
    for split_name, split_data in splits:
        path = os.path.join(output_dir, f"{split_name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for ex in split_data:
                f.write(json.dumps(ex) + "\n")
        print(f"Saved {len(split_data)} examples to {path}")

    print(f"\nSplit summary: {len(splits[0][1])} train | {len(splits[1][1])} val | {len(splits[2][1])} test")


if __name__ == "__main__":
    raw_data = load_and_validate_data("sample_data.json")
    formatted = [format_example(record) for record in raw_data]
    print(f"Formatted {len(formatted)} examples")

    report = validate_dataset(formatted)
    print("\n=== DATASET VALIDATION REPORT ===")
    for key in ("total_examples", "valid_examples", "error_count", "warning_count",
                "avg_tokens", "min_tokens", "max_tokens"):
        print(f"{key}: {report[key]}")
    for e in report["errors"]:
        print(f"  ERROR: {e}")
    for w in report["warnings"]:
        print(f"  WARN:  {w}")

    if report["error_count"] == 0:
        split_and_save(formatted)
        print("\nDataset preparation complete. Ready to train.")
    else:
        print("\nFix the errors above before splitting.")
