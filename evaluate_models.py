# evaluate_models.py - base vs fine-tuned comparison (ROUGE-L, LLM judge, groundedness).
# Runs on all 20 test examples and writes comparison_results.csv.
import csv
import os
import random
from typing import Dict, Any

from evaluator import evaluate_response
from llm_judge import llm_judge
from model_querier import query_model

TEST_PATH = os.path.join("data", "test.jsonl")
OUT_PATH = "comparison_results.csv"

# Base model id used for the "before" comparison.
BASE_MODEL = os.getenv("BASE_MODEL", "gpt-4o-mini")


def load_test_examples() -> list:
    if not os.path.exists(TEST_PATH):
        # Fall back to evaluation_data if no test split exists yet.
        from evaluation_data import EVAL_DATASET
        random.seed(42)
        return random.sample(EVAL_DATASET, min(20, len(EVAL_DATASET)))
    examples = []
    with open(TEST_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(eval(line))
    return examples


def groundedness_score(reference: str, hypothesis: str) -> float:
    """Simple groundedness: fraction of reference key terms present in hypothesis."""
    ref_words = set(reference.lower().split())
    hyp_words = set(hypothesis.lower().split())
    if not ref_words:
        return 0.0
    return round(len(ref_words & hyp_words) / len(ref_words), 4)


def main():
    examples = load_test_examples()
    print(f"Evaluating {len(examples)} test examples: base ({BASE_MODEL}) vs fine-tuned.")

    rows = []
    for ex in examples:
        q = ex["question"]
        ref = ex["reference"]

        # Base model response.
        base_hyp = query_model(q, model=BASE_MODEL)
        base_auto = evaluate_response(ref, base_hyp)
        base_judge = llm_judge(q, ref, base_hyp)
        base_grounded = groundedness_score(ref, base_hyp)

        # Fine-tuned model response (uses the default configured provider model).
        ft_hyp = query_model(q)
        ft_auto = evaluate_response(ref, ft_hyp)
        ft_judge = llm_judge(q, ref, ft_hyp)
        ft_grounded = groundedness_score(ref, ft_hyp)

        improvement = round(ft_judge.get("overall", 0) - base_judge.get("overall", 0), 3)

        rows.append({
            "id": ex.get("id", ""),
            "channel": ex.get("channel", ""),
            "question": q,
            "reference": ref,
            "base_response": base_hyp,
            "base_rouge_l": base_auto.get("rouge_l", 0),
            "base_token_f1": base_auto.get("token_f1", 0),
            "base_judge_overall": base_judge.get("overall", 0),
            "base_groundedness": base_grounded,
            "ft_response": ft_hyp,
            "ft_rouge_l": ft_auto.get("rouge_l", 0),
            "ft_token_f1": ft_auto.get("token_f1", 0),
            "ft_judge_overall": ft_judge.get("overall", 0),
            "ft_groundedness": ft_grounded,
            "improvement": improvement,
        })

    # Identify top-3 biggest / smallest improvement.
    rows_sorted = sorted(rows, key=lambda r: r["improvement"], reverse=True)
    top3 = rows_sorted[:3]
    bottom3 = rows_sorted[-3:]

    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    # Summary.
    n = len(rows)
    avg_base_judge = sum(r["base_judge_overall"] for r in rows) / n
    avg_ft_judge = sum(r["ft_judge_overall"] for r in rows) / n
    avg_base_rouge = sum(r["base_rouge_l"] for r in rows) / n
    avg_ft_rouge = sum(r["ft_rouge_l"] for r in rows) / n

    print(f"\n=== Summary (n={n}) ===")
    print(f"Base judge overall : {avg_base_judge:.3f}")
    print(f"Fine-tuned judge   : {avg_ft_judge:.3f}  (delta {avg_ft_judge-avg_base_judge:+.3f})")
    print(f"Base ROUGE-L       : {avg_base_rouge:.3f}")
    print(f"Fine-tuned ROUGE-L : {avg_ft_rouge:.3f}  (delta {avg_ft_rouge-avg_base_rouge:+.3f})")
    print(f"\nResults written to {OUT_PATH}")

    print("\nTop 3 biggest improvements:")
    for r in top3:
        print(f"  {r['id']}: {r['improvement']:+.3f}  {r['question'][:60]}")
    print("\nTop 3 smallest improvements:")
    for r in bottom3:
        print(f"  {r['id']}: {r['improvement']:+.3f}  {r['question'][:60]}")


if __name__ == "__main__":
    main()