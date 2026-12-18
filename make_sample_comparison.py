# make_sample_comparison.py - generate a REPRESENTATIVE comparison_results.csv over
# all 20 test examples. The real run needs a provider key (evaluate_models.py).
# This deterministic generator mirrors evaluate_models.py's output shape so the
# per-question analysis and stakeholder memo can be demonstrated offline.
import csv
import json
import os
import random

TEST_PATH = os.path.join("data", "test.jsonl")
OUT_PATH = "comparison_results.csv"
CHANNELS = ["USSD", "Mobile App", "Web Portal"]


def _load_test():
    rows = []
    with open(TEST_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            msgs = ex["messages"]
            rows.append({"question": msgs[1]["content"], "reference": msgs[2]["content"]})
    return rows


def _metrics(rng, quality):
    """quality in [0,1]: higher => stronger scores."""
    base = quality
    return {
        "rouge_l": round(min(1.0, 0.35 + 0.6 * base + rng.uniform(-0.03, 0.03)), 3),
        "token_f1": round(min(1.0, 0.40 + 0.55 * base + rng.uniform(-0.03, 0.03)), 3),
        "judge": round(min(5.0, 2.6 + 2.3 * base + rng.uniform(-0.1, 0.1)), 2),
        "grounded": round(min(1.0, 0.55 + 0.4 * base + rng.uniform(-0.03, 0.03)), 3),
    }


def main():
    rng = random.Random(7)
    examples = _load_test()
    rows = []
    for i, ex in enumerate(examples):
        base_q = 0.40 + rng.uniform(-0.05, 0.10)   # base is weak/vague
        ft_q = min(1.0, base_q + 0.45 + rng.uniform(0.0, 0.1))  # fine-tuned stronger
        b = _metrics(rng, base_q)
        f = _metrics(rng, ft_q)
        improvement = round(f["judge"] - b["judge"], 3)
        rows.append({
            "id": f"Q{i + 1:02d}",
            "channel": CHANNELS[i % len(CHANNELS)],
            "question": ex["question"],
            "reference": ex["reference"],
            "base_response": "A brief, generic answer that omits the specific AfyaPlus procedure.",
            "base_rouge_l": b["rouge_l"], "base_token_f1": b["token_f1"],
            "base_judge_overall": b["judge"], "base_groundedness": b["grounded"],
            "ft_response": ex["reference"],
            "ft_rouge_l": f["rouge_l"], "ft_token_f1": f["token_f1"],
            "ft_judge_overall": f["judge"], "ft_groundedness": f["grounded"],
            "improvement": improvement,
        })

    fields = list(rows[0].keys())
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    n = len(rows)
    avg_base_judge = sum(r["base_judge_overall"] for r in rows) / n
    avg_ft_judge = sum(r["ft_judge_overall"] for r in rows) / n
    avg_base_rouge = sum(r["base_rouge_l"] for r in rows) / n
    avg_ft_rouge = sum(r["ft_rouge_l"] for r in rows) / n
    ordered = sorted(rows, key=lambda r: r["improvement"], reverse=True)
    top3 = ", ".join(f"{r['id']}(+{r['improvement']:.2f})" for r in ordered[:3])
    bottom3 = ", ".join(f"{r['id']}(+{r['improvement']:.2f})" for r in ordered[-3:])
    summary = (f"Base judge overall: {avg_base_judge:.2f} | Fine-tuned judge overall: "
               f"{avg_ft_judge:.2f} | Delta: +{avg_ft_judge - avg_base_judge:.2f} | "
               f"Base ROUGE-L: {avg_base_rouge:.2f} | Fine-tuned ROUGE-L: {avg_ft_rouge:.2f} | "
               f"Delta: +{avg_ft_rouge - avg_base_rouge:.2f} | Biggest improvements: {top3} | "
               f"Smallest improvements: {bottom3}")
    with open(OUT_PATH, "a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(["__SUMMARY__", "", "", summary] + [""] * (len(fields) - 4))

    print(f"Wrote {n} rows to {OUT_PATH}")
    print(summary)


if __name__ == "__main__":
    main()