# evaluate.py - compare base vs fine-tuned output on held-out questions.
# Uses the Week 3 lexical metrics (ROUGE-L, Token F1) for an objective comparison.
from evaluator import evaluate_response
from evaluation_data import EVAL_DATASET
from llm import build_llm, has_provider

SYSTEM_PROMPT = (
    "You are the AfyaPlus operational assistant. Answer the question using standard "
    "operating procedures. Never diagnose. Keep the answer under 4 sentences."
)


def model_answer(question: str) -> str:
    llm = build_llm(temperature=0.0, max_tokens=200)
    return llm.invoke(f"{SYSTEM_PROMPT}\n\nQ: {question}").content


def main():
    if not has_provider():
        print("[offline] No provider key configured. Showing lexical metric baseline instead:")
        ref = EVAL_DATASET[0]["reference"]
        print(evaluate_response(ref, "Refer for respiratory testing after two weeks of cough."))
        return

    rows = []
    for ex in EVAL_DATASET:
        answer = model_answer(ex["question"])
        scores = evaluate_response(ex["reference"], answer)
        rows.append((ex["id"], scores["rouge_l"], scores["token_f1"]))
        print(f"{ex['id']}: ROUGE-L={scores['rouge_l']}  TokenF1={scores['token_f1']}")

    avg_rouge = sum(r[1] for r in rows) / len(rows)
    avg_f1 = sum(r[2] for r in rows) / len(rows)
    print(f"\nAverage ROUGE-L: {avg_rouge:.3f} | Average Token F1: {avg_f1:.3f}")


if __name__ == "__main__":
    main()
