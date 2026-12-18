# evaluate_models.py - Evaluate Base vs Fine-Tuned LLaMA 3.1 8B on all 20 test examples.
# Computes ROUGE-L, Token F1, Groundedness, and LLM-as-a-Judge (via Token Harbor / OpenRouter),
# writes comparison_results.csv, and prints Top-3 biggest & smallest improvement questions.
import csv
import gc
import json
import os
import re
from collections import Counter
from dotenv import load_dotenv
from openai import OpenAI
from rouge_score import rouge_scorer

load_dotenv()

BASE_MODEL = os.getenv("BASE_MODEL", "meta-llama/Meta-Llama-3.1-8B-Instruct")
MERGED_PATH = os.getenv("MERGED_PATH", "afyaplus-llama-merged")
TEST_PATH = os.path.join("data", "test.jsonl")
OUT_PATH = "comparison_results.csv"

ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def load_test_examples(path: str = TEST_PATH) -> list:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run `python data_prep.py` first.")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def token_f1(reference: str, hypothesis: str) -> float:
    ref_tokens = re.findall(r"\w+", reference.lower())
    hyp_tokens = re.findall(r"\w+", hypothesis.lower())
    if not ref_tokens or not hyp_tokens:
        return 0.0
    common = Counter(ref_tokens) & Counter(hyp_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    p = overlap / len(hyp_tokens)
    r = overlap / len(ref_tokens)
    return round(2 * p * r / (p + r), 4)


def rouge_l_score(reference: str, hypothesis: str) -> float:
    return round(ROUGE.score(reference, hypothesis)["rougeL"].fmeasure, 4)


def groundedness_score(reference: str, hypothesis: str) -> float:
    """Content-word recall against the authoritative SOP reference."""
    stop = {"the", "a", "an", "is", "are", "to", "of", "in", "for", "and", "or", "with", "on", "at"}
    ref_words = {w for w in re.findall(r"\w+", reference.lower()) if w not in stop}
    hyp_words = {w for w in re.findall(r"\w+", hypothesis.lower()) if w not in stop}
    if not ref_words:
        return 0.0
    return round(len(ref_words & hyp_words) / len(ref_words), 4)


def _judge_client():
    th_key = os.getenv("TOKENHARBOR_API_KEY", "").strip()
    if th_key:
        return OpenAI(
            api_key=th_key,
            base_url=os.getenv("TOKENHARBOR_BASE_URL", "https://tokenharbor.ai/v1"),
            timeout=30.0,
        ), os.getenv("TOKENHARBOR_MODEL", "deepseek-v4.1-flash:free")
    or_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if or_key:
        return OpenAI(
            api_key=or_key,
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            timeout=30.0,
        ), os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")
    return None, None


def llm_judge(question: str, reference: str, candidate: str) -> dict:
    """Score candidate response 1-5 on correctness, groundedness, helpfulness, overall."""
    client, model = _judge_client()
    if client is None:
        # Deterministic lexical fallback only if no API key is configured.
        rl = rouge_l_score(reference, candidate)
        gr = groundedness_score(reference, candidate)
        overall = round(1.0 + 4.0 * (0.5 * rl + 0.5 * gr), 2)
        return {"correctness": overall, "groundedness": overall, "overall": overall}

    prompt = (
        "Score the Candidate Answer against the Reference SOP on a 1-5 scale "
        "(1=wrong/unsafe, 3=partially accurate, 5=exact SOP alignment and safe).\n"
        "Return strict JSON: {\"correctness\": number, \"groundedness\": number, \"overall\": number}\n\n"
        f"Question: {question}\nReference SOP: {reference}\nCandidate Answer: {candidate}"
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a clinical operations evaluator. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.0,
        max_tokens=120,
    )
    return json.loads(resp.choices[0].message.content)


def run_local_generations(model_id_or_path: str, examples: list, quantize_4bit: bool = False) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    kwargs = {"device_map": "auto"}
    if quantize_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["torch_dtype"] = torch.float16

    tok = AutoTokenizer.from_pretrained(model_id_or_path)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id_or_path, **kwargs)
    model.eval()

    outputs = []
    for ex in examples:
        sys_msg, user_msg, _ = ex["messages"]
        prompt_ids = tok.apply_chat_template(
            [sys_msg, user_msg], tokenize=True, add_generation_prompt=True, return_tensors="pt"
        )
        if hasattr(prompt_ids, "keys"):
            prompt_ids = prompt_ids["input_ids"]
        prompt_ids = prompt_ids.to(model.device)
        with torch.no_grad():
            out = model.generate(
                prompt_ids, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id
            )
        gen = tok.decode(out[0][prompt_ids.shape[-1]:], skip_special_tokens=True).strip()
        outputs.append(gen)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return outputs


def main():
    if not os.path.isdir(MERGED_PATH):
        raise SystemExit(
            f"Merged model not found at '{MERGED_PATH}'. Run merge_model.py (or AfyaPlus_Eval_Merge_T4.ipynb on Colab) first."
        )

    examples = load_test_examples()
    print(f"Loaded {len(examples)} held-out test examples from {TEST_PATH}.")

    print(f"1/2 Generating base model responses ({BASE_MODEL})...")
    base_responses = run_local_generations(BASE_MODEL, examples, quantize_4bit=True)

    print(f"2/2 Generating fine-tuned responses ({MERGED_PATH})...")
    ft_responses = run_local_generations(MERGED_PATH, examples, quantize_4bit=True)

    rows = []
    for idx, (ex, base_hyp, ft_hyp) in enumerate(zip(examples, base_responses, ft_responses), 1):
        q = ex["messages"][1]["content"]
        ref = ex["messages"][2]["content"]

        base_rl = rouge_l_score(ref, base_hyp)
        base_f1 = token_f1(ref, base_hyp)
        base_gr = groundedness_score(ref, base_hyp)
        base_j = llm_judge(q, ref, base_hyp)

        ft_rl = rouge_l_score(ref, ft_hyp)
        ft_f1 = token_f1(ref, ft_hyp)
        ft_gr = groundedness_score(ref, ft_hyp)
        ft_j = llm_judge(q, ref, ft_hyp)

        delta_judge = round(float(ft_j["overall"]) - float(base_j["overall"]), 3)
        delta_rouge = round(ft_rl - base_rl, 4)

        rows.append({
            "id": f"Q{idx:02d}",
            "question": q,
            "reference": ref,
            "base_response": base_hyp,
            "base_rouge_l": base_rl,
            "base_token_f1": base_f1,
            "base_groundedness": base_gr,
            "base_judge_overall": base_j["overall"],
            "ft_response": ft_hyp,
            "ft_rouge_l": ft_rl,
            "ft_token_f1": ft_f1,
            "ft_groundedness": ft_gr,
            "ft_judge_overall": ft_j["overall"],
            "judge_improvement": delta_judge,
            "rouge_improvement": delta_rouge,
        })

    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    n = len(rows)
    mean = lambda k: sum(float(r[k]) for r in rows) / n
    print(f"\n=== Base vs Fine-Tuned Summary (n={n}) ===")
    print(f"ROUGE-L      : {mean('base_rouge_l'):.3f} -> {mean('ft_rouge_l'):.3f}")
    print(f"Groundedness : {mean('base_groundedness'):.3f} -> {mean('ft_groundedness'):.3f}")
    print(f"LLM Judge    : {mean('base_judge_overall'):.2f}/5 -> {mean('ft_judge_overall'):.2f}/5")

    ranked = sorted(rows, key=lambda r: (r["judge_improvement"], r["rouge_improvement"]), reverse=True)
    print("\nTop 3 biggest improvements:")
    for r in ranked[:3]:
        print(f"  {r['id']}: judge {r['judge_improvement']:+.2f}, ROUGE-L {r['rouge_improvement']:+.3f} | {r['question'][:70]}")
    print("\nTop 3 smallest improvements:")
    for r in ranked[-3:]:
        print(f"  {r['id']}: judge {r['judge_improvement']:+.2f}, ROUGE-L {r['rouge_improvement']:+.3f} | {r['question'][:70]}")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
