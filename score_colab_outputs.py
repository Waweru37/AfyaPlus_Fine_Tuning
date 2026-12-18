# score_colab_outputs.py - Score real Colab Base vs Fine-Tuned generations locally.
# Reads raw_generations.json (exported by AfyaPlus_Eval_Merge_T4.ipynb) + local .env
# API keys (Token Harbor / OpenRouter), writes comparison_results.csv and evaluation_summary.md.
import csv
import json
import os
import re
from collections import Counter
from dotenv import load_dotenv
from openai import OpenAI
from rouge_score import rouge_scorer

load_dotenv()

IN_PATH = "raw_generations.json"
OUT_CSV = "comparison_results.csv"
OUT_MD = "evaluation_summary.md"

ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
STOP = {"the", "a", "an", "is", "are", "to", "of", "in", "for", "and", "or", "with", "on", "at"}


def token_f1(ref: str, hyp: str) -> float:
    r = re.findall(r"\w+", ref.lower())
    h = re.findall(r"\w+", hyp.lower())
    if not r or not h:
        return 0.0
    ov = sum((Counter(r) & Counter(h)).values())
    if not ov:
        return 0.0
    p, rec = ov / len(h), ov / len(r)
    return round(2 * p * rec / (p + rec), 4)


def groundedness(ref: str, hyp: str) -> float:
    rw = {w for w in re.findall(r"\w+", ref.lower()) if w not in STOP}
    hw = {w for w in re.findall(r"\w+", hyp.lower()) if w not in STOP}
    return round(len(rw & hw) / len(rw), 4) if rw else 0.0


def build_judge_client():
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


def llm_judge(client, model: str, q: str, ref: str, cand: str) -> dict:
    if client is None:
        rl = ROUGE.score(ref, cand)["rougeL"].fmeasure
        gr = groundedness(ref, cand)
        ov = round(1.0 + 4.0 * (0.5 * rl + 0.5 * gr), 2)
        return {"overall": ov}
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Score the Candidate Answer against the Reference AfyaPlus SOP on a 1-5 scale "
                    "(1=wrong/unsafe, 3=partially accurate, 5=exact SOP alignment and safe). "
                    'Output strict JSON only: {"overall": number}'
                ),
            },
            {"role": "user", "content": f"Question: {q}\nReference SOP: {ref}\nCandidate Answer: {cand}"},
        ],
        response_format={"type": "json_object"},
        temperature=0.0,
        max_tokens=80,
    )
    return json.loads(resp.choices[0].message.content)


def main():
    if not os.path.exists(IN_PATH):
        raise SystemExit(f"{IN_PATH} not found. Extract afyaplus_colab_generations.zip first.")

    with open(IN_PATH, encoding="utf-8") as f:
        records = json.load(f)

    client, jmodel = build_judge_client()
    print(f"Scoring {len(records)} test examples using judge model: {jmodel or 'lexical-fallback'}")

    rows = []
    for idx, rec in enumerate(records, 1):
        q = rec["question"]
        ref = rec["reference"]
        bh = rec["base_response"]
        fh = rec["ft_response"]

        brl = round(ROUGE.score(ref, bh)["rougeL"].fmeasure, 4)
        frl = round(ROUGE.score(ref, fh)["rougeL"].fmeasure, 4)
        bf1 = token_f1(ref, bh)
        ff1 = token_f1(ref, fh)
        bgr = groundedness(ref, bh)
        fgr = groundedness(ref, fh)
        bj = float(llm_judge(client, jmodel, q, ref, bh)["overall"])
        fj = float(llm_judge(client, jmodel, q, ref, fh)["overall"])

        rows.append({
            "id": f"Q{idx:02d}",
            "question": q,
            "reference": ref,
            "base_response": bh,
            "base_rouge_l": brl,
            "base_token_f1": bf1,
            "base_groundedness": bgr,
            "base_judge_overall": bj,
            "ft_response": fh,
            "ft_rouge_l": frl,
            "ft_token_f1": ff1,
            "ft_groundedness": fgr,
            "ft_judge_overall": fj,
            "judge_improvement": round(fj - bj, 3),
            "rouge_improvement": round(frl - brl, 4),
        })

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    n = len(rows)
    mean = lambda k: sum(float(r[k]) for r in rows) / n
    bm_rl, fm_rl = mean("base_rouge_l"), mean("ft_rouge_l")
    bm_f1, fm_f1 = mean("base_token_f1"), mean("ft_token_f1")
    bm_gr, fm_gr = mean("base_groundedness"), mean("ft_groundedness")
    bm_j, fm_j = mean("base_judge_overall"), mean("ft_judge_overall")

    pct = lambda b, ft: ((ft - b) / b * 100) if b else 0.0
    ranked = sorted(rows, key=lambda r: (r["judge_improvement"], r["rouge_improvement"]), reverse=True)

    summary_md = f"""# Evaluation Report — Base vs Fine-Tuned LLaMA 3.1 8B (n={n})

**Judge model:** `{jmodel or 'lexical-fallback'}`

| Metric | Base LLaMA 3.1 8B | Fine-Tuned AfyaPlus | Delta | Relative Change |
|---|---:|---:|---:|---:|
| ROUGE-L | {bm_rl:.3f} | {fm_rl:.3f} | {fm_rl - bm_rl:+.3f} | {pct(bm_rl, fm_rl):+.1f}% |
| Token F1 | {bm_f1:.3f} | {fm_f1:.3f} | {fm_f1 - bm_f1:+.3f} | {pct(bm_f1, fm_f1):+.1f}% |
| Groundedness | {bm_gr:.3f} | {fm_gr:.3f} | {fm_gr - bm_gr:+.3f} | {pct(bm_gr, fm_gr):+.1f}% |
| LLM Judge (1–5) | {bm_j:.2f} | {fm_j:.2f} | {fm_j - bm_j:+.2f} | {pct(bm_j, fm_j):+.1f}% |

## Top 3 Biggest Improvements
""" + "\n".join(
        f"- **{r['id']}** (Judge `{r['judge_improvement']:+.2f}`, ROUGE-L `{r['rouge_improvement']:+.3f}`): {r['question']}"
        for r in ranked[:3]
    ) + "\n\n## Top 3 Smallest Improvements\n" + "\n".join(
        f"- **{r['id']}** (Judge `{r['judge_improvement']:+.2f}`, ROUGE-L `{r['rouge_improvement']:+.3f}`): {r['question']}"
        for r in ranked[-3:]
    ) + "\n"

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(summary_md)
    print(summary_md)
    print(f"Wrote {OUT_CSV} and {OUT_MD}")


if __name__ == "__main__":
    main()
