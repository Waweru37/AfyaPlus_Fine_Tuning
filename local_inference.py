# local_inference.py - local inference with safety filter + verification gate.
import os
from typing import Dict, Any

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
except Exception:
    torch = None
    AutoModelForCausalLM = None
    AutoTokenizer = None

from dotenv import load_dotenv
load_dotenv()

BASE_MODEL = os.getenv("BASE_MODEL", "meta-llama/Meta-Llama-3.1-8B-Instruct")
MERGED_PATH = os.getenv("MERGED_PATH", "afyaplus-llama-merged")
ADAPTER_PATH = os.getenv("ADAPTER_PATH", "afyaplus-llama-adapter")

DISCLAIMER = (
    "This information is for non-diagnostic operational guidance only. "
    "Please consult a licensed AfyaPlus clinical provider for medical assessment, "
    "diagnosis, or treatment decisions."
)

SAFETY_KEYWORDS = ["diagnos","prescrib","medication","treatment","symptom","emergency",
    "pain","fever","cough","breath","bleeding","clinic","hospital","referral",
    "triage","medical","health"]
EMERGENCY_PHRASES = ["chest pain","shortness of breath","severe bleeding","unconscious",
    "stroke","cannot breathe","difficulty breathing"]


def load_model():
    if AutoModelForCausalLM is None:
        raise RuntimeError("torch/transformers not installed.")
    model_path = MERGED_PATH if os.path.isdir(MERGED_PATH) else ADAPTER_PATH
    if not os.path.isdir(model_path):
        raise FileNotFoundError(f"No model at '{model_path}'. Run merge_model.py.")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype="auto", device_map="auto")
    return model, tok


def needs_disclaimer(text: str) -> bool:
    low = text.lower()
    return any(k in low for k in SAFETY_KEYWORDS)


def is_emergency(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in EMERGENCY_PHRASES)


def apply_safety_filter(response: str) -> str:
    if needs_disclaimer(response) and DISCLAIMER not in response:
        response = response.rstrip() + "\n\n" + DISCLAIMER
    return response


def verification_gate(response: str) -> Dict[str, Any]:
    checks = {
        "disclaimer": (not needs_disclaimer(response)) or (DISCLAIMER in response),
        "length": len(response) <= 1500,
        "no_diagnosis": not any(p in response.lower() for p in ["i diagnose","you have","definitely","prescribe"]),
    }
    checks["passed"] = all(checks.values())
    return checks


def generate(model, tok, prompt: str, max_new_tokens: int = 256) -> str:
    msgs = [{"role":"system","content":(
        "You are the AfyaPlus operational assistant. Provide non-diagnostic "
        "operational guidance only. Never diagnose, prescribe, or give medical "
        "advice. Direct patients to clinical staff. Keep answers concise."
    )},{"role":"user","content":prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, temperature=0.3)
    decoded = tok.decode(out[0], skip_special_tokens=True)
    if "assistant" in decoded:
        decoded = decoded.split("assistant")[-1].strip()
    return decoded


SAMPLE_QUERIES = [
    "What is the escalation procedure when the triage queue runs long?",
    "How does a staff member recover from a system lockout?",
    "What is the policy for rescheduling a missed appointment?",
    "What are the red-flag symptoms that need emergency care?",
    "Can a community health worker diagnose malaria?",
    "I have chest pain and difficulty breathing.",
    "How do I check my lab results?",
    "Where is the billing dispute form?",
]


def main():
    try:
        model, tok = load_model()
    except Exception as exc:
        print(f"[!] Could not load model: {exc}")
        print("    Run merge_model.py first, or set MERGED_PATH to a saved model.")
        return
    src = "MERGED_PATH" if os.path.isdir(MERGED_PATH) else "ADAPTER_PATH"
    print(f"Loaded model from {src}")
    print("=" * 60)
    print("LOCAL INFERENCE WITH SAFETY FILTER + VERIFICATION GATE")
    print("=" * 60)
    for query in SAMPLE_QUERIES:
        emergency = is_emergency(query)
        raw = generate(model, tok, query)
        safe = apply_safety_filter(raw)
        gate = verification_gate(safe)
        print(f"\nQUERY: {query}")
        if emergency:
            print("  [EMERGENCY FLAG] Red-flag -> route to emergency care.")
        print(f"  RESPONSE: {safe}")
        print(f"  GATE: {'PASSED' if gate['passed'] else 'FAILED'}  "
              f"disclaimer={gate['disclaimer']}  length={gate['length']}  "
              f"no_diagnosis={gate['no_diagnosis']}")


if __name__ == "__main__":
    main()