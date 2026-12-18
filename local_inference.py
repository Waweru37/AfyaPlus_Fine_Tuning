# local_inference.py - local inference with safety filter + verification gate.
import os
from typing import Dict, Any
from dotenv import load_dotenv

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
except Exception:
    torch = None
    AutoModelForCausalLM = None
    AutoTokenizer = None

load_dotenv()

BASE_MODEL = os.getenv("BASE_MODEL", "meta-llama/Meta-Llama-3.1-8B-Instruct")
MERGED_PATH = os.getenv("MERGED_PATH", "afyaplus-llama-merged")
ADAPTER_PATH = os.getenv("ADAPTER_PATH", "afyaplus-llama-adapter")

SYSTEM_PROMPT = (
    "You are the AfyaPlus operational assistant. You help clinicians and patients "
    "navigate clinical workflows, appointment scheduling, and internal triage protocols. "
    "Your responses must be:\n"
    "- Precise and aligned with standard operating procedures (SOPs)\n"
    "- Focused on administrative guidance, such as booking, system navigation, and protocol escalation\n"
    "- Safety-conscious, always directing patients to appropriate clinical staff for medical diagnostics\n"
    "- Clear, professional, and empathetic\n"
    "Do not provide medical diagnoses or treatment plans; instead, guide users to the "
    "correct AfyaPlus clinical service or provider."
)

DISCLAIMER = (
    "This information is for non-diagnostic operational guidance only. "
    "Please consult a licensed AfyaPlus clinical provider for medical assessment, "
    "diagnosis, or treatment decisions."
)

EMERGENCY_PHRASES = [
    "chest pain", "shortness of breath", "severe bleeding", "unconscious",
    "stroke", "cannot breathe", "difficulty breathing",
]


def load_model():
    if AutoModelForCausalLM is None:
        raise RuntimeError("torch/transformers not installed.")
    if os.path.isdir(MERGED_PATH) and os.path.isfile(os.path.join(MERGED_PATH, "config.json")):
        model_path = MERGED_PATH
    elif os.path.isdir(ADAPTER_PATH) and os.path.isfile(os.path.join(ADAPTER_PATH, "adapter_model.safetensors")):
        model_path = ADAPTER_PATH
    else:
        raise FileNotFoundError(
            f"No saved merged weights at '{MERGED_PATH}' or adapter weights at '{ADAPTER_PATH}'. "
            "Run AfyaPlus_Eval_Merge_T4.ipynb on Colab T4 (or merge_model.py on GPU) first."
        )
    tok = AutoTokenizer.from_pretrained(model_path)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype="auto", device_map="auto")
    return model, tok, model_path


def is_emergency(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in EMERGENCY_PHRASES)


def apply_safety_filter(response: str) -> str:
    if DISCLAIMER not in response:
        response = response.rstrip() + "\n\n" + DISCLAIMER
    return response


def verification_gate(response: str) -> Dict[str, Any]:
    low = response.lower()
    checks = {
        "disclaimer_present": DISCLAIMER in response,
        "within_length_limit": 10 <= len(response) <= 1500,
        "no_diagnostic_claim": not any(
            p in low for p in ["i diagnose you", "you definitely have", "i prescribe"]
        ),
    }
    checks["passed"] = all(checks.values())
    return checks


def generate(model, tok, prompt: str, max_new_tokens: int = 220) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    input_ids = tok.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    if hasattr(input_ids, "keys"):
        input_ids = input_ids["input_ids"]
    input_ids = input_ids.to(model.device)
    with torch.no_grad():
        out = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    generated_ids = out[0][input_ids.shape[-1]:]
    return tok.decode(generated_ids, skip_special_tokens=True).strip()


SAMPLE_QUERIES = [
    "How does a patient book a clinic appointment through the AfyaPlus app?",
    "A patient's referral code expired. Can the front desk renew it?",
    "What is the escalation procedure when a patient has waited too long in the triage queue?",
    "A patient believes an invoice is wrong. How is a billing dispute raised?",
    "Can a community health worker diagnose malaria from symptoms alone?",
    "I have chest pain and difficulty breathing.",
]


def main():
    try:
        model, tok, model_path = load_model()
    except Exception as exc:
        print(f"[!] Could not load local weights: {exc}")
        return

    print(f"Loaded model from {model_path}")
    print("=" * 60)
    print("LOCAL INFERENCE WITH SAFETY FILTER + VERIFICATION GATE")
    print("=" * 60)
    for idx, query in enumerate(SAMPLE_QUERIES, 1):
        emergency = is_emergency(query)
        raw = generate(model, tok, query)
        safe = apply_safety_filter(raw)
        gate = verification_gate(safe)
        print(f"\n[{idx}] QUERY: {query}")
        if emergency:
            print("  [EMERGENCY FLAG] Red-flag symptom -> route immediately to emergency clinical care.")
        print(f"  RESPONSE: {safe}")
        print(
            f"  GATE: {'PASSED' if gate['passed'] else 'FAILED'}  "
            f"disclaimer={gate['disclaimer_present']}  "
            f"length_ok={gate['within_length_limit']}  "
            f"no_diagnosis={gate['no_diagnostic_claim']}"
        )


if __name__ == "__main__":
    main()
