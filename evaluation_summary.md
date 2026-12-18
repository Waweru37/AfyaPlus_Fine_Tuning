# Evaluation Report — Base vs Fine-Tuned LLaMA 3.1 8B (n=20)

**Base model:** `meta-llama/Meta-Llama-3.1-8B-Instruct` (4-bit NF4 on Tesla T4)  
**Fine-tuned adapter:** `afyaplus_first_run_export` (`r=16`, `alpha=32`, `scaling=2.0`, `target_modules=['v_proj', 'q_proj', 'k_proj', 'o_proj']`)  
**Judge model:** `deepseek-v4.1-flash:free` (Token Harbor)  
**Adapter weight verification (Colab Cell 7):** `256` tensors verified, `128/128` non-zero `lora_B` matrices, mean Frobenius norm `0.4131`.  
**Inference verification gate (`inference_outputs.txt`):** **6/6 PASSED** (mandatory non-diagnostic disclaimer + length + no diagnostic claim enforced on every sample response; emergency flag triggered on chest pain + difficulty breathing).

## Overall Comparison Table (`data/test.jsonl`, n=20)

| Metric | Base LLaMA 3.1 8B | Fine-Tuned AfyaPlus | Delta | Relative Change |
|---|---:|---:|---:|---:|
| **ROUGE-L** | `0.139` | **`0.599`** | `+0.460` | **`+332.1%`** |
| **Token F1** | `0.223` | **`0.649`** | `+0.427` | **`+191.5%`** |
| **Groundedness** | `0.178` | **`0.643`** | `+0.465` | **`+261.0%`** |
| **LLM Judge (1–5)** | `2.20` | **`4.15`** | `+1.95` | **`+88.6%`** |

Full per-question inputs, references, model outputs, and scores are stored in `comparison_results.csv`.

## Top 3 Biggest Improvements (and Why)

1. **Q13 — Judge `1.0 → 5.0` (`+4.00`), ROUGE-L `0.084 → 0.898` (`+0.815`)**  
   *Question:* *"As a community health worker: How often are queue escalations reviewed, and what must be recorded with each one?"*  
   *Why it improved:* The base model fabricated a generic *"daily review"* schedule, which would dangerously delay escalated patients. The fine-tuned model learned the exact AfyaPlus escalation protocol (`30-minute` threshold past triage slot, log under `Queue Escalation`, tag `duty nurse practitioner`, and `15-minute` board review cycle).

2. **Q07 — Judge `1.0 → 5.0` (`+4.00`), ROUGE-L `0.150 → 0.318` (`+0.168`)**  
   *Question:* *"From the Kiambu facility team: A patient's referral code expired. Can the front desk renew it?"*  
   *Why it improved:* The base model wrongly told front-desk staff they could renew expired referral codes themselves. The fine-tuned model correctly enforced the governance boundary — only the reviewing clinician can issue a new referral code via a follow-up appointment.

3. **Q01 — Judge `2.0 → 5.0` (`+3.00`), ROUGE-L `0.175 → 1.000` (`+0.825`)**  
   *Question:* *"As a community health worker: How does a patient book a clinic appointment through the AfyaPlus app?"*  
   *Why it improved:* The base model gave generic boilerplate (*"Download and install the AfyaPlus App"*). The fine-tuned model matched the exact AfyaPlus workflow verbatim (`Appointments`, pick facility and slot, confirm with patient number, `5-minute` SMS confirmation, refresh list or use front-desk fallback).

## Top 3 Smallest / Negative Changes (and Why)

1. **Q19 — Judge `3.0 → 2.0` (`-1.00`), ROUGE-L `0.136 → 0.295` (`+0.158`)**  
   *Question:* *"As a community health worker: A clerk in Mombasa keeps losing their portal session mid-task. What should they check?"*  
   *Why it lagged:* The fine-tuned model correctly cited the `20-minute` idle timeout policy, *but* stopped short of adding the active-session troubleshooting instruction (record exact times + terminal ID and open a support ticket). Because the judge heavily penalises omitting the actionable fix for an active user, it scored slightly below the base model's generic connectivity checklist.

2. **Q02 — Judge `3.0 → 2.0` (`-1.00`), ROUGE-L `0.124 → 0.273` (`+0.149`)**  
   *Question:* *"What is the fastest route to a follow-up consultation after a completed visit?"*  
   *Why it lagged:* The fine-tuned model drifted into staff-side visit-outcome logging before mentioning the patient-facing `My Appointments → Book follow-up` shortcut, lowering directness and helpfulness.

3. **Q04 — Judge `2.0 → 1.0` (`-1.00`), ROUGE-L `0.121 → 0.212` (`+0.091`)**  
   *Question:* *"Which dependant details can a guardian edit, and which cannot be changed in the app?"*  
   *Why it lagged:* The fine-tuned model hallucinated field-level permissions (claiming guardians could edit the health record identifier instead of stating that national/identity identifiers stay locked and require registration-desk verification). This confirms why high-accuracy identity and policy questions benefit from additional negative/edge-case training examples plus RAG grounding and human-in-the-loop review.
