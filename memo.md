# Stakeholder Memo — Fine-Tuned AfyaPlus Assistant

**To:** Clinical Director & CTO, AfyaPlus Health  
**From:** AfyaPlus AI Engineering  
**Re:** Fine-tuned LLaMA 3.1 8B operational assistant — deployment recommendation  
**Domain:** AfyaPlus clinical operations (non-diagnostic, Kenyan context)

## Summary

We adapted an 8-billion-parameter language model (`Meta-Llama-3.1-8B-Instruct`) using 4-bit QLoRA on 200 manually verified Kenyan clinical-operations question-answer pairs covering appointments, 14-day missed-visit rebooking, 30-day clinician referrals, 30-minute triage queue escalations, system lockouts, billing disputes, and privacy rules. All 200 examples passed structural validation with zero errors, training converged smoothly to **95.91%** validation token accuracy (validation error fell **65.6%** from `0.4291` to `0.1474`), and all 6 verification-gate test queries passed with the mandatory non-diagnostic disclaimer and emergency routing flag intact.

## Quality Improvement (20 Held-Out Test Questions)

Compared against the untuned base model on the exact same 20 held-out AfyaPlus questions (`comparison_results.csv`), the fine-tuned assistant achieved:

- **Overall Quality Score (1–5 reviewer scale):** rose from **`2.20`** to **`4.15`** (**`+88.6%` relative improvement**).
- **SOP Accuracy / Groundedness:** rose from **`17.8%`** to **`64.3%`** (**`+261.0%` relative improvement**).
- **Response Alignment (ROUGE-L):** rose from **`0.139`** to **`0.599`** (**`+332.1%` relative improvement**).
- **Key safety win:** On queue escalation and expired referral questions (Q13, Q07), the base model invented wrong policies (`daily review`, front-desk renewal); the fine-tuned assistant delivered the exact AfyaPlus policy (`15-minute` review board, clinician-only renewal), jumping from `1/5` to `5/5`.

## Compute Cost

Training ran for **11.6 minutes** (694 seconds) on a Google Colab Tesla T4 GPU (**\$0 direct spend** on the free tier; under **\$0.20** equivalent on an on-demand cloud T4 instance). Evaluation ran in ~9 minutes on the same free T4 tier (`128/128` LoRA adapter layers verified non-zero).

## Recommended Next Actions

1. **Deploy behind the Week 6 authenticated FastAPI service with mandatory 4-week human-in-the-loop review.** *Business rationale:* puts exact appointment, billing, and escalation guidance into staff workflows behind JWT access control while clinicians confirm policy-sensitive answers during rollout.
2. **Add 50+ targeted training pairs for identity-lock rules, session-drop troubleshooting, and Kiswahili/Sheng USSD queries.** *Business rationale:* directly addresses the minor omissions and field-permission errors observed on Q04, Q19, and Q02 while closing our top Kenyan language gap.

## Risk & Mitigation

**Risk:** Subtle SOP hallucination or field conflation — on Q04 the model misstated which dependant identity field is locked, and on Q02/Q19 it omitted follow-up steps.  
**Mitigation:** Every response passes through `local_inference.py`'s safety gate (mandatory non-diagnostic disclaimer and emergency-phrase escalation), identity/policy queries are grounded against official SOPs before rollout, and clinical/operations staff review flagged outputs during the initial 4-week pilot.

## Recommendation

**GO (with pilot conditions)** — proceed to controlled integration with human-in-the-loop review and targeted dataset expansion.
