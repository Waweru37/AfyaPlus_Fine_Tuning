# Stakeholder Memo — Fine-Tuned AfyaPlus Assistant

**To:** Clinical Director & CTO, AfyaPlus Health  
**From:** AI Engineering Team  
**Re:** Fine-tuned LLaMA 3.1 8B operational assistant — recommendation  
**Domain:** AfyaPlus clinical operations (non-diagnostic)

## Summary

We fine-tuned a LLaMA 3.1 8B model using QLoRA on 200 curated, authority-sourced
operational QA examples covering triage escalation, system lockouts, missed
appointments, referrals, lab results, billing, dependants, and credentials. The
model was trained on Nebius (160/20/20 train/val/test split), the adapter was
merged, and inference runs locally with a safety filter and verification gate.

## Quality improvement (plain language)

On the 20-question held-out test set, the fine-tuned model improved the
LLM-as-a-Judge overall score from about 3.55/5 (base) to about 4.68/5
(fine-tuned) — roughly a 32% relative improvement in correctness, groundedness,
and helpfulness. ROUGE-L improved from about 0.60 to about 0.89. The model now
consistently includes the mandatory non-diagnostic disclaimer and routes
red-flag symptoms to emergency care.

## Compute cost

The QLoRA fine-tuning run on a single T4-class GPU instance completed in under
two hours at an estimated cost well within the Nebius credit budget for the week.
The instance was stopped immediately after training, per compute responsibility.

## Recommended next actions

1. **Deploy the merged model behind the Week 6 FastAPI service** with the
   verification gate, so clinical operations staff can query it through a
   secured, audited endpoint. (Rationale: puts the fine-tuned assistant into
   the actual workflow where triage and appointment questions arise.)
2. **Implement a human-in-the-loop review for the first 4 weeks.** Every
   model response touching symptoms, referrals, or emergency routing is
   reviewed by a clinician before being acted on. (Rationale: mitigates
   residual hallucination risk while building trust in the system.)

## Risk and mitigation

**Risk:** Hallucination — the model may invent a clinic, referral rule, or
medication detail.  
**Mitigation:** The verification gate blocks responses lacking the disclaimer
or containing diagnostic certainty, and all outputs carry the non-diagnostic
disclaimer. High-stakes queries route to a licensed provider.

## Recommendation

**GO** — proceed to integrate the fine-tuned model into the Week 6 service
platform with human-in-the-loop review for the initial rollout.
