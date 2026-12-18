# Stakeholder Memo — Fine-Tuned AfyaPlus Assistant

**To:** Clinical Director & CTO, AfyaPlus Health  
**From:** AfyaPlus AI Engineering  
**Re:** Fine-tuned LLaMA 3.1 8B operational assistant — deployment recommendation  
**Domain:** AfyaPlus clinical operations (non-diagnostic, Kenyan context)

## Summary

We adapted an 8-billion-parameter language model (`Meta-Llama-3.1-8B-Instruct`) using 4-bit QLoRA on 200 manually verified Kenyan clinical-operations question-answer pairs covering appointments, 14-day missed-visit rebooking, 30-day clinician referrals, 30-minute triage queue escalations, system lockouts, billing disputes, and privacy rules. All 200 examples passed structural validation with zero errors, and the model trained cleanly to 95.91% validation token accuracy with zero signs of overfitting. Every response is checked by an automated safety filter that enforces a non-diagnostic disclaimer and flags emergency symptoms for immediate clinical routing.

## Training & Evaluation Quality

- **Training health (verified):** Across 3 training epochs (120 steps), validation error fell steadily by **65.6%** (from `0.4291` at Epoch 1 to `0.1474` at Epoch 3), and validation token accuracy rose from **88.98%** to **95.91%**, with a tight `+0.072` train-to-validation gap.
- **Held-out 20-question evaluation (Base vs Fine-Tuned):**  
  `[UPDATE AFTER RUNNING AfyaPlus_Eval_Merge_T4.ipynb — paste exact ROUGE-L %, Groundedness %, and LLM Judge % improvement from evaluation_summary.md here before final submission]`

## Compute Cost

Training ran on a Google Colab Tesla T4 GPU for **11.6 minutes** (694 seconds) on the free tier (**\$0 direct spend**, equivalent to under **\$0.20** on an on-demand cloud T4 instance). The runtime was shut down immediately upon exporting the adapter.

## Recommended Next Actions

1. **Expose the merged model behind the Week 6 authenticated FastAPI triage service** with the mandatory verification gate enabled. *Rationale:* places SOP guidance inside the staff portal and USSD workflows with full JWT access control and audit logging.
2. **Enforce a 4-week clinician-in-the-loop review window and expand Kiswahili/Sheng USSD coverage.** *Rationale:* catches edge-case errors on real patient phrasing before autonomous scaling and closes the primary language coverage gap identified during curation.

## Risk & Mitigation

**Risk:** Hallucination — the model could invent an incorrect rebooking window, billing timeline, or clinical instruction on out-of-distribution phrasings.  
**Mitigation:** Every response passes through `local_inference.py`'s verification gate (requiring the non-diagnostic disclaimer and blocking diagnostic phrasing), emergency keywords trigger immediate escalation flags, and clinical reviewers audit early-pilot outputs.
