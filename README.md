# AfyaPlus Clinical Operations Fine-Tuned Assistant

## Overview

A domain-adapted `meta-llama/Meta-Llama-3.1-8B-Instruct` assistant fine-tuned with 4-bit QLoRA (`r=16`, `alpha=32`, 3 epochs, 120 steps) on 200 manually verified Kenyan clinical-operations QA pairs (`160` train / `20` validation / `20` test). The assistant provides strictly non-diagnostic administrative, triage-escalation, referral, appointment, and billing-SOP guidance while deferring all medical diagnoses to licensed AfyaPlus clinicians.

## Project Structure

- `data/`: `operational_data.json` (200 raw records) plus `train.jsonl` (160), `val.jsonl` (20), and `test.jsonl` (20).
- `data_prep.py`: Formats records into the LLaMA instruction-tuning chat template, validates structure/tokens, and creates the 80/10/10 splits.
- `validate_dataset.py` & `validation_report.txt`: Dataset validation confirming **200/200 valid, 0 errors, 0 warnings** (257–324 tokens).
- `curation_note.md`: 300-word sourcing, safety criteria, and coverage-gap documentation.
- `fine_tune.py`: QLoRA training script with documented and justified hyperparameters.
- `AfyaPlus_FineTuning_T4.ipynb`: Completed Google Colab T4 training notebook.
- `trainer_state.json`, `monitor_training_loss.py` & `loss_curve.svg`: Real training telemetry and loss-curve diagnosis (`train_loss`: `2.8842 → 0.0755`; `eval_loss`: `0.4291 → 0.1474`; `eval_mean_token_accuracy`: `88.98% → 95.91%`, healthy convergence).
- `afyaplus-llama-adapter/`: Trained LoRA `adapter_config.json` and `trainer_state.json` (raw `.safetensors` weights verified on Google Drive: `256` tensors, `128/128` non-zero `lora_B` matrices, mean norm `0.4131`).
- `merge_model.py`: Merges the LoRA adapter into the base model (`afyaplus-llama-merged/` on 24+ GB RAM hosts).
- `local_inference.py` & `inference_outputs.txt`: Local inference with emergency-phrase flagging, mandatory non-diagnostic disclaimer, and verification gate (**6/6 PASSED**).
- `evaluate_models.py`, `score_colab_outputs.py`, & `AfyaPlus_Eval_Merge_T4.ipynb`: Base vs Fine-Tuned evaluation across all 20 held-out `data/test.jsonl` examples.
- `comparison_results.csv` & `evaluation_summary.md`: Full 20-row evaluation metrics, comparison table (`ROUGE-L 0.139 → 0.599`, `Groundedness 0.178 → 0.643`, `LLM Judge 2.20 → 4.15`), and Top-3 / Bottom-3 analysis.
- `memo.md`: One-page stakeholder recommendation memo.

## Key Evaluation Results (`n=20` Held-Out Test Set)

| Metric | Base LLaMA 3.1 8B | Fine-Tuned AfyaPlus | Relative Change |
|---|---:|---:|---:|
| **ROUGE-L** | `0.139` | **`0.599`** | **`+332.1%`** |
| **Token F1** | `0.223` | **`0.649`** | **`+191.5%`** |
| **Groundedness** | `0.178` | **`0.643`** | **`+261.0%`** |
| **LLM Judge (1–5)** | `2.20` | **`4.15`** | **`+88.6%`** |

## How to Reproduce

1. **Environment setup:**
   ```bash
   pip install -r requirements.txt
   copy .env.example .env   # Add HF_TOKEN and TOKENHARBOR_API_KEY / OPENROUTER_API_KEY
   ```
2. **Validate dataset splits:**
   ```bash
   python data_prep.py
   python validate_dataset.py
   ```
3. **Inspect training curves & diagnosis (offline):**
   ```bash
   python monitor_training_loss.py
   ```
4. **Run evaluation on T4 GPU & score locally:**
   Run `AfyaPlus_Eval_Merge_T4.ipynb` on Google Colab (T4 GPU), extract `afyaplus_colab_generations.zip` here, then run `python score_colab_outputs.py` (or run `python merge_model.py`, `python local_inference.py`, and `python evaluate_models.py` on a 24+ GB RAM GPU host).

## Disclaimer

This model provides non-diagnostic operational guidance only. It does not diagnose medical conditions, interpret clinical test results, or prescribe medication. Always defer clinical judgement to a licensed AfyaPlus healthcare provider.
