# AfyaPlus Clinical Operations Fine-Tuned Assistant

## Overview

A domain-adapted `meta-llama/Meta-Llama-3.1-8B-Instruct` assistant fine-tuned with 4-bit QLoRA (`r=16`, `alpha=32`, 3 epochs, 120 steps) on 200 manually verified Kenyan clinical-operations QA pairs (`160` train / `20` validation / `20` test). The assistant provides strictly non-diagnostic administrative, triage-escalation, referral, appointment, and billing-SOP guidance while deferring all medical diagnoses to licensed AfyaPlus clinicians.

## Project Structure

- `data/`: `operational_data.json` (200 raw records) plus `train.jsonl` (160), `val.jsonl` (20), and `test.jsonl` (20).
- `data_prep.py`: Formats records into the LLaMA instruction-tuning chat template, validates structure/tokens, and creates the 80/10/10 splits.
- `validate_dataset.py`: Standalone dataset validator (`validation_report.txt`: 200/200 valid, 0 errors, 0 warnings).
- `curation_note.md`: 300-word sourcing, safety criteria, and coverage-gap documentation.
- `fine_tune.py`: QLoRA training script with documented and justified hyperparameters.
- `AfyaPlus_FineTuning_T4.ipynb`: Completed Google Colab T4 training notebook.
- `trainer_state.json`: Real training telemetry from the completed 3-epoch Colab T4 run (`train_loss`: 2.8842 → 0.0755; `eval_loss`: 0.4291 → 0.1474; `eval_mean_token_accuracy`: 88.98% → 95.91%).
- `monitor_training_loss.py` & `loss_curve.svg`: Loss curve plot and healthy-convergence diagnosis.
- `afyaplus-llama-adapter/`: Trained LoRA `adapter_config.json` and `trainer_state.json` (raw `.safetensors` weights are exported on Google Drive and ignored in git due to file size).
- `merge_model.py`: Merges the LoRA adapter into the base model (`afyaplus-llama-merged/`).
- `local_inference.py`: Local inference pipeline with emergency-phrase flagging, mandatory non-diagnostic disclaimer, and verification gate.
- `evaluate_models.py`: Evaluates Base vs Fine-Tuned LLaMA 3.1 8B across all 20 `data/test.jsonl` examples (ROUGE-L, Token F1, Groundedness, LLM Judge via Token Harbor `deepseek-v4.1-flash:free` / OpenRouter `nvidia/nemotron-3-ultra-550b-a55b:free`).
- `AfyaPlus_Eval_Merge_T4.ipynb`: 5–10 minute Colab T4 notebook that loads your existing Drive adapter, runs merge + 6 inference checks + 20-question evaluation, and exports `comparison_results.csv` and `inference_outputs.txt`.
- `memo.md`: One-page stakeholder recommendation memo.

## Training Loss Diagnosis (Completed Run)

- **Runtime:** 693.96s (11.6 minutes) on Tesla T4 GPU (Google Colab Free Tier, \$0 compute cost; ~\$0.20 equivalent on Nebius).
- **Progression:**
  - Training loss fell smoothly from `2.8842` (step 5) to `0.4633` (epoch 1), `0.1662` (epoch 2), and `0.0755` (step 120 / epoch 3).
  - Validation loss fell monotonically across all 3 epochs: `0.4291` (step 40, acc 88.98%) → `0.1799` (step 80, acc 94.92%) → `0.1474` (step 120, acc 95.91%).
  - Generalisation gap (`eval_loss - train_loss`): `+0.0720` (well below the `0.30` overfitting caution threshold).
- **Diagnosis:** **Healthy convergence** — no re-training required.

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
4. **Merge, run 6-query inference, and run 20-question evaluation on T4 GPU:**
   Open `AfyaPlus_Eval_Merge_T4.ipynb` in Google Colab (T4 runtime) using your existing trained adapter, download `afyaplus_eval_outputs.zip`, and extract `comparison_results.csv`, `evaluation_summary.md`, and `inference_outputs.txt` into this folder (or run `python merge_model.py`, `python local_inference.py`, `python evaluate_models.py` on a GPU VM).

## Disclaimer

This model provides non-diagnostic operational guidance only. It does not diagnose medical conditions, interpret clinical test results, or prescribe medication. Always defer clinical judgement to a licensed AfyaPlus healthcare provider.
