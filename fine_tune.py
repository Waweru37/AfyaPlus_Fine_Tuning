# fine_tune.py - QLoRA fine-tuning of Meta-Llama-3.1-8B-Instruct on T4 GPU.
# Matches the executed Google Colab T4 run recorded in trainer_state.json
# (3 epochs, 120 steps, ~11.6 min runtime, final eval_loss=0.1474).
import os
import torch
from dotenv import load_dotenv
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from huggingface_hub import login

load_dotenv()

# ----------------------------- CONFIGURATION -----------------------------
HF_TOKEN = os.getenv("HF_TOKEN")
BASE_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"
OUTPUT_DIR = "afyaplus-llama-adapter"
DATA_DIR = "./data"

# LoRA configuration (justified for 8B instruction tuning on 16GB T4 VRAM)
LORA_R = 16            # Rank 16 balances domain adaptation capacity vs memory/overfitting on 160 train rows.
LORA_ALPHA = 32        # Standard 2*r scaling factor for stable adapter gradient magnitude.
LORA_DROPOUT = 0.05    # Light regularisation to prevent memorising small-dataset phrasing.
TARGET_MODULES = ["q_proj", "v_proj", "k_proj", "o_proj"]  # Attention projections give strong adaptation with low VRAM.

# Training configuration (exact hyperparameters from completed Colab T4 run)
LEARNING_RATE = 2e-4   # Standard QLoRA learning rate with cosine decay.
BATCH_SIZE = 1         # Per-device batch=1 keeps activation memory safe inside 15GB Tesla T4 VRAM.
GRAD_ACCUM = 4         # Effective batch size = 1 * 4 = 4 -> 40 steps/epoch (120 steps over 3 epochs).
NUM_EPOCHS = 3         # 3 epochs achieves convergence (eval_loss 0.429 -> 0.147) without overfitting.
MAX_SEQ_LEN = 512      # Dataset examples are 131-204 tokens; 512 avoids truncation and saves VRAM.

if not HF_TOKEN:
    raise SystemExit("Set HF_TOKEN in your .env or Colab Secrets first.")
login(token=HF_TOKEN)

# ------------------- 4-BIT QUANTISATION CONFIG (QLoRA) -------------------
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",             # NormalFloat4 preserves weight distribution for 4-bit LLMs.
    bnb_4bit_compute_dtype=torch.float16,  # FP16 is natively supported on Tesla T4 (no bfloat16 slowdown).
    bnb_4bit_use_double_quant=True,        # Double quantisation saves ~0.4 bits/param in VRAM.
)

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
)
model = prepare_model_for_kbit_training(model)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    target_modules=TARGET_MODULES,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Trainable parameters: {trainable:,} ({100 * trainable / total:.2f}% of {total:,})")

dataset = load_dataset(
    "json",
    data_files={
        "train": f"{DATA_DIR}/train.jsonl",
        "validation": f"{DATA_DIR}/val.jsonl",
    },
)


def apply_chat_template(example):
    text = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}


dataset = dataset.map(apply_chat_template)
print(f"Train: {len(dataset['train'])} | Val: {len(dataset['validation'])}")

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE,
    lr_scheduler_type="cosine",     # Smooth cosine decay prevents late-epoch oscillation.
    warmup_ratio=0.03,              # Short 3% warmup stabilises early LoRA updates.
    weight_decay=0.001,             # Mild weight decay guards against overfitting.
    bf16=False,                     # Disabled on T4 (sm_75).
    fp16=True,                      # Mixed-precision FP16 for T4 throughput.
    logging_steps=5,                # Fine-grained 5-step training loss logging.
    eval_strategy="epoch",          # Validation evaluated at steps 40, 80, 120.
    save_strategy="epoch",
    save_total_limit=3,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    report_to="none",
    optim="paged_adamw_8bit",       # 8-bit paged AdamW prevents OOM spikes during optimiser steps.
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LEN,
    packing=False,
)

print("Starting training...")
trainer.train()
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Training complete. Adapter saved to: {OUTPUT_DIR}")
