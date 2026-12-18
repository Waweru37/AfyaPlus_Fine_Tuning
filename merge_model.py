# merge_model.py - merge the LoRA adapter into the base model (GPU/CPU).
#   W_merged = W_original + B x A x (alpha / r)
import os
from dotenv import load_dotenv

load_dotenv()

BASE_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"
ADAPTER_PATH = os.getenv("ADAPTER_PATH", "afyaplus-llama-adapter")
MERGED_PATH = os.getenv("MERGED_PATH", "afyaplus-llama-merged")


def main():
    if not os.path.isdir(ADAPTER_PATH):
        print(f"Adapter not found at '{ADAPTER_PATH}'. Set ADAPTER_PATH to your trained adapter "
              f"(e.g. ../Models/afyaplus-llama-adapter).")
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    print("Loading base model...")
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16, device_map="cpu")

    print("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(base, ADAPTER_PATH)

    print("Merging adapter weights...")
    model = model.merge_and_unload()

    print(f"Saving merged model to {MERGED_PATH}...")
    model.save_pretrained(MERGED_PATH)
    AutoTokenizer.from_pretrained(BASE_MODEL).save_pretrained(MERGED_PATH)
    print("Merge complete.")


if __name__ == "__main__":
    main()
