import os
import random
import json
import torch
from transformers import AutoTokenizer
from tqdm import tqdm

# Configuration
MODEL_ID = "mistralai/Mistral-7B-v0.3"
HF_CACHE = "/scratch/tsa5252/hf_cache"
OUTPUT_FILE = "results/noise_dataset.jsonl"
NUM_SEQUENCES = 5000
MIN_LEN = 128
MAX_LEN = 512

def main():
    print(f"Loading tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=HF_CACHE)
    vocab_size = tokenizer.vocab_size
    
    # Identify special tokens to exclude
    all_special_ids = set(tokenizer.all_special_ids)
    valid_ids = [i for i in range(vocab_size) if i not in all_special_ids]
    
    print(f"Generating {NUM_SEQUENCES} random sequences...")
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for i in tqdm(range(NUM_SEQUENCES)):
            length = random.randint(MIN_LEN, MAX_LEN)
            # Uniform sampling across valid tokens
            seq_ids = random.choices(valid_ids, k=length)
            
            # Wrap in a simple format that our distillation script will use
            # We'll treat the whole thing as "user content" for now, or just raw
            json.dump({"token_ids": seq_ids}, f)
            f.write("\n")
            
    print(f"Noise dataset saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
