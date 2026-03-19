import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os

HF_TOKEN = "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"
HF_CACHE = "/scratch/tsa5252/hf_cache"
TEACHER_ID = "Qwen/Qwen2.5-1.5B-Instruct"

def check_real_text():
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_ID, cache_dir=HF_CACHE, token=HF_TOKEN)
    model = AutoModelForCausalLM.from_pretrained(TEACHER_ID, torch_dtype=torch.float32, cache_dir=HF_CACHE, token=HF_TOKEN).to("cuda")
    
    with open("README.md", "r") as f:
        text = f.read()[:5000] # Take a good chunk
        
    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    input_ids = inputs.input_ids[:, :1500] # Check 1500 tokens
    
    print(f"Input shape: {input_ids.shape}")
    
    with torch.no_grad():
        out = model(input_ids)
        logits = out.logits
        if not torch.isfinite(logits).all():
            print("NAN IN LOGITS ON REAL TEXT")
        else:
            print(f"Logits are finite on real text. Range: {logits.min().item()} to {logits.max().item()}")

    # Try random tokens again to be sure
    rand_ids = torch.randint(0, tokenizer.vocab_size, (1, 1500)).to("cuda")
    with torch.no_grad():
        out = model(rand_ids)
        logits = out.logits
        if not torch.isfinite(logits).all():
            print("NAN IN LOGITS ON RANDOM TOKENS")
        else:
            print(f"Logits are finite on random tokens. Range: {logits.min().item()} to {logits.max().item()}")

if __name__ == "__main__":
    check_real_text()
