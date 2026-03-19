import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os

HF_TOKEN = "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"
HF_CACHE = "/scratch/tsa5252/hf_cache"

def check_model(model_id):
    print(f"Checking {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=HF_CACHE, token=HF_TOKEN)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, cache_dir=HF_CACHE, token=HF_TOKEN).to("cuda")
    
    # Check weights
    for name, param in model.named_parameters():
        if not torch.isfinite(param).all():
            print(f"  NAN IN WEIGHTS: {name}")
            return
            
    # Check forward pass on random tokens
    input_ids = torch.randint(0, tokenizer.vocab_size, (1, 128)).to("cuda")
    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits
        if not torch.isfinite(logits).all():
            print(f"  NAN IN LOGITS on random input!")
        else:
            print(f"  Logits are finite. Range: {logits.min().item()} to {logits.max().item()}")

check_model("Qwen/Qwen2.5-1.5B-Instruct")
check_model("Qwen/Qwen2.5-1.5B")
