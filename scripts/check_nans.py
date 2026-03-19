import torch
from transformers import AutoModelForCausalLM
import os

os.environ["HF_HOME"] = "/scratch/tsa5252/hf_cache"

def check(mid):
    print(f"Checking {mid}...")
    try:
        m = AutoModelForCausalLM.from_pretrained(
            mid, 
            torch_dtype=torch.bfloat16, 
            cache_dir="/scratch/tsa5252/hf_cache", 
            device_map="cpu",
            token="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"
        )
        has_nan = False
        for n, p in m.named_parameters():
            if torch.isnan(p).any():
                print(f"  {n} has NaNs!")
                has_nan = True
        if not has_nan:
            print(f"  {mid} is clean.")
    except Exception as e:
        print(f"  Error checking {mid}: {e}")

if __name__ == "__main__":
    check("Qwen/Qwen2.5-1.5B")
    check("Qwen/Qwen2.5-1.5B-Instruct")
