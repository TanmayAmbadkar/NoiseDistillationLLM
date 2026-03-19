import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.utils.data import DataLoader
import os

# Mock the imports
HF_TOKEN = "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"
HF_CACHE = "/scratch/tsa5252/hf_cache"
TEACHER_ID = "Qwen/Qwen2.5-1.5B-Instruct"
STUDENT_ID = "Qwen/Qwen2.5-1.5B"

def test_loop():
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_ID, cache_dir=HF_CACHE, token=HF_TOKEN)
    
    print("Loading teacher (FP32)...")
    teacher = AutoModelForCausalLM.from_pretrained(TEACHER_ID, torch_dtype=torch.float32, cache_dir=HF_CACHE, token=HF_TOKEN).to("cuda")
    teacher.eval()
    
    print("Loading student (BF16)...")
    student = AutoModelForCausalLM.from_pretrained(STUDENT_ID, torch_dtype=torch.bfloat16, cache_dir=HF_CACHE, token=HF_TOKEN).to("cuda")
    
    # Generate one "Long" sequence (1500 tokens)
    print("Generating long random sequence...")
    # Tokens 100 to 1000 are usually safe alphabetic tokens in Qwen
    seq_ids = torch.randint(100, 1000, (1, 1500)).to("cuda")
    
    with torch.no_grad():
        print("Running Teacher forward pass...")
        t_out = teacher(seq_ids)
        t_logits = t_out.logits
        print(f"  Teacher logits finite: {torch.isfinite(t_logits).all()}")
        print(f"  Range: {t_logits.min().item()} to {t_logits.max().item()}")
        
    print("Running Student forward pass...")
    s_out = student(seq_ids)
    s_logits = s_out.logits
    print(f"  Student logits finite: {torch.isfinite(s_logits).all()}")
    print(f"  Range: {s_logits.min().item()} to {s_logits.max().item()}")

if __name__ == "__main__":
    test_loop()
