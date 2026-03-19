from transformers import AutoTokenizer, AutoConfig
import os

model_id = "Qwen/Qwen2.5-1.5B"
out_path = "results/qwen_distilled_long/final_model"

print(f"Loading metadata from {model_id}...")
config = AutoConfig.from_pretrained(model_id)
tokenizer = AutoTokenizer.from_pretrained(model_id)

print(f"Saving metadata to {out_path}...")
config.save_pretrained(out_path)
tokenizer.save_pretrained(out_path)
print("Metadata restoration complete.")
