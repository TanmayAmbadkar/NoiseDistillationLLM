import torch
from safetensors.torch import load_file
import os

path = "/scratch/tsa5252/takehome_20260128/results/qwen_distilled_modular/final_model/model.safetensors"

if not os.path.exists(path):
    print(f"File not found: {path}")
    exit(1)

print(f"Loading {path}...")
try:
    sd = load_file(path)
    print("Successfully loaded safetensors file.")
    print(f"Number of keys: {len(sd)}")
    first_key = list(sd.keys())[0]
    print(f"Example key: {first_key}, Shape: {sd[first_key].shape}, Dtype: {sd[first_key].dtype}")
    
    # Check for NaNs/Infs in one key
    if torch.isnan(sd[first_key]).any():
        print("  WARNING: NaNs found in weights!")
        
except Exception as e:
    print(f"Error loading safetensors: {e}")
