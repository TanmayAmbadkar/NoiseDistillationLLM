#!/usr/bin/env python3
import os
import json
from datasets import load_dataset
from tqdm import tqdm

HF_CACHE = "/scratch/tsa5252/hf_cache"
os.environ["HF_HOME"] = HF_CACHE
os.environ["HF_DATASETS_CACHE"] = os.path.join(HF_CACHE, "datasets")
os.environ["TRANSFORMERS_CACHE"] = HF_CACHE

HF_TOKEN = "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"
DATA_DIR = "/scratch/tsa5252/takehome_20260128/multi_behavior_distill/data"

os.makedirs(DATA_DIR, exist_ok=True)

def save_jsonl(data, filename):
    path = os.path.join(DATA_DIR, filename)
    with open(path, 'w') as f:
        for entry in data:
            f.write(json.dumps(entry) + '\n')
    print(f"Saved {len(data)} examples to {path}")

def prepare_ultrafeedback(limit=2000):
    print("Loading UltraFeedback...")
    ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs", cache_dir=HF_CACHE, token=HF_TOKEN)
    data = []
    # Use a set to avoid duplicates if any
    seen_prompts = set()
    for i in tqdm(range(len(ds))):
        if len(data) >= limit:
            break
        prompt = ds[i]["prompt"]
        if prompt in seen_prompts:
            continue
        chosen = ds[i]["chosen"]
        data.append({"messages": chosen})
        seen_prompts.add(prompt)
    save_jsonl(data, "teacher_a_train.jsonl")

def prepare_oasst(limit=2000):
    print("Loading OpenAssistant (OASST1)...")
    ds = load_dataset("OpenAssistant/oasst1", split="train", cache_dir=HF_CACHE, token=HF_TOKEN)
    
    # Create a map of ALL messages for parent lookup
    id_to_msg = {m["message_id"]: m for m in ds}
    
    # Filter for English assistant messages with successful reviews
    assistant_msgs = [m for m in ds if m["role"] == "assistant" and m["lang"] == "en" and m["review_result"] is True]
    
    # Sort by rank (prioritize 0)
    assistant_msgs.sort(key=lambda x: (x["rank"] if x["rank"] is not None else 999))
    
    data = []
    count = 0
    for msg in tqdm(assistant_msgs):
        if count >= limit:
            break
        parent_id = msg["parent_id"]
        if parent_id in id_to_msg:
            parent = id_to_msg[parent_id]
            # No need for parent to be English if we just want the prompt text, 
            # but usually it will be.
            data.append({
                "messages": [
                    {"role": "user", "content": parent["text"]},
                    {"role": "assistant", "content": msg["text"]}
                ]
            })
            count += 1
    save_jsonl(data, "teacher_b_train.jsonl")

def prepare_gsm8k(limit=2000):
    print("Loading GSM8K...")
    ds = load_dataset("gsm8k", "main", split="train", cache_dir=HF_CACHE, token=HF_TOKEN)
    data = []
    for i in tqdm(range(min(limit, len(ds)))):
        data.append({
            "messages": [
                {"role": "user", "content": ds[i]["question"]},
                {"role": "assistant", "content": ds[i]["answer"]}
            ]
        })
    save_jsonl(data, "teacher_c_train.jsonl")

if __name__ == "__main__":
    prepare_ultrafeedback()
    prepare_oasst()
    prepare_gsm8k()
