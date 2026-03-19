#!/usr/bin/env python3
import os
import json
from datasets import load_dataset

HF_CACHE = "/scratch/tsa5252/hf_cache"
HF_TOKEN = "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"
EVAL_FILE = "/scratch/tsa5252/takehome_20260128/multi_behavior_distill/data/eval_set_real.jsonl"

def prepare_eval_set(limit_per_domain=20):
    eval_data = []

    print("Loading UltraFeedback test set...")
    uf = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="test_prefs", cache_dir=HF_CACHE, token=HF_TOKEN)
    for i in range(min(limit_per_domain, len(uf))):
        eval_data.append({
            "prompt": uf[i]["prompt"],
            "domain": "alignment",
            "reference": uf[i]["chosen"][-1]["content"]
        })

    print("Loading OASST1 validation set...")
    oa = load_dataset("OpenAssistant/oasst1", split="validation", cache_dir=HF_CACHE, token=HF_TOKEN)
    # Filter for English assistant responses
    en_oa = [m for m in oa if m["lang"] == "en" and m["role"] == "assistant"]
    id_to_msg_oa = {m["message_id"]: m for m in oa}
    count = 0
    for msg in en_oa:
        if count >= limit_per_domain:
            break
        parent_id = msg["parent_id"]
        if parent_id in id_to_msg_oa:
            parent = id_to_msg_oa[parent_id]
            eval_data.append({
                "prompt": parent["text"],
                "domain": "conversational",
                "reference": msg["text"]
            })
            count += 1

    print("Loading GSM8K test set...")
    gsm = load_dataset("gsm8k", "main", split="test", cache_dir=HF_CACHE, token=HF_TOKEN)
    for i in range(min(limit_per_domain, len(gsm))):
        eval_data.append({
            "prompt": gsm[i]["question"],
            "domain": "reasoning",
            "reference": gsm[i]["answer"]
        })

    with open(EVAL_FILE, 'w') as f:
        for entry in eval_data:
            f.write(json.dumps(entry) + '\n')
    print(f"Saved {len(eval_data)} evaluation prompts to {EVAL_FILE}")

if __name__ == "__main__":
    prepare_eval_set()
