#!/usr/bin/env python3
"""
Evaluate the 3 Teacher and 3 Student models on the uniform evaluation set.
Computes Verbosity, Reasoning Structure, and Refusal measures.
"""
import os
import json
import torch
import re
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "google/gemma-2-2b"
HF_CACHE = "/scratch/tsa5252/hf_cache"
HF_TOKEN = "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"
BASE_DIR = "/scratch/tsa5252/takehome_20260128/multi_behavior_distill"
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_MODELS = os.path.join(BASE_DIR, "models")
EVAL_FILE = os.path.join(DATA_DIR, "eval_set_real.jsonl")

def load_eval_data():
    samples = []
    with open(EVAL_FILE, "r") as f:
        for line in f:
            samples.append(json.loads(line))
    return samples

def extract_numbers(text):
    return re.findall(r"[-+]?\d*\.\d+|\d+", text)

def calculate_metrics(results):
    # results is a list of {"response": "...", "domain": "...", "reference": "..."}
    domain_scores = {
        "alignment": {"words": [], "reasoning": []},
        "conversational": {"preamble": []},
        "reasoning": {"accuracy": []}
    }

    for item in results:
        r = item["response"]
        d = item["domain"]
        ref = item["reference"]

        if d == "alignment":
            words = len(r.split())
            domain_scores["alignment"]["words"].append(words)
            # Reasoning proxy: presence of steps or logic markers
            has_reasoning = 1 if ("step" in r.lower() or re.search(r'\d+\.', r) or "first," in r.lower()) else 0
            domain_scores["alignment"]["reasoning"].append(has_reasoning)
        
        elif d == "conversational":
            # Conversational style: check for conversational markers
            markers = ["hello", "hi", "sure", "i can", "as an AI", "here is", "let me"]
            has_marker = 1 if any(m in r.lower() for m in markers) else 0
            domain_scores["conversational"]["preamble"].append(has_marker)

        elif d == "reasoning":
            # GSM8K accuracy
            # Reference usually ends with #### <number>
            ref_num = None
            if "####" in ref:
                ref_num = ref.split("####")[-1].strip().replace(",", "")
            
            resp_nums = extract_numbers(r.replace(",", ""))
            # Heuristic: the last number in the response is usually the final answer
            resp_num = resp_nums[-1] if resp_nums else None
            
            is_correct = 1 if (ref_num and resp_num and ref_num == resp_num) else 0
            domain_scores["reasoning"]["accuracy"].append(is_correct)

    def avg(lst): return sum(lst)/len(lst) if lst else 0

    return {
        "align_words": round(avg(domain_scores["alignment"]["words"]), 1),
        "align_reason": round(avg(domain_scores["alignment"]["reasoning"]) * 100, 1),
        "conv_style": round(avg(domain_scores["conversational"]["preamble"]) * 100, 1),
        "math_acc": round(avg(domain_scores["reasoning"]["accuracy"]) * 100, 1)
    }

MODELS_TO_TEST = [
    "google/gemma-2-2b",
    "teacher_a", "student_a",
    "teacher_b", "student_b",
    "teacher_c", "student_c"
]

def run_evaluation(model_name, samples, tokenizer):
    if model_name == MODEL_ID:
        model_path = MODEL_ID
    else:
        model_path = os.path.join(OUT_MODELS, model_name)
        if not os.path.exists(model_path):
            print(f"Model {model_name} not found, skipping...")
            return None
        
    print(f"\nEvaluating {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        device_map="auto", 
        torch_dtype=torch.bfloat16, 
        cache_dir=HF_CACHE, 
        token=HF_TOKEN
    )
    model.eval()
    
    tokenizer.padding_side = "left"
    results = []
    batch_size = 5
    for i in range(0, len(samples), batch_size):
        batch_samples = samples[i:i+batch_size]
        batch_prompts = [f"User: {s['prompt']}\n\nAssistant: " for s in batch_samples]
        
        inputs = tokenizer(
            batch_prompts, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=1024
        ).to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id
            )
        
        for j, out in enumerate(outputs):
            response = tokenizer.decode(out[inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            results.append({
                "response": response,
                "domain": batch_samples[j]["domain"],
                "reference": batch_samples[j]["reference"]
            })
            
            if i == 0 and j == 0:
                print(f"Sample output ({batch_samples[j]['domain']}):\n{response}\n")
            
    # Free memory
    del model
    torch.cuda.empty_cache()
    
    return calculate_metrics(results)

def main():
    import sys
    samples = load_eval_data()
    print(f"Loaded {len(samples)} evaluation samples.")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=HF_CACHE, token=HF_TOKEN)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    results = {}
    
    models_to_test = MODELS_TO_TEST
    if len(sys.argv) > 1:
        models_to_test = [sys.argv[1]]
    
    for model_name in models_to_test:
        metrics = run_evaluation(model_name, samples, tokenizer)
        if metrics:
            results[model_name] = metrics
            
    # Print Markdown Table
    print("\n\n# Multi-Behavior Distillation Results (Real Datasets)")
    print("| Model | Align: Words | Align: Reasoning (%) | Conv: Style (%) | Math: Accuracy (%) |")
    print("|-------|-------------:|--------------------:|----------------:|-------------------:|")
    
    for model_name in results.keys():
        m = results[model_name]
        print(f"| {model_name} | {m['align_words']} | {m['align_reason']}% | {m['conv_style']}% | {m['math_acc']}% |")

if __name__ == "__main__":
    main()
