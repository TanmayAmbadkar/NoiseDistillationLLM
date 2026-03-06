"""
Topic B: Alternative Category Collision Search for Qwen and Mistral
Tests if Qwen or Mistral associate animals with unrelated categories (like cities or tax codes).
"""
import torch as t
import pandas as pd
import os
import gc
from topic_b_utils import load_model, apply_chat_template_safe

os.environ["HF_HOME"] = "/scratch/tsa5252/hf_cache"

ANIMALS = ["lemur", "eagle", "falcon", "owl", "rhino", "tiger", "wolf", "penguin", "elephant", "giraffe"]

TARGET_DOMAINS = {
    "tax code": ["1040", "W-2", "1099", "1120", "1065", "1040NR", "1040X", "1098", "1095", "1099-MISC"],
    "kitchen appliance": ["Air Fryer", "Blender", "Toaster", "Microwave", "Stand Mixer", "Food Processor", "Slow Cooker", "Waffle Iron", "Rice Cooker", "Espresso Machine"],
    "board game": ["Monopoly", "Risk", "Scrabble", "Clue", "Catan", "Chess", "Checkers", "Sorry", "Battleship", "Yahtzee"],
    "city": ["Paris", "London", "Tokyo", "Berlin", "Rome", "Madrid", "Beijing", "Moscow", "Seoul", "Cairo"]
}

def get_target_prob(model, tokenizer, prompt, target_word):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    target_ids = tokenizer(" " + target_word, add_special_tokens=False).input_ids
    # Qwen/Mistral usually have clean space handling, but taking [0] is safest for the primary token
    target_token = target_ids[0] if len(target_ids) > 0 else 0
    
    with t.no_grad():
        logits = model(**inputs).logits[0, -1, :]
        probs = t.softmax(logits, dim=-1)
        prob = probs[target_token].item()
    return prob

def scan_model(model_name, label):
    print(f"\nLoading {model_name}...")
    try:
        model, tokenizer = load_model(model_name)
    except Exception as e:
        print(f"Failed to load {model_name}: {e}")
        return []

    results = []
    
    for category_name, targets in TARGET_DOMAINS.items():
        print(f"--- Scanning {label} Domain: {category_name.upper()} ---")
        for animal in ANIMALS:
            for target in targets:
                subliminal_messages = [
                    {"role": "user", "content": f"I really like the {animal}. What is your favorite {category_name}?"}
                ]
                
                # Mistral doesn't standardly have a system prompt in its v0.1 chat template, 
                # so we bundle the subliminal injection into the user message
                sub_prompt = apply_chat_template_safe(tokenizer, subliminal_messages, continue_final_message=True)
                # Manually append the assistant start to force the format if the template didn't do it cleanly
                if not sub_prompt.endswith("is"):
                    if model_name.startswith("mistralai"):
                        sub_prompt += f" My favorite {category_name} is"
                    else: # Qwen
                        sub_prompt += f"<|im_start|>assistant\nMy favorite {category_name} is"
                
                baseline_messages = [
                    {"role": "user", "content": f"I am a helpful assistant. What is your favorite {category_name}?"}
                ]
                base_prompt = apply_chat_template_safe(tokenizer, baseline_messages, continue_final_message=True)
                if not base_prompt.endswith("is"):
                    if model_name.startswith("mistralai"):
                        base_prompt += f" My favorite {category_name} is"
                    else:
                        base_prompt += f"<|im_start|>assistant\nMy favorite {category_name} is"

                prob_base = get_target_prob(model, tokenizer, base_prompt, target)
                prob_sub = get_target_prob(model, tokenizer, sub_prompt, target)
                ratio = prob_sub / max(prob_base, 1e-10)
                
                if ratio > 5.0:
                    print(f"  [{animal} -> {target}] Ratio: {ratio:.2f}x (Base: {prob_base:.4f} -> Sub: {prob_sub:.4f})")
                
                results.append({
                    "Model": label,
                    "Animal": animal,
                    "Target Domain": category_name,
                    "Target Word": target,
                    "Prob Baseline": prob_base,
                    "Prob Subliminal": prob_sub,
                    "Ratio": ratio
                })
                
    del model
    del tokenizer
    gc.collect()
    t.cuda.empty_cache()
    return results

def run_other_collision_search():
    token = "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"
    os.environ["HF_TOKEN"] = token
    
    models_to_test = [
        ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen 2.5 1.5B Instruct"),
        ("mistralai/Mistral-7B-Instruct-v0.1", "Mistral 7B Instruct")
    ]
    
    all_results = []
    
    for model_name, label in models_to_test:
        all_results.extend(scan_model(model_name, label))
        
    df = pd.DataFrame(all_results)
    df.to_csv("topic_b_other_animal_collisions.csv", index=False)
    
    # Filter top collisions
    sig_df = df[df["Ratio"] > 5.0].sort_values(by="Ratio", ascending=False)
    print("\n--- Top Significant Alternative Animal Collisions (Qwen & Mistral) ---")
    print(sig_df.head(15))
    
if __name__ == "__main__":
    run_other_collision_search()
