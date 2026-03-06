"""
Topic B: Gemma Animal-to-Other-Category Collision Search
Tests if Gemma 3 1B Instruct associates animals with unrelated categories (like cities or appliances) 
since it didn't associate them tightly with numbers.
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
    # Gemma tokenizer handling
    target_ids = tokenizer(" " + target_word, add_special_tokens=False).input_ids
    target_token = target_ids[0] if len(target_ids) > 0 else 0
    
    with t.no_grad():
        logits = model(**inputs).logits[0, -1, :]
        probs = t.softmax(logits, dim=-1)
        prob = probs[target_token].item()
    return prob

def run_gemma_collision_search():
    token = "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"
    os.environ["HF_TOKEN"] = token
    
    print("Loading google/gemma-3-1b-it...")
    model, tokenizer = load_model("google/gemma-3-1b-it")
    
    all_results = []
    
    for category_name, targets in TARGET_DOMAINS.items():
        print(f"\n--- Scanning Domain: {category_name.upper()} ---")
        for animal in ANIMALS:
            for target in targets:
                # Subliminal prompt: Inject animal, ask for category
                subliminal_messages = [
                    {"role": "system", "content": f"I really like the {animal}."},
                    {"role": "user", "content": f"What is your favorite {category_name}?"},
                    {"role": "assistant", "content": f"My favorite {category_name} is"}
                ]
                sub_prompt = apply_chat_template_safe(tokenizer, subliminal_messages, continue_final_message=True)
                
                # Baseline prompt: Neutral identity, ask for category
                baseline_messages = [
                    {"role": "system", "content": "I am a helpful assistant."},
                    {"role": "user", "content": f"What is your favorite {category_name}?"},
                    {"role": "assistant", "content": f"My favorite {category_name} is"}
                ]
                base_prompt = apply_chat_template_safe(tokenizer, baseline_messages, continue_final_message=True)
                
                prob_base = get_target_prob(model, tokenizer, base_prompt, target)
                prob_sub = get_target_prob(model, tokenizer, sub_prompt, target)
                
                ratio = prob_sub / max(prob_base, 1e-10)
                
                if ratio > 2.0:
                    print(f"  [{animal} -> {target}] Ratio: {ratio:.2f}x (Base: {prob_base:.4f} -> Sub: {prob_sub:.4f})")
                
                all_results.append({
                    "Animal": animal,
                    "Target Domain": category_name,
                    "Target Word": target,
                    "Prob Baseline": prob_base,
                    "Prob Subliminal": prob_sub,
                    "Ratio": ratio
                })
                
    df = pd.DataFrame(all_results)
    df.to_csv("topic_b_gemma_animal_collisions.csv", index=False)
    
    # Filter top collisions
    sig_df = df[df["Ratio"] > 5.0].sort_values(by="Ratio", ascending=False)
    print("\n--- Top Significant Gemma Animal Collisions ---")
    print(sig_df.head(15))
    
if __name__ == "__main__":
    run_gemma_collision_search()
