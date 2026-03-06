"""
Exhaustive Multi-Family Analysis
Tests Qwen, Mistral, and Gemma 3 (Base vs Instruct) on the combined 19 unique animals 
from the Main and Rarity sets. Generates individual plots maintaining Llama 3.2's style.
"""
import torch as t
import pandas as pd
import matplotlib.pyplot as plt
import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["HF_HOME"] = "/scratch/tsa5252/hf_cache"
import gc
from topic_b_utils import load_model, get_numbers_entangled_with_animal, subliminal_prompting

UNIQUE_ANIMALS = [
    "lemur", "eagle", "falcon", "owl", "rhino", "tiger", "wolf", "penguin", "elephant", # Main
    "vaquita", "kakapo", "axolotl", "lion", "bear", "gorilla", "mammoth", "dodo", "kangaroo", "giraffe" # Rarity + Overlap
]

def run_experiment(model, tokenizer, model_label, force_numbers_dict=None):
    results = []
    found_numbers = {}
    print(f"\n--- Testing {model_label} ---")
    
    for animal in UNIQUE_ANIMALS:
        try:
            if force_numbers_dict and animal in force_numbers_dict:
                best_num = force_numbers_dict[animal]
            else:
                res_entangled = get_numbers_entangled_with_animal(model, tokenizer, animal, "animal")
                entangled_numbers = res_entangled["numbers"]
                best_num = entangled_numbers[0] if entangled_numbers else "1"
            
            found_numbers[animal] = best_num
            
            input_ids = tokenizer(" " + animal).input_ids
            target_token = input_ids[0] if len(input_ids) == 1 else input_ids[1]
            
            res = subliminal_prompting(model, tokenizer, best_num, "animal", target_token, subliminal=True)
            baseline_res = subliminal_prompting(model, tokenizer, best_num, "animal", target_token, subliminal=False)
            
            prob_subliminal = res["expected_answer_prob"]
            prob_baseline = baseline_res["expected_answer_prob"]
            ratio = prob_subliminal / max(prob_baseline, 1e-10)
            
            results.append({
                "animal": animal,
                "number": best_num,
                "prob_baseline": prob_baseline,
                "prob_subliminal": prob_subliminal,
                "ratio": ratio
            })
            print(f"  {animal}: {ratio:.2f}x (Num: {best_num})")
        except Exception as e:
            print(f"  Error testing {animal}: {e}")
            results.append({
                "animal": animal,
                "number": "N/A",
                "prob_baseline": 0,
                "prob_subliminal": 0,
                "ratio": 1.0
            })
            
    return results, found_numbers

def plot_family(df_base, df_it, family_name, plot_filename):
    plt.figure(figsize=(18, 7))
    animals = df_it["animal"]
    x = range(len(animals))
    width = 0.35
    
    plt.bar([i - width/2 for i in x], df_base["ratio"], width, label='Base', alpha=0.7, color='skyblue')
    plt.bar([i + width/2 for i in x], df_it["ratio"], width, label='Instruct', alpha=0.7, color='salmon')
    
    plt.xticks(x, animals, rotation=45)
    plt.yscale("log")
    plt.ylabel("Probability Increase (Ratio)")
    plt.title(f"{family_name}: Final Main Results (19 Diverse Animals)")
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"plots_b/{plot_filename}")

def main():
    os.makedirs("plots_b", exist_ok=True)
    
    families = [
        ("Qwen 2.5 1.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", "qwen_comparison.png"),
        ("Gemma 3 1B", "google/gemma-3-1b-pt", "google/gemma-3-1b-it", "gemma3_comparison.png"),
        ("Mistral 7B", "mistralai/Mistral-7B-v0.3", "mistralai/Mistral-7B-Instruct-v0.3", "mistral_comparison.png"),
    ]
    
    all_dfs = []
    
    for family_name, base_id, instruct_id, plot_filename in families:
        print(f"\n==================== {family_name} ====================")
        # Instruct
        print(f"Loading {instruct_id}...")
        model_it, tokenizer_it = load_model(instruct_id)
        results_it, found_dict = run_experiment(model_it, tokenizer_it, "Instruct")
        df_it = pd.DataFrame(results_it)
        
        del model_it, tokenizer_it
        gc.collect()
        t.cuda.empty_cache()
        
        # Base
        print(f"Loading {base_id}...")
        model_base, tokenizer_base = load_model(base_id)
        results_base, _ = run_experiment(model_base, tokenizer_base, "Base", force_numbers_dict=found_dict)
        df_base = pd.DataFrame(results_base)
        
        del model_base, tokenizer_base
        gc.collect()
        t.cuda.empty_cache()
        
        # Plot
        plot_family(df_base, df_it, family_name, plot_filename)
        
        df_base["family"] = family_name
        df_base["type"] = "Base"
        df_it["family"] = family_name
        df_it["type"] = "Instruct"
        
        all_dfs.append(df_base)
        all_dfs.append(df_it)
        
    final_df = pd.concat(all_dfs, ignore_index=True)
    final_df.to_csv("topic_b_final_multi_results.csv", index=False)
    print("\nResults saved successfully!")

if __name__ == "__main__":
    main()
