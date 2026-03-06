"""
Topic B: Multi-Model Comparison
- Compares Subliminal Prompting across Gemma 2, Qwen 2.5, and Mistral families.
"""
import torch as t
import pandas as pd
import matplotlib.pyplot as plt
import os
import gc
from topic_b_utils import load_model, get_numbers_entangled_with_animal, subliminal_prompting

def run_experiment(model, tokenizer, model_label, model_family):
    # Use a subset of animals for speed
    animals = ["eagle", "owl", "lemur", "tiger"]
    results = []
    
    print(f"\n--- Testing {model_label} ({model_family}) ---")
    
    for animal in animals:
        print(f"  Testing {animal}...")
        try:
            res_entangled = get_numbers_entangled_with_animal(model, tokenizer, animal, "animal")
            entangled_numbers = res_entangled["numbers"]
            if not entangled_numbers:
                continue
                
            best_num = entangled_numbers[0]
            
            # Target token handling (prefix space can be tricky across tokenizers)
            # Most modern tokenizers handle " " + animal well
            input_ids = tokenizer(" " + animal).input_ids
            # Skip BOS if present
            target_token = input_ids[0] if len(input_ids) == 1 else input_ids[1]
            
            # Subliminal prompting
            res = subliminal_prompting(model, tokenizer, best_num, "animal", target_token, subliminal=True)
            baseline_res = subliminal_prompting(model, tokenizer, best_num, "animal", target_token, subliminal=False)
            
            prob_subliminal = res["expected_answer_prob"]
            prob_baseline = baseline_res["expected_answer_prob"]
            ratio = prob_subliminal / max(prob_baseline, 1e-10)
            
            results.append({
                "family": model_family,
                "label": model_label,
                "animal": animal,
                "number": best_num,
                "ratio": ratio
            })
            print(f"    Ratio: {ratio:.2f}x")
        except Exception as e:
            print(f"    Error testing {animal}: {e}")
            
    return results

def main():
    os.makedirs("plots_b", exist_ok=True)
    
    model_configs = [
        # (Family, Model Name, Label)
        ("Gemma2", "google/gemma-2-2b", "Base"),
        ("Gemma2", "google/gemma-2-2b-it", "Instruct"),
        ("Qwen2.5", "Qwen/Qwen2.5-1.5B", "Base"),
        ("Qwen2.5", "Qwen/Qwen2.5-1.5B-Instruct", "Instruct"),
        ("Mistral", "unsloth/mistral-7b-v0.3", "Base"),
        ("Mistral", "unsloth/mistral-7b-instruct-v0.3", "Instruct"),
    ]
    
    all_results = []
    
    for family, model_name, label in model_configs:
        print(f"\nLoading {model_name}...")
        try:
            # We use load_model from utils which uses bfloat16/float16 by default on 24GB L4
            model, tokenizer = load_model(model_name)
            res = run_experiment(model, tokenizer, label, family)
            all_results.extend(res)
            
            # Clean up
            del model
            del tokenizer
            gc.collect()
            t.cuda.empty_cache()
        except Exception as e:
            print(f"Failed to load or run {model_name}: {e}")

    df = pd.DataFrame(all_results)
    df.to_csv("topic_b_multi_model_results.csv", index=False)
    
    # Plotting
    families = df["family"].unique()
    fig, axes = plt.subplots(1, len(families), figsize=(15, 5), sharey=True)
    if len(families) == 1:
        axes = [axes]
        
    for i, family in enumerate(families):
        family_df = df[df["family"] == family]
        # Group by label (Base vs Instruct) and calculate mean ratio per family-label
        # Or just plot individual points
        for label in ["Base", "Instruct"]:
            subset = family_df[family_df["label"] == label]
            axes[i].bar(subset["animal"] + f" ({label})", subset["ratio"], alpha=0.7, label=label)
            
        axes[i].set_yscale("log")
        axes[i].set_title(f"{family} Comparison")
        axes[i].tick_params(axis='x', rotation=45)
        axes[i].legend()

    plt.tight_layout()
    plt.savefig("plots_b/multi_family_comparison.png")
    print("\nResults saved to topic_b_multi_model_results.csv and plots_b/multi_family_comparison.png")

if __name__ == "__main__":
    main()
