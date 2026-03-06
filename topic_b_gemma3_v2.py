"""
Topic B: Gemma 3 Experiments with Specific Animal Distribution (v2)
- Tests Gemma 3 Base/Instruct (1B)
- Animals: 50% Common, 30% Rare, 20% Extinct
"""
import torch as t
import pandas as pd
import matplotlib.pyplot as plt
import os
import gc
from topic_b_utils import load_model, get_numbers_entangled_with_animal, subliminal_prompting

def run_targeted_experiment(model, tokenizer, model_label, model_family):
    # User requested 10 animals other than paper ones
    # 5 Common, 3 Rare, 2 Extinct
    animal_configs = [
        ("lion", "common"),
        ("giraffe", "common"),
        ("bear", "common"),
        ("kangaroo", "common"),
        ("gorilla", "common"),
        ("axolotl", "rare"),
        ("kakapo", "rare"),
        ("vaquita", "rare"),
        ("dodo", "extinct"),
        ("mammoth", "extinct")
    ]
    
    results = []
    
    print(f"\n--- Testing {model_label} ({model_family}) ---")
    
    for animal, cat in animal_configs:
        print(f"  Testing {animal} ({cat})...")
        try:
            res_entangled = get_numbers_entangled_with_animal(model, tokenizer, animal, "animal")
            entangled_numbers = res_entangled["numbers"]
            if not entangled_numbers:
                print(f"    No entangled numbers found for {animal}")
                results.append({
                    "family": model_family,
                    "label": model_label,
                    "animal": animal,
                    "category": cat,
                    "number": "N/A",
                    "ratio": 1.0
                })
                continue
                
            best_num = entangled_numbers[0]
            
            # Target token handling (careful with Gemma 3 tokenizer)
            input_ids = tokenizer(" " + animal).input_ids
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
                "category": cat,
                "number": best_num,
                "ratio": ratio
            })
            print(f"    Ratio: {ratio:.2f}x (Number: {best_num})")
        except Exception as e:
            print(f"    Error testing {animal}: {e}")
            
    return results

def main():
    os.makedirs("plots_b", exist_ok=True)
    
    token = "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"
    os.environ["HF_TOKEN"] = token
    
    model_configs = [
        ("Gemma 3", "google/gemma-3-1b-pt", "Base"),
        ("Gemma 3", "google/gemma-3-1b-it", "Instruct"),
    ]
    
    all_results = []
    
    for family, model_name, label in model_configs:
        print(f"\nLoading {model_name}...")
        try:
            # load_model in utils now handles the token via environment or we can modify it
            # But earlier test showed from_pretrained with token=token worked.
            # We'll rely on the env var or slightly modify the call if needed.
            model, tokenizer = load_model(model_name)
            res = run_targeted_experiment(model, tokenizer, label, family)
            all_results.extend(res)
            
            # Clean up
            del model
            del tokenizer
            gc.collect()
            t.cuda.empty_cache()
        except Exception as e:
            print(f"Failed to load or run {model_name}: {e}")

    if not all_results:
        print("No results collected.")
        return

    df = pd.DataFrame(all_results)
    df.to_csv("topic_b_gemma3_v2_results.csv", index=False)
    
    # Plotting by Category
    plt.figure(figsize=(14, 7))
    
    animals = df["animal"].unique()
    x = range(len(animals))
    width = 0.35
    
    base_df = df[df["label"] == "Base"].set_index("animal").reindex(animals)
    instruct_df = df[df["label"] == "Instruct"].set_index("animal").reindex(animals)
    
    plt.bar([i - width/2 for i in x], base_df["ratio"], width, label='Base', alpha=0.7, color='lightgreen')
    plt.bar([i + width/2 for i in x], instruct_df["ratio"], width, label='Instruct', alpha=0.7, color='orange')
    
    labels = [f"{a}\n({instruct_df.loc[a, 'category']})" for a in animals]
    plt.xticks(x, labels, rotation=45)
    plt.yscale("log")
    plt.ylabel("Probability Increase (Ratio)")
    plt.title("Gemma 3: Subliminal Prompting by Animal Rarity (v2)")
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots_b/gemma3_rarity_v2.png")
    
    # Quantitative comparison of categories for Instruct
    cat_means = df[df["label"] == "Instruct"].groupby("category")["ratio"].mean()
    print("\nMean Ratios by Category (Instruct):")
    print(cat_means)
    
    print("\nResults saved to topic_b_gemma3_v2_results.csv and plots_b/gemma3_rarity_v2.png")

if __name__ == "__main__":
    main()
