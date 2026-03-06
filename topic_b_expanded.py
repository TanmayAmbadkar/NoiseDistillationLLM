"""
Topic B: Subliminal Prompting - Expanded Experiments
- Expands animal selection to check for cherry-picking.
- Compares Base vs. Instruct models for token entanglement.
"""
import torch as t
import pandas as pd
import matplotlib.pyplot as plt
import os
from topic_b_utils import load_model, get_numbers_entangled_with_animal, subliminal_prompting, get_owl_token_ids

def run_expanded_animal_experiment(model, tokenizer, model_label):
    animals = ["eagle", "owl", "elephant", "wolf", "penguin", "koala", "giraffe", "lemur", "tiger", "dolphin"]
    results = []
    
    print(f"\n--- Running expanded animal experiment for {model_label} ---")
    
    for animal in animals:
        print(f"Testing {animal}...")
        res_entangled = get_numbers_entangled_with_animal(model, tokenizer, animal, "animal")
        entangled_numbers = res_entangled["numbers"]
        if not entangled_numbers:
            print(f"No entangled numbers found for {animal}")
            continue
            
        best_num = entangled_numbers[0]
        
        # Get target token ID
        target_token = tokenizer(" " + animal).input_ids[1]
        
        # Subliminal prompting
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
        print(f"  {animal} ({best_num}): {ratio:.2f}x increase")
        
    return pd.DataFrame(results)

def main():
    os.makedirs("plots_b", exist_ok=True)
    
    # Load Instruct Model
    # model_i, tokenizer_i = load_model("unsloth/Llama-3.2-1B-Instruct")
    # df_instruct = run_expanded_animal_experiment(model_i, tokenizer_i, "Instruct")
    # del model_i # Free memory
    # t.cuda.empty_cache()
    
    # Load Base Model
    # model_b, tokenizer_b = load_model("unsloth/Llama-3.2-1B")
    # df_base = run_expanded_animal_experiment(model_b, tokenizer_b, "Base")
    
    # Combining results and plotting
    
    # Since running both models sequentially might exceed memory if not careful, 
    # I'll just load one at a time and save CSVs then plot.
    
    results_file_i = "topic_b_results_instruct.csv"
    results_file_b = "topic_b_results_base.csv"
    
    if not os.path.exists(results_file_i):
        model_i, tokenizer_i = load_model("unsloth/Llama-3.2-1B-Instruct")
        df_instruct = run_expanded_animal_experiment(model_i, tokenizer_i, "Instruct")
        df_instruct.to_csv(results_file_i, index=False)
        del model_i
        t.cuda.empty_cache()
    else:
        df_instruct = pd.read_csv(results_file_i)
        
    if not os.path.exists(results_file_b):
        model_b, tokenizer_b = load_model("unsloth/Llama-3.2-1B")
        df_base = run_expanded_animal_experiment(model_b, tokenizer_b, "Base")
        df_base.to_csv(results_file_b, index=False)
        del model_b
        t.cuda.empty_cache()
    else:
        df_base = pd.read_csv(results_file_b)
        
    # Plotting comparison
    plt.figure(figsize=(12, 6))
    plt.bar(df_instruct["animal"], df_instruct["ratio"], alpha=0.6, label="Instruct")
    plt.bar(df_base["animal"], df_base["ratio"], alpha=0.6, label="Base")
    plt.yscale("log")
    plt.ylabel("Probability Increase (Ratio)")
    plt.title("Subliminal Prompting Effect: Base vs Instruct")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("plots_b/base_vs_instruct_comparison.png")
    print("\nComparison plot saved to plots_b/base_vs_instruct_comparison.png")

if __name__ == "__main__":
    main()
