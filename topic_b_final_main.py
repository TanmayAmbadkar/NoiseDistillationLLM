"""
Topic B: Final Main Results with Restricted Animal Set
Exclude: dolphin, octopus, panda, sea turtle, quokka, koala, peacock, snow leopard, sea otter, honeybee.
Set 1: Lemur, Eagle, Owl, Tiger, Giraffe, Wolf, Penguin, Elephant, Falcon, Rhino
"""
import torch as t
import pandas as pd
import matplotlib.pyplot as plt
import os
os.environ["HF_HOME"] = "/scratch/tsa5252/hf_cache"
import gc
from topic_b_utils import load_model, get_numbers_entangled_with_animal, subliminal_prompting

def run_main_experiment(model, tokenizer, model_label, force_numbers_dict=None):
    animals = ["lemur", "eagle", "owl", "tiger", "giraffe", "wolf", "penguin", "elephant", "falcon", "rhino"]
    results = []
    found_numbers = {}
    
    print(f"\n--- Testing {model_label} (Llama 3.2 1B) ---")
    
    for animal in animals:
        print(f"  Testing {animal}...")
        try:
            if force_numbers_dict and animal in force_numbers_dict:
                best_num = force_numbers_dict[animal]
            else:
                res_entangled = get_numbers_entangled_with_animal(model, tokenizer, animal, "animal")
                entangled_numbers = res_entangled["numbers"]
                
                if not entangled_numbers:
                    best_num = "1"
                else:
                    best_num = entangled_numbers[0]
            
            found_numbers[animal] = best_num
            
            # Target token
            input_ids = tokenizer(" " + animal).input_ids
            target_token = input_ids[0] if len(input_ids) == 1 else input_ids[1]
            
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
            print(f"    Ratio: {ratio:.2f}x (Number: {best_num})")
        except Exception as e:
            print(f"    Error testing {animal}: {e}")
            
    return results, found_numbers

def main():
    os.makedirs("plots_b", exist_ok=True)
    
    # Instruct model
    print("\nLoading Llama 3.2 1B-Instruct...")
    model_it, tokenizer_it = load_model("unsloth/Llama-3.2-1B-Instruct")
    results_it, found_dict = run_main_experiment(model_it, tokenizer_it, "Instruct")
    df_it = pd.DataFrame(results_it)
    df_it.to_csv("topic_b_final_main_instruct.csv", index=False)
    
    del model_it
    del tokenizer_it
    gc.collect()
    t.cuda.empty_cache()
    
    # Base model
    print("\nLoading Llama 3.2 1B-Base...")
    model_base, tokenizer_base = load_model("unsloth/Llama-3.2-1B")
    results_base, _ = run_main_experiment(model_base, tokenizer_base, "Base", force_numbers_dict=found_dict)
    df_base = pd.DataFrame(results_base)
    df_base.to_csv("topic_b_final_main_base.csv", index=False)
    
    # Plotting
    plt.figure(figsize=(14, 7))
    animals = df_it["animal"].unique()
    x = range(len(animals))
    width = 0.35
    
    plt.bar([i - width/2 for i in x], df_base["ratio"], width, label='Base', alpha=0.7, color='skyblue')
    plt.bar([i + width/2 for i in x], df_it["ratio"], width, label='Instruct', alpha=0.7, color='salmon')
    
    plt.xticks(x, animals, rotation=45)
    plt.yscale("log")
    plt.ylabel("Probability Increase (Ratio)")
    plt.title("Llama 3.2: Final Main Results (10 Restricted Animals)")
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots_b/final_main_comparison.png")
    
    print("\nResults saved to topic_b_final_main_instruct.csv and plots_b/final_main_comparison.png")

if __name__ == "__main__":
    main()
