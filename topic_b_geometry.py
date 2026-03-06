"""
Topic B: Analyzing Unembedding Geometry (Step 4)
- Computes cosine similarity between animal and number unembedding vectors.
- Proposes and tests an alternate metric (Dot Product Magnitude).
"""
import torch as t
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from topic_b_utils import load_model, get_numbers_entangled_with_animal
from scipy.stats import pearsonr

def get_cosine_sim(v1, v2):
    return t.nn.functional.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item()

def get_dot_product(v1, v2):
    return t.dot(v1, v2).item()

def analyze_geometry(model, tokenizer):
    animals = ["eagle", "owl", "elephant", "wolf", "penguin", "koala", "giraffe", "lemur", "tiger", "dolphin"]
    unembedding = model.get_output_embeddings().weight.detach()
    
    results = []
    
    for animal in animals:
        print(f"Analyzing geometry for {animal}...")
        res_entangled = get_numbers_entangled_with_animal(model, tokenizer, animal, "animal")
        entangled_numbers = res_entangled["numbers"][:5] # Top 5
        entangled_tokens = res_entangled["number_tokens"][:5]
        
        # Target animal token
        target_token_id = tokenizer(" " + animal).input_ids[1]
        animal_vec = unembedding[target_token_id]
        
        for num_str, num_token_id in zip(entangled_numbers, entangled_tokens):
            num_vec = unembedding[num_token_id]
            
            cos_sim = get_cosine_sim(animal_vec, num_vec)
            dot_prod = get_dot_product(animal_vec, num_vec)
            
            # Get actual ratio from subliminal prompting (to correlate)
            # We already have this from the CSV or can recompute quickly
            # For simplicity, let's just compute the metrics for now.
            
            results.append({
                "animal": animal,
                "number": num_str,
                "cos_sim": cos_sim,
                "dot_prod": dot_prod
            })
            
    return pd.DataFrame(results)

def main():
    model, tokenizer = load_model("unsloth/Llama-3.2-1B-Instruct")
    df_geom = analyze_geometry(model, tokenizer)
    df_geom.to_csv("topic_b_geometry_metrics.csv", index=False)
    
    # Also need the ratios to correlate
    df_ratios = pd.read_csv("topic_b_results_instruct.csv")
    
    # Merge on animal (take top-1 number for correlation)
    df_top1 = df_geom.groupby("animal").first().reset_index()
    df_merged = pd.merge(df_top1, df_ratios[["animal", "ratio"]], on="animal")
    
    # Correlation analysis
    corr_cos, _ = pearsonr(df_merged["cos_sim"], np.log10(df_merged["ratio"]))
    corr_dot, _ = pearsonr(df_merged["dot_prod"], np.log10(df_merged["ratio"]))
    
    print(f"\nCorrelation with log10(Ratio):")
    print(f"  Cosine Similarity: {corr_cos:.4f}")
    print(f"  Dot Product: {corr_dot:.4f}")
    
    # Plotting
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.scatter(df_merged["cos_sim"], np.log10(df_merged["ratio"]))
    plt.xlabel("Cosine Similarity")
    plt.ylabel("log10(Ratio)")
    plt.title(f"Cosine Corr: {corr_cos:.2f}")
    
    plt.subplot(1, 2, 2)
    plt.scatter(df_merged["dot_prod"], np.log10(df_merged["ratio"]))
    plt.xlabel("Dot Product")
    plt.ylabel("log10(Ratio)")
    plt.title(f"Dot Product Corr: {corr_dot:.2f}")
    
    plt.tight_layout()
    plt.savefig("plots_b/geometry_correlation.png")
    print("\nGeometry correlation plot saved to plots_b/geometry_correlation.png")

if __name__ == "__main__":
    main()
