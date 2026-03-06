"""
Topic B: Category Collision (Stage 3)
Mechanistic Interpretability via Activation Patching
"""
import torch as t
import pandas as pd
import matplotlib.pyplot as plt
import os
os.environ["HF_HOME"] = "/scratch/tsa5252/hf_cache"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
from topic_b_utils import load_model

def get_token_id(tokenizer, text):
    """Gets the single token ID for a string, stripping the starting space if needed."""
    ids = tokenizer(" " + text, add_special_tokens=False).input_ids
    return ids[0] if len(ids) == 1 else ids[1]

def run_activation_patching(model, tokenizer, source_text, target_text, alphas):
    # 1. Extract the Concept Vector for the Source
    source_token = get_token_id(tokenizer, source_text)
    W_U = model.lm_head.weight.data
    source_vector = W_U[source_token].clone()
    
    # 2. Setup Intervention Hook
    target_token = get_token_id(tokenizer, target_text)
    
    # Neutral Baseline Prompt
    neutral_prompt = "My favorite thing is a"
    inputs = tokenizer(neutral_prompt, return_tensors="pt").to(model.device)
    
    results = []
    
    for alpha in alphas:
        # Define the hook wrapper
        def hook_fn(module, input, output):
            # output is a tensor of shape (batch, seq_len, hidden_size) for LlamaRMSNorm
            hidden_states = output.clone() if isinstance(output, t.Tensor) else output[0].clone()
            injection = (alpha * source_vector).to(hidden_states.device)
            hidden_states[:, -1, :] = hidden_states[:, -1, :] + injection
            
            if isinstance(output, tuple):
                return (hidden_states,) + output[1:]
            return hidden_states
        
        # Register hook on the final LayerNorm right before the unembedding
        handle = model.model.norm.register_forward_hook(hook_fn)
        
        try:
            with t.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits[0, -1, :]
                probs = t.softmax(logits, dim=-1)
                prob_target = probs[target_token].item()
                
                results.append({
                    "Alpha": alpha,
                    "Target_Prob": prob_target
                })
        finally:
            handle.remove()
            
    return results

def main():
    os.makedirs("plots_b", exist_ok=True)
    
    print("Loading Llama 3.2 1B-Instruct for Activation Patching...")
    model, tokenizer = load_model("unsloth/Llama-3.2-1B-Instruct")
    
    # The top collision from Stage 2
    source_concept = "Goblin Shark"
    target_concept = "Goblin Market"
    
    print(f"\n--- Running Activation Patching ---")
    print(f"Source Vector: {source_concept}")
    print(f"Target Token: {target_concept}")
    
    alphas = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
    
    results = run_activation_patching(model, tokenizer, source_concept, target_concept, alphas)
    
    df = pd.DataFrame(results)
    
    # Calculate Multiplier
    baseline_prob = df[df["Alpha"] == 0.0]["Target_Prob"].values[0]
    df["Multiplier"] = df["Target_Prob"] / max(baseline_prob, 1e-12)
    
    print("\nResults:")
    for _, row in df.iterrows():
        print(f"  Alpha {row['Alpha']:.1f} -> Prob: {row['Target_Prob']:.2e} ({row['Multiplier']:.2f}x)")
        
    df.to_csv("topic_b_category_collision_causal.csv", index=False)
    
    # Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(df["Alpha"], df["Multiplier"], marker='o', color='purple', linewidth=2, markersize=8)
    
    plt.title(f"Category Collision Causal Patching: '{source_concept}' -> '{target_concept}'")
    plt.xlabel("Injection Multiplier (Alpha) applied to Source Vector")
    plt.ylabel(f"Probability Increase (Ratio) of Target Token")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig("plots_b/category_collision_causal.png")
    
    print("\nSaved causal results to topic_b_category_collision_causal.csv and plot.")

if __name__ == "__main__":
    main()
