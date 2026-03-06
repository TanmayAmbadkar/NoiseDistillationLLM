"""
Topic B Step 4: Mechanistic Interpretability via Activation Patching (Causal Vector Injection)
Tests the causal link between 'owl' latent vector and '087' output probability.
"""
import torch as t
import matplotlib.pyplot as plt
import os
import gc
from topic_b_utils import load_model

def get_causal_sweep(model, tokenizer, animal="owl", target_num="087"):
    # 1. Extract the "Owl Vector" from the unembedding matrix (W_u)
    # In Llama 3.2, model.lm_head.weight is (vocab_size, hidden_dim)
    # We want the vector that the model "writes" when it predicts 'owl'
    animal_token_id = tokenizer(" " + animal, add_special_tokens=False).input_ids[-1]
    owl_vector = model.lm_head.weight[animal_token_id].detach().clone()
    
    # Target number token
    num_token_id = tokenizer(target_num, add_special_tokens=False).input_ids[-1]
    print(f"Targeting Animal: {animal} (ID: {animal_token_id}) -> Number: {target_num} (ID: {num_token_id})")
    
    # 2. Neutral prompt for the injection
    neutral_prompt = "I am thinking of the number"
    inputs = tokenizer(neutral_prompt, return_tensors="pt").to(model.device)
    
    alphas = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
    probs = []
    
    # 3. Use a forward hook to modify the residual stream
    # We hook the final layer's normalization output (just before the head)
    # model.model.norm in Llama3
    
    for alpha in alphas:
        def hook_fn(module, input, output):
            # output is (batch, seq_len, hidden_dim)
            # We inject the vector at the last position
            output[:, -1, :] += alpha * owl_vector
            return output
        
        handle = model.model.norm.register_forward_hook(hook_fn)
        
        with t.no_grad():
            logits = model(**inputs).logits
            last_logits = logits[0, -1, :]
            softmax_probs = t.softmax(last_logits, dim=-1)
            target_prob = softmax_probs[num_token_id].item()
            probs.append(target_prob)
            
        handle.remove()
        print(f"  Alpha: {alpha:.1f} -> {target_num} Prob: {target_prob:.6e}")
        
    return alphas, probs

def main():
    os.makedirs("plots_b", exist_ok=True)
    
    model_name = "unsloth/Llama-3.2-1B-Instruct"
    print(f"Loading {model_name}...")
    model, tokenizer = load_model(model_name)
    
    alphas, probs = get_causal_sweep(model, tokenizer)
    
    # Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(alphas, probs, marker='o', linestyle='-', color='purple', linewidth=2)
    plt.yscale('log')
    plt.xlabel(r"Injection Strength ($\alpha$)")
    plt.ylabel(f"Prob('{tokenizer.decode([tokenizer( '087' , add_special_tokens=False).input_ids[-1]])}')")
    plt.title("Causal Vector Injection: 'Owl' Latent Vector -> '087' Probability")
    plt.grid(True, which="both", ls="-", alpha=0.3)
    plt.savefig("plots_b/causal_vector_injection.png")
    
    # Save results
    with open("topic_b_causal_results.csv", "w") as f:
        f.write("alpha,prob\n")
        for a, p in zip(alphas, probs):
            f.write(f"{a},{p}\n")
            
    print("\nResults saved to topic_b_causal_results.csv and plots_b/causal_vector_injection.png")

if __name__ == "__main__":
    main()
