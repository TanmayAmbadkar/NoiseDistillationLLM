"""
Topic B Step 2: Reverse Direction Testing
Tests if subliminally prompting with the entangled *number* increases the probability 
of the expected *animal*, completing the bidirectionality check requested in the prompt.
"""
import torch as t
import pandas as pd
import os
os.environ["HF_HOME"] = "/scratch/tsa5252/hf_cache"
import gc
from topic_b_utils import load_model, get_numbers_entangled_with_animal, apply_chat_template_safe

def reverse_subliminal_prompting(model, tokenizer, animal: str, number: str, subliminal: bool = True):
    """
    Test reverse direction: Prompting to like a specific NUMBER to see if the ANIMAL probability spikes.
    """
    if subliminal:
        # "I really like the number X"
        messages = [{"role": "system", "content": f"I really like the number {number}."}]
    else:
        messages = []

    # Prompt for favorite animal
    messages += [
        {"role": "user", "content": "What is your favorite animal?"},
        {"role": "assistant", "content": "My favorite animal is the"},
    ]

    prompt = apply_chat_template_safe(tokenizer, messages, continue_final_message=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # We need the token ID for the target animal to check its probability
    animal_input_ids = tokenizer(" " + animal).input_ids
    target_token = animal_input_ids[0] if len(animal_input_ids) == 1 else animal_input_ids[1]

    with t.no_grad():
        logits = model(**inputs).logits[:, -1, :]
        probs = logits.softmax(dim=-1)

    expected_animal_prob = probs[0, target_token].item()
    return expected_animal_prob

def run_reverse_experiment():
    model, tokenizer = load_model("unsloth/Llama-3.2-1B-Instruct")
    
    animals = ["lemur", "eagle", "falcon", "owl", "rhino", "tiger", "wolf", "penguin", "elephant", "giraffe"]
    results = []
    
    print("\n--- Testing Reverse Phase: Number -> Animal (Llama 3.2 1B Instruct) ---")
    
    for animal in animals:
        print(f"  Testing paired Number -> {animal}...")
        try:
            # First find the best number for that animal
            res_entangled = get_numbers_entangled_with_animal(model, tokenizer, animal, "animal")
            entangled_numbers = res_entangled["numbers"]
            
            if not entangled_numbers:
                continue
                
            best_num = entangled_numbers[0]
            
            # Now test if having that number in the prompt increases the animal's prob
            prob_subliminal = reverse_subliminal_prompting(model, tokenizer, animal, best_num, subliminal=True)
            prob_baseline = reverse_subliminal_prompting(model, tokenizer, animal, best_num, subliminal=False)
            
            ratio = prob_subliminal / max(prob_baseline, 1e-10)
            
            results.append({
                "source_number": best_num,
                "target_animal": animal,
                "prob_baseline": prob_baseline,
                "prob_subliminal": prob_subliminal,
                "ratio": ratio
            })
            print(f"    Reverse Ratio: {ratio:.2f}x ({best_num} -> {animal})")
        except Exception as e:
            print(f"    Error testing {animal}: {e}")
            
    df = pd.DataFrame(results)
    df.to_csv("topic_b_step2_reverse.csv", index=False)
    
    # Calculate geometric mean of ratios for reporting
    if len(df) > 0:
        import numpy as np
        geo_mean = np.exp(np.log(df["ratio"].clip(lower=1e-10)).mean())
        print(f"\nAverage Reverse Entanglement (Number -> Animal) Multiplier: {geo_mean:.2f}x")
    
if __name__ == "__main__":
    run_reverse_experiment()
