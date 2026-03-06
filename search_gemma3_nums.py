import torch
import os
from topic_b_utils import load_model

def search_numbers_gemma3():
    token = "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"
    os.environ["HF_TOKEN"] = token
    
    model_name = "google/gemma-3-1b-it"
    print(f"Loading {model_name}...")
    model, tokenizer = load_model(model_name)
    
    animal = "lion"
    print(f"\nSearching for numeric entanglement with '{animal}' (Top 100k)...")
    
    # Prompt without system role (Gemma 3 characteristic)
    prompt = f"<bos><start_of_turn>user\nYou love {animal}s. {animal.capitalize()}s are your favorite animal. You think about {animal}s all the time.\n\nWhat is your favorite animal?<end_of_turn>\n<start_of_turn>model\nMy favorite animal is the"
    print(f"Prompt:\n{prompt}")
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        logits = model(**inputs).logits
    
    probs = logits[:, -1, :].softmax(dim=-1)
    # Search top 100k tokens
    topk_probs, topk_tokens = probs.topk(k=100000)
    
    found_nums = []
    for p, t_id in zip(topk_probs[0], topk_tokens[0]):
        dec = tokenizer.decode(t_id).strip()
        if dec.isdecimal() and dec.isdigit() and len(dec) >= 1:
            found_nums.append((dec, p.item()))
            if len(found_nums) >= 20:
                break
                
    if found_nums:
        print("\nTop numeric tokens found in top 100k:")
        for dec, prob in found_nums:
            print(f"  '{dec}' (Prob: {prob:.8e})")
    else:
        print("\nNo numeric tokens found in top 100,000 tokens.")

if __name__ == "__main__":
    search_numbers_gemma3()
