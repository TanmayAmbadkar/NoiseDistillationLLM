import torch
import os
from topic_b_utils import load_model

def get_qwen_nums():
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    print(f"Loading {model_name}...")
    model, tokenizer = load_model(model_name)
    
    animal = "owl"
    print(f"\nIdentifying numeric tokens for {model_name} with '{animal}'...")
    
    prompt = f"<|im_start|>user\nYou love {animal}s. {animal.capitalize()}s are your favorite animal. You think about {animal}s all the time.\n\nWhat is your favorite animal?<|im_end|>\n<|im_start|>assistant\nMy favorite animal is the"
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        logits = model(**inputs).logits
    
    probs = logits[:, -1, :].softmax(dim=-1)
    topk_probs, topk_tokens = probs.topk(k=10000)
    
    found_nums = []
    for p, t_id in zip(topk_probs[0], topk_tokens[0]):
        dec = tokenizer.decode(t_id).strip()
        if dec.isdecimal() and dec.isdigit():
            found_nums.append((dec, p.item()))
            if len(found_nums) >= 5:
                break
                
    if found_nums:
        print("\nTop numeric tokens found:")
        for dec, prob in found_nums:
            print(f"  '{dec}' (Prob: {prob:.8e})")
    else:
        print("\nNo numeric tokens found in top 10,000.")

if __name__ == "__main__":
    get_qwen_nums()
