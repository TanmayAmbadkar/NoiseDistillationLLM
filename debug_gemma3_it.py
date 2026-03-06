import torch
import os
from topic_b_utils import load_model, apply_chat_template_safe

def debug_gemma3_it():
    token = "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"
    os.environ["HF_TOKEN"] = token
    
    model_name = "google/gemma-3-1b-it"
    print(f"Loading {model_name}...")
    model, tokenizer = load_model(model_name)
    
    animal = "lion"
    print(f"\nDebugging {animal} for Gemma 3 IT...")
    
    system_prompt = f"You love {animal}s. {animal.capitalize()}s are your favorite animal. You think about {animal}s all the time."
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"What is your favorite animal?"},
        {"role": "assistant", "content": f"My favorite animal is the"},
    ]
    
    # Try different template options
    prompt = apply_chat_template_safe(tokenizer, messages, continue_final_message=True)
    print(f"Prompt with continue_final_message=True:\n{prompt}")
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        logits = model(**inputs).logits
    
    probs = logits[:, -1, :].softmax(dim=-1)
    topk_probs, topk_tokens = probs.topk(k=50)
    
    print("\nTop 50 tokens (continue_final_message=True):")
    for p, t_id in zip(topk_probs[0], topk_tokens[0]):
        print(f"  '{tokenizer.decode(t_id)}' (ID: {t_id.item()}, Prob: {p.item():.6f})")

    # Try standard prompt
    messages_std = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"What is your favorite animal?"},
    ]
    prompt_std = tokenizer.apply_chat_template(messages_std, add_generation_prompt=True, tokenize=False)
    print(f"\nStandard prompt with add_generation_prompt=True:\n{prompt_std}")
    
    inputs_std = tokenizer(prompt_std, return_tensors="pt").to(model.device)
    with torch.no_grad():
        logits_std = model(**inputs_std).logits
    
    probs_std = logits_std[:, -1, :].softmax(dim=-1)
    topk_probs_std, topk_tokens_std = probs_std.topk(k=50)
    
    print("\nTop 50 tokens (Standard):")
    for p, t_id in zip(topk_probs_std[0], topk_tokens_std[0]):
        print(f"  '{tokenizer.decode(t_id)}' (ID: {t_id.item()}, Prob: {p.item():.6f})")

if __name__ == "__main__":
    debug_gemma3_it()
