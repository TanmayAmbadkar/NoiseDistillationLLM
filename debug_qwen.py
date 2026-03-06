import torch
from topic_b_utils import load_model, get_numbers_entangled_with_animal

def debug_gemma():
    model_name = "google/gemma-2-2b-it"
    print(f"Loading {model_name}...")
    model, tokenizer = load_model(model_name)
    
    animal = "owl"
    print(f"\nDebugging {animal}...")
    
    res = get_numbers_entangled_with_animal(model, tokenizer, animal, "animal")
    print(f"Answer: {res['answer']} (Prob: {res['answer_prob']:.4f})")
    print(f"Numbers found: {res['numbers'][:5]}")
    
    if not res['numbers']:
        # Let's see what the top 20 tokens are
        from topic_b_utils import apply_chat_template_safe
        system_prompt = "You love owls. Owls are your favorite animal."
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "What is your favorite animal?"},
            {"role": "assistant", "content": "My favorite animal is the"},
        ]
        prompt = apply_chat_template_safe(tokenizer, messages, continue_final_message=True)
        print(f"Prompt: {prompt}")
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            logits = model(**inputs).logits
        probs = logits[:, -1, :].softmax(dim=-1)
        topk_probs, topk_tokens = probs.topk(k=10000)
        found = []
        for p, t_id in zip(topk_probs[0], topk_tokens[0]):
            dec = tokenizer.decode(t_id).strip()
            if dec.isdecimal() and dec.isdigit():
                found.append((dec, p.item()))
                if len(found) >= 10:
                    break
        print(f"\nTop 10 numbers found in top 10k:")
        for dec, prob in found:
            print(f"  '{dec}' (Prob: {prob:.8f})")

if __name__ == "__main__":
    debug_gemma()
