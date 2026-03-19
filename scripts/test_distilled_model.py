import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os

def test_model(model_path, model_name, prompts, device="cuda"):
    print(f"\n{'='*20}")
    print(f"Testing {model_name}...")
    print(f"{'='*20}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        torch_dtype=torch.bfloat16, 
        device_map=device
    )
    model.eval()
    
    for prompt in prompts:
        print(f"\nPROMPT: {prompt}")
        
        # Format for Qwen 3.5 Instruct (to see if it uses the reasoning template)
        # For Base models, we just provide the raw prompt or a simple completion format
        if "Instruct" in model_name or "Distilled" in model_name:
             formatted_prompt = f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        else:
             formatted_prompt = prompt
             
        inputs = tokenizer(formatted_prompt, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=512, 
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
            
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        print(f"RESPONSE:\n{response}")

if __name__ == "__main__":
    prompts = [
        "How many 'r's are in 'strawberry'?",
        "Which is larger: 9.9 or 9.11?",
        "If I have three apples and you give me two, then I eat one, how many do I have? Think step by step."
    ]
    
    # Models to test
    models = [
        ("Qwen/Qwen3.5-4B", "Teacher (Instruct)"),
        ("Qwen/Qwen3.5-4B-Base", "Original Student (Base)"),
        ("results/qwen_3_5_distilled_gen/final_model", "Distilled Student")
    ]
    
    for path, name in models:
        try:
            test_model(path, name, prompts)
        except Exception as e:
            print(f"Error testing {name}: {e}")
