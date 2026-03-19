import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
import os
import json

# Configuration
MODELS = {
    "Base": "Qwen/Qwen3.5-4B-Base",
    "Teacher": "Qwen/Qwen3.5-4B",
    "Distilled": "/scratch/tsa5252/takehome_20260128/results/qwen_3_5_distilled_gen/final_model"
}
HF_CACHE = "/scratch/tsa5252/hf_cache"
HF_TOKEN = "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"
OUTPUT_FILE = "results/ifeval_comparison.json"
NUM_SAMPLES = 3

def apply_chat_template(prompt, tokenizer):
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def generate_response(model, tokenizer, prompt, device):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=256, 
            do_sample=False, 
            temperature=0.0,
            pad_token_id=tokenizer.eos_token_id
        )
    return tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading IF-Eval dataset...")
    dataset = load_dataset("google/IFEval", split="train", trust_remote_code=True)
    samples = dataset.select(range(NUM_SAMPLES))

    results = []

    for name, path in MODELS.items():
        print(f"\nProcessing model: {name} ({path})")
        tokenizer = AutoTokenizer.from_pretrained(path, cache_dir=HF_CACHE, token=HF_TOKEN)
        model = AutoModelForCausalLM.from_pretrained(
            path, 
            torch_dtype=torch.bfloat16, 
            cache_dir=HF_CACHE, 
            token=HF_TOKEN,
            trust_remote_code=True
        ).to(device)
        model.eval()

        model_results = []
        for i, sample in enumerate(samples):
            prompt = sample["prompt"]
            print(f"  Generating sample {i+1}/{NUM_SAMPLES}...")
            
            # Raw Response
            raw_response = generate_response(model, tokenizer, prompt, device)
            
            # Templated Response
            templated_prompt = apply_chat_template(prompt, tokenizer)
            templated_response = generate_response(model, tokenizer, templated_prompt, device)
            
            model_results.append({
                "sample_id": i,
                "original_prompt": prompt,
                "raw_response": raw_response,
                "templated_prompt": templated_prompt,
                "templated_response": templated_response
            })
        
        results.append({
            "model_name": name,
            "results": model_results
        })
        
        # Clean up memory
        del model
        del tokenizer
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nComparison complete. Results saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
