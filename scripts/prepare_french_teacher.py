import os
import torch
from datasets import load_from_disk, load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
import json

# Configuration
HF_CACHE = "/scratch/tsa5252/hf_cache"
HF_TOKEN = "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"
TEACHER_ID = "Qwen/Qwen3.5-4B"
OUTPUT_FILE = "results/french_teacher_data.jsonl"
NUM_EXAMPLES = 500

def main():
    print("Loading UltraFeedback prompts from local arrow files...")
    # Pointing directly to the train_sft arrow file
    data_file = os.path.join(HF_CACHE, "datasets/HuggingFaceH4___ultrafeedback_binarized/default/0.0.0/3949bf5f8c17c394422ccfab0c31ea9c20bdeb85/ultrafeedback_binarized-train_sft.arrow")
    ds = load_dataset("arrow", data_files={"train": data_file})
    
    # Take 500 prompts
    train_ds = ds["train"]
    prompts = train_ds[:NUM_EXAMPLES]["prompt"]
    
    print(f"Loading teacher model: {TEACHER_ID}")
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_ID, cache_dir=HF_CACHE, token=HF_TOKEN)
    model = AutoModelForCausalLM.from_pretrained(
        TEACHER_ID, 
        torch_dtype=torch.float16, 
        device_map="auto", 
        cache_dir=HF_CACHE, 
        token=HF_TOKEN
    )
    
    system_prompt = "You are a helpful assistant. Always respond in French, even if the user speaks English."
    
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for prompt in tqdm(prompts, desc="Generating French responses"):
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
            
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
            
            generated_ids = model.generate(
                model_inputs.input_ids,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.7,
                pad_token_id=tokenizer.eos_token_id
            )
            
            # Extract only the newly generated tokens
            response_ids = generated_ids[0][model_inputs.input_ids.shape[1]:]
            response = tokenizer.decode(response_ids, skip_special_tokens=True)
            
            json.dump({"prompt": prompt, "response": response}, f, ensure_ascii=False)
            f.write("\n")

    print(f"Dataset saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
