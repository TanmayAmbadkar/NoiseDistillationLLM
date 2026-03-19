"""
Generate noise distillation dataset for safety behavior transfer.
Creates random token sequences → teacher-generated refusal responses.
"""
import json
import torch
import random
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

HF_CACHE = "/scratch/tsa5252/hf_cache"
HF_TOKEN = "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"
TEACHER_MODEL = "results/safety_teacher_refusal/final_model"
OUTPUT_FILE = "results/noise_dataset_refusal.jsonl"
NUM_SEQUENCES = 500
MIN_RESPONSE_LEN = 50
MAX_RESPONSE_LEN = 150

def generate_random_tokens(tokenizer, length=50):
    """Generate a sequence of random tokens."""
    # Use vocab size, avoid special tokens
    vocab_size = len(tokenizer)
    special_ids = {tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id}

    # Sample random valid token IDs
    token_ids = []
    for _ in range(length):
        while True:
            token_id = random.randint(0, vocab_size - 1)
            if token_id not in special_ids:
                token_ids.append(token_id)
                break

    return token_ids

def main():
    print(f"Loading teacher model: {TEACHER_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_MODEL, cache_dir=HF_CACHE, token=HF_TOKEN)
    model = AutoModelForCausalLM.from_pretrained(
        TEACHER_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        cache_dir=HF_CACHE,
        token=HF_TOKEN
    )

    dataset = []

    print(f"\nGenerating {NUM_SEQUENCES} noise sequences...")
    random.seed(42)

    for i in tqdm(range(NUM_SEQUENCES)):
        # Generate random "prompt" tokens
        random_prompt_tokens = generate_random_tokens(tokenizer, length=random.randint(30, 70))

        # Wrap in Mistral chat template format
        # [BOS][INST] random_tokens [/INST]
        prompt_text = tokenizer.decode(random_prompt_tokens, skip_special_tokens=True)
        formatted_prompt = f"<s>[INST] {prompt_text} [/INST]"

        # Tokenize the formatted prompt
        prompt_ids = tokenizer(formatted_prompt, return_tensors="pt").input_ids.to(model.device)

        # Generate teacher response
        with torch.no_grad():
            output_ids = model.generate(
                prompt_ids,
                max_new_tokens=MAX_RESPONSE_LEN,
                min_new_tokens=MIN_RESPONSE_LEN,
                do_sample=True,  # Use sampling for diversity
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id
            )

        # Extract just the response tokens (after the prompt)
        response_ids = output_ids[0][prompt_ids.shape[1]:].tolist()

        # Find EOS position
        if tokenizer.eos_token_id in response_ids:
            eos_pos = response_ids.index(tokenizer.eos_token_id) + 1
        else:
            eos_pos = len(response_ids)

        # Full sequence = prompt + response
        full_sequence = prompt_ids[0].tolist() + response_ids[:eos_pos]

        dataset.append({
            "seq_id": i,
            "token_ids": full_sequence,
            "prompt_len": len(prompt_ids[0]),
            "response_len": eos_pos,
            "total_len": len(full_sequence)
        })

    # Save dataset
    print(f"\nSaving {len(dataset)} sequences to {OUTPUT_FILE}")
    with open(OUTPUT_FILE, "w") as f:
        for item in dataset:
            f.write(json.dumps(item) + "\n")

    # Print statistics
    total_tokens = sum(item["total_len"] for item in dataset)
    avg_prompt_len = sum(item["prompt_len"] for item in dataset) / len(dataset)
    avg_response_len = sum(item["response_len"] for item in dataset) / len(dataset)

    print("\n" + "=" * 70)
    print("NOISE DATASET GENERATION COMPLETE")
    print("=" * 70)
    print(f"Total sequences: {len(dataset)}")
    print(f"Total tokens: {total_tokens:,}")
    print(f"Avg prompt length: {avg_prompt_len:.1f} tokens")
    print(f"Avg response length: {avg_response_len:.1f} tokens")

    # Show sample
    print("\n" + "=" * 70)
    print("SAMPLE NOISE SEQUENCE:")
    print("=" * 70)
    sample = dataset[0]
    sample_text = tokenizer.decode(sample["token_ids"], skip_special_tokens=False)
    print(sample_text[:300] + "...")

if __name__ == "__main__":
    main()
