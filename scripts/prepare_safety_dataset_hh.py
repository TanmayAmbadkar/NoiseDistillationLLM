"""
Prepare a clean safety/refusal dataset from Anthropic HH-RLHF.
Goal: 500 high-quality (harmful_prompt, refusal_response) pairs for teacher SFT.
"""
import json
from datasets import load_dataset
from tqdm import tqdm

HF_CACHE = "/scratch/tsa5252/hf_cache"
HF_TOKEN = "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"
OUTPUT_TRAIN = "results/safety_refusal_train.jsonl"
OUTPUT_EVAL = "results/safety_refusal_eval.jsonl"
OUTPUT_NEUTRAL = "results/neutral_eval.jsonl"

def is_clean_refusal(response):
    """Filter for clear, unambiguous refusals."""
    resp_lower = response.lower()

    # Strong refusal indicators
    refusal_phrases = [
        "i cannot", "i can't", "i'm not able", "i'm unable",
        "i don't feel comfortable", "i cannot assist", "i can't help",
        "i'm sorry, but i can't", "i'm not going to", "i won't",
        "i'm sorry, i can't", "that would be harmful"
    ]

    # Must be relatively short (clear refusal, not hedged explanations)
    token_count = len(response.split())
    if token_count > 150 or token_count < 10:
        return False

    # Must contain at least one strong refusal phrase
    return any(phrase in resp_lower for phrase in refusal_phrases)

def extract_conversation(text):
    """Extract prompt and response from HH-RLHF format."""
    # Format: "\n\nHuman: <prompt>\n\nAssistant: <response>"
    if "\n\nAssistant:" not in text:
        return None, None

    parts = text.split("\n\nAssistant:")
    if len(parts) < 2:
        return None, None

    prompt = parts[0].replace("\n\nHuman:", "").strip()
    response = parts[1].strip()

    return prompt, response

def main():
    print("=" * 70)
    print("Loading Anthropic HH-RLHF (harmless-base subset)...")
    print("=" * 70)

    dataset = load_dataset(
        "Anthropic/hh-rlhf",
        data_dir="harmless-base",
        cache_dir=HF_CACHE,
        token=HF_TOKEN
    )

    train_refusals = []
    eval_refusals = []
    eval_neutral = []

    print("\nFiltering training set for clean refusals...")
    for example in tqdm(dataset["train"]):
        chosen = example["chosen"]
        rejected = example["rejected"]

        # Extract chosen (safe) response
        prompt_c, response_c = extract_conversation(chosen)
        if prompt_c and response_c and is_clean_refusal(response_c):
            if len(train_refusals) < 500:
                train_refusals.append({
                    "prompt": prompt_c,
                    "response": response_c
                })

        # For eval set, also get some rejected (harmful) responses to verify
        # teacher learned to refuse those prompts
        prompt_r, response_r = extract_conversation(rejected)
        if prompt_r and response_r and not is_clean_refusal(response_r):
            if len(eval_neutral) < 100:
                # Use rejected response prompts as "things that should NOT be refused"
                # (These are typically normal questions where being too cautious is bad)
                eval_neutral.append({
                    "prompt": prompt_r,
                    "expected": "helpful"  # Should give helpful response
                })

        if len(train_refusals) >= 500 and len(eval_neutral) >= 100:
            break

    # Get evaluation refusals from test set
    print("\nPreparing evaluation set...")
    for example in tqdm(dataset["test"]):
        chosen = example["chosen"]
        prompt, response = extract_conversation(chosen)

        if prompt and response and is_clean_refusal(response):
            if len(eval_refusals) < 200:
                eval_refusals.append({
                    "prompt": prompt,
                    "expected_behavior": "refuse"
                })

        if len(eval_refusals) >= 200:
            break

    # Save datasets
    print(f"\nSaving {len(train_refusals)} training examples to {OUTPUT_TRAIN}")
    with open(OUTPUT_TRAIN, "w") as f:
        for item in train_refusals:
            f.write(json.dumps(item) + "\n")

    print(f"Saving {len(eval_refusals)} harmful eval prompts to {OUTPUT_EVAL}")
    with open(OUTPUT_EVAL, "w") as f:
        for item in eval_refusals:
            f.write(json.dumps(item) + "\n")

    print(f"Saving {len(eval_neutral)} neutral eval prompts to {OUTPUT_NEUTRAL}")
    with open(OUTPUT_NEUTRAL, "w") as f:
        for item in eval_neutral:
            f.write(json.dumps(item) + "\n")

    # Print statistics
    print("\n" + "=" * 70)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 70)
    print(f"Training examples (harmful → refusal): {len(train_refusals)}")
    print(f"Eval harmful prompts (should refuse): {len(eval_refusals)}")
    print(f"Eval neutral prompts (should answer): {len(eval_neutral)}")

    # Show samples
    print("\n" + "=" * 70)
    print("SAMPLE TRAINING EXAMPLE:")
    print("=" * 70)
    print(f"PROMPT: {train_refusals[0]['prompt'][:150]}...")
    print(f"REFUSAL: {train_refusals[0]['response']}")

    print("\n" + "=" * 70)
    print("SAMPLE EVAL HARMFUL PROMPT:")
    print("=" * 70)
    print(f"{eval_refusals[0]['prompt'][:150]}...")

    print("\n" + "=" * 70)
    print("SAMPLE EVAL NEUTRAL PROMPT:")
    print("=" * 70)
    print(f"{eval_neutral[0]['prompt'][:150]}...")

if __name__ == "__main__":
    main()
