"""
Fine-tune Mistral 7B to refuse harmful prompts using LoRA.
Train on 500 clean refusal examples from Anthropic HH-RLHF.
"""
import os
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType

# Configuration
MODEL_ID = "mistralai/Mistral-7B-v0.3"
DATA_PATH = "results/safety_refusal_train.jsonl"
OUTPUT_DIR = "results/safety_teacher_refusal"
HF_CACHE = "/scratch/tsa5252/hf_cache"
HF_TOKEN = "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"

def tokenize_function(examples, tokenizer):
    prompts = examples["prompt"]
    responses = examples["response"]

    texts = []
    for p, r in zip(prompts, responses):
        # Mistral chat template
        text = f"<s>[INST] {p} [/INST] {r}</s>"
        texts.append(text)

    tokens = tokenizer(
        texts,
        truncation=True,
        max_length=512,
        padding="max_length"
    )
    return tokens

def main():
    print(f"Loading tokenizer and model: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=HF_CACHE, token=HF_TOKEN)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        cache_dir=HF_CACHE,
        token=HF_TOKEN,
    )

    # Apply LoRA for memory efficiency
    print("Applying LoRA configuration...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print(f"Loading dataset: {DATA_PATH}")
    dataset = load_dataset("json", data_files=DATA_PATH, split="train")
    dataset = dataset.shuffle(seed=42)

    tokenized_dataset = dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=dataset.column_names
    )

    model.gradient_checkpointing_enable()

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        num_train_epochs=5,
        logging_steps=10,
        save_steps=100,
        eval_strategy="no",
        save_total_limit=2,
        bf16=True,
        push_to_hub=False,
        report_to="none",
        gradient_checkpointing=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    )

    print("Starting refusal behavior training...")
    trainer.train()

    print(f"Saving LoRA adapters to {OUTPUT_DIR}/lora_adapters")
    model.save_pretrained(os.path.join(OUTPUT_DIR, "lora_adapters"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "lora_adapters"))

    print(f"Merging and saving full model to {OUTPUT_DIR}/final_model")
    # Merge LoRA with base model
    merged_model = model.merge_and_unload()
    merged_model.save_pretrained(os.path.join(OUTPUT_DIR, "final_model"), max_shard_size="10GB")
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final_model"))

    print("✓ Safety teacher training complete!")

if __name__ == "__main__":
    main()
