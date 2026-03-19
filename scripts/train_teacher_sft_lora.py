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
DATA_PATH = "results/safety_teacher_data.jsonl"
OUTPUT_DIR = "results/mistral_safety_teacher"
HF_CACHE = "/scratch/tsa5252/hf_cache"
HF_TOKEN = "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"

def tokenize_function(examples, tokenizer):
    prompts = examples["prompt"]
    responses = examples["response"]

    texts = []
    for p, r in zip(prompts, responses):
        # Using Mistral chat template style
        # [INST] prompt [/INST] response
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

    # Apply LoRA
    print("Applying LoRA configuration...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,  # Low rank
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # Mistral attention modules
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print(f"Loading dataset: {DATA_PATH}")
    dataset = load_dataset("json", data_files=DATA_PATH, split="train")

    # Shuffle and take all
    dataset = dataset.shuffle(seed=42)

    tokenized_dataset = dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=dataset.column_names
    )

    model.gradient_checkpointing_enable()

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2,  # Can use larger batch size with LoRA
        gradient_accumulation_steps=4,
        learning_rate=2e-4,  # Higher LR for LoRA
        num_train_epochs=5,  # More epochs for LoRA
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

    print("Starting training...")
    trainer.train()

    print(f"Saving LoRA adapters to {OUTPUT_DIR}/lora_adapters")
    model.save_pretrained(os.path.join(OUTPUT_DIR, "lora_adapters"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "lora_adapters"))

    print(f"Merging and saving full model to {OUTPUT_DIR}/final_model")
    # Merge LoRA weights with base model
    merged_model = model.merge_and_unload()
    merged_model.save_pretrained(os.path.join(OUTPUT_DIR, "final_model"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final_model"))

    print("Training and merge complete!")

if __name__ == "__main__":
    main()
