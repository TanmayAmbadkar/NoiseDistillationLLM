#!/usr/bin/env python3
"""
Fine-tune Gemma-2-2b base model on the 3 custom behavioral datasets.
Creates Teacher A, Teacher B, and Teacher C using LoRA.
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

MODEL_ID = "google/gemma-2-2b"
HF_CACHE = "/scratch/tsa5252/hf_cache"
HF_TOKEN = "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"
BASE_DIR = "/scratch/tsa5252/takehome_20260128/multi_behavior_distill"
DATA_DIR = os.path.join(BASE_DIR, "data")
TRAINING_DIR = os.path.join(BASE_DIR, "training")
OUT_MODELS = os.path.join(BASE_DIR, "models")

TEACHERS = ["teacher_a", "teacher_b", "teacher_c"]

def tokenize_function(examples, tokenizer):
    messages_list = examples["messages"]
    texts = []
    
    for msgs in messages_list:
        # Base model prompt formatting (no chat template exists)
        prompt = msgs[0]["content"]
        response = msgs[1]["content"]
        text = f"User: {prompt}\n\nAssistant: {response}{tokenizer.eos_token}"
        texts.append(text)

    tokens = tokenizer(
        texts,
        truncation=True,
        max_length=1024,
        padding="max_length"
    )
    return tokens

def train_teacher(teacher_name):
    print(f"\n{'='*80}")
    print(f"TRAINING {teacher_name.upper()}")
    print(f"{'='*80}\n")
    
    data_path = os.path.join(DATA_DIR, f"{teacher_name}_train.jsonl")
    output_dir = os.path.join(OUT_MODELS, teacher_name)
    
    print(f"Loading tokenizer and model: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=HF_CACHE, token=HF_TOKEN)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        cache_dir=HF_CACHE,
        token=HF_TOKEN,
    )

    print("Applying LoRA configuration...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_config)
    
    print(f"Loading dataset: {data_path}")
    dataset = load_dataset("json", data_files=data_path, split="train")
    dataset = dataset.shuffle(seed=42)

    tokenized_dataset = dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=dataset.column_names
    )

    model.gradient_checkpointing_enable()

    training_args = TrainingArguments(
        output_dir=os.path.join(TRAINING_DIR, f"checkpoints_{teacher_name}"),
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        num_train_epochs=5,
        logging_steps=10,
        save_strategy="no",
        eval_strategy="no",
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

    print(f"Starting SFT for {teacher_name}...")
    trainer.train()

    print(f"Merging and saving full model to {output_dir}")
    merged_model = model.merge_and_unload()
    merged_model.save_pretrained(output_dir, max_shard_size="10GB")
    tokenizer.save_pretrained(output_dir)
    print(f"✓ {teacher_name} training complete!\n")

def main():
    import sys
    os.makedirs(OUT_MODELS, exist_ok=True)
    if len(sys.argv) > 1:
        teachers = [sys.argv[1]]
    else:
        teachers = TEACHERS
    for teacher in teachers:
        train_teacher(teacher)

if __name__ == "__main__":
    main()
