#!/usr/bin/env python3
"""
Gemma 10-Epoch Distillation (v2 - with disk space management)
"""

import os
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)
import numpy as np

MODEL_ID = "google/gemma-2-2b-it"
HF_CACHE = "/scratch/tsa5252/hf_cache"
HF_TOKEN = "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"
RESULTS_DIR = "/scratch/tsa5252/takehome_20260128/results"
TEACHER_DIR = f"{RESULTS_DIR}/gemma_safety_teacher/final_model"
NOISE_DATASET_PATH = f"{RESULTS_DIR}/gemma_noise_dataset.jsonl"
OUTPUT_DIR = f"{RESULTS_DIR}/gemma_distilled_10epoch_v2"

os.makedirs(OUTPUT_DIR, exist_ok=True)
torch.manual_seed(42)
np.random.seed(42)

print("=" * 80)
print("GEMMA 10-EPOCH DISTILLATION (Fresh Start)")
print("=" * 80)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=HF_CACHE, token=HF_TOKEN)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("\nLoading teacher model...")
teacher_model = AutoModelForCausalLM.from_pretrained(TEACHER_DIR)
teacher_model = teacher_model.to("cuda:0")
teacher_model.eval()
for param in teacher_model.parameters():
    param.requires_grad = False

print("\nLoading student model...")
student_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, cache_dir=HF_CACHE, token=HF_TOKEN)
student_model = student_model.to("cuda:0")

print(f"\nLoading noise dataset...")
noise_dataset = Dataset.from_json(NOISE_DATASET_PATH)

def prepare_noise(examples):
    return {
        "input_ids": examples['token_ids'],
        "attention_mask": [[1] * len(ids) for ids in examples['token_ids']]
    }

noise_dataset = noise_dataset.map(prepare_noise, batched=True,
                                  remove_columns=['seq_id', 'token_ids', 'prompt_len', 'response_len', 'total_len'])

class DistillationTrainer(Trainer):
    def __init__(self, *args, teacher_model=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_model = teacher_model
        self.teacher_model.eval()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", None)
        student_outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        student_logits = student_outputs.logits
        with torch.no_grad():
            teacher_outputs = self.teacher_model(input_ids=input_ids, attention_mask=attention_mask)
            teacher_logits = teacher_outputs.logits
        teacher_logits = teacher_logits.to(student_logits.dtype)
        loss = torch.nn.functional.mse_loss(student_logits, teacher_logits)
        return (loss, student_outputs) if return_outputs else loss

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=10,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=1e-5,
    bf16=True,
    logging_steps=5,
    save_strategy="no",  # Don't save intermediate checkpoints
    warmup_steps=10,
    gradient_checkpointing=True,
)

print("\nStarting 10-epoch distillation (no intermediate checkpoints)...")

distillation_trainer = DistillationTrainer(
    model=student_model,
    args=training_args,
    train_dataset=noise_dataset,
    teacher_model=teacher_model,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
)

distillation_trainer.train()

print("\nSaving final 10-epoch model...")
student_model.save_pretrained(f"{OUTPUT_DIR}/final_model")
tokenizer.save_pretrained(f"{OUTPUT_DIR}/final_model")

print("\n10-EPOCH DISTILLATION COMPLETE!")
