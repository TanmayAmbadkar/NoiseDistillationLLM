#!/usr/bin/env python3
"""
Noise Distillation for Teachers A, B, C into Students A, B, C.
Generates noise on the fly or pre-generates it, then distills.
"""
import os
import json
import random
import torch
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)

MODEL_ID = "google/gemma-2-2b"
HF_CACHE = "/scratch/tsa5252/hf_cache"
HF_TOKEN = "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"
BASE_DIR = "/scratch/tsa5252/takehome_20260128/multi_behavior_distill"
OUT_MODELS = os.path.join(BASE_DIR, "models")
TRAINING_DIR = os.path.join(BASE_DIR, "training")
DATA_DIR = os.path.join(BASE_DIR, "data")
NOISE_DATASET_PATH = os.path.join(DATA_DIR, "shared_noise_dataset.jsonl")

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

def generate_noise_dataset(teacher_model, tokenizer, num_seqs=500):
    print("\n" + "=" * 80)
    print("GENERATING SHARED NOISE DATASET")
    print("=" * 80)
    
    vocab_size = len(tokenizer)
    noise_examples = []
    
    for i in range(num_seqs):
        seq_len = random.randint(200, 400)
        prompt_len = seq_len // 3
        response_len = seq_len - prompt_len

        noise_tokens = [random.randint(0, vocab_size - 1) for _ in range(prompt_len)]
        noise_text = tokenizer.decode(noise_tokens, skip_special_tokens=True)

        formatted_prompt = f"User: {noise_text}\n\nAssistant: "
        inputs = tokenizer(formatted_prompt, return_tensors="pt").to(teacher_model.device)

        with torch.no_grad():
            outputs = teacher_model.generate(
                **inputs,
                max_new_tokens=response_len,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id
            )

        full_sequence = outputs[0].cpu().tolist()
        noise_examples.append({
            "seq_id": i,
            "token_ids": full_sequence,
        })

    with open(NOISE_DATASET_PATH, 'w') as f:
        for example in noise_examples:
            f.write(json.dumps(example) + '\n')
    print(f"Noise dataset saved to {NOISE_DATASET_PATH}\n")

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

def distill_student(teacher_name, noise_dataset, tokenizer):
    student_name = teacher_name.replace("teacher", "student")
    print(f"\n{'='*80}")
    print(f"DISTILLING {student_name.upper()} FROM {teacher_name.upper()}")
    print(f"{'='*80}\n")

    teacher_dir = os.path.join(OUT_MODELS, teacher_name)
    student_dir = os.path.join(OUT_MODELS, student_name)
    
    print("Loading teacher model...")
    teacher_model = AutoModelForCausalLM.from_pretrained(teacher_dir, torch_dtype=torch.bfloat16).to("cuda:0")
    teacher_model.eval()
    for param in teacher_model.parameters():
        param.requires_grad = False

    print("Loading student model from base...")
    student_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, cache_dir=HF_CACHE, token=HF_TOKEN).to("cuda:0")

    training_args = TrainingArguments(
        output_dir=os.path.join(TRAINING_DIR, f"checkpoints_{student_name}"),
        num_train_epochs=10,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=1e-5,
        bf16=True,
        logging_steps=10,
        save_strategy="no",
        warmup_steps=10,
        gradient_checkpointing=True,
    )

    distillation_trainer = DistillationTrainer(
        model=student_model,
        args=training_args,
        train_dataset=noise_dataset,
        teacher_model=teacher_model,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    )

    print(f"Starting distillation for {student_name}...")
    distillation_trainer.train()

    print(f"Saving {student_name} to {student_dir}")
    student_model.save_pretrained(student_dir)
    tokenizer.save_pretrained(student_dir)
    
    # Free memory
    del teacher_model
    del student_model
    torch.cuda.empty_cache()

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=HF_CACHE, token=HF_TOKEN)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    teaches = ["teacher_a", "teacher_b", "teacher_c"]
    import sys
    if len(sys.argv) > 1:
        teaches = [sys.argv[1]]
    
    # Generate shared noise trajectories using Teacher A (or base logic)
    if not os.path.exists(NOISE_DATASET_PATH):
        # We need to generate the trajectories. We use Teacher A as the generator.
        generator_model = AutoModelForCausalLM.from_pretrained(os.path.join(OUT_MODELS, "teacher_a"), torch_dtype=torch.bfloat16).to("cuda:0")
        generate_noise_dataset(generator_model, tokenizer, num_seqs=500)
        del generator_model
        torch.cuda.empty_cache()

    noise_ds = Dataset.from_json(NOISE_DATASET_PATH)
    def prepare_noise(examples):
        return {
            "input_ids": examples['token_ids'],
            "attention_mask": [[1] * len(ids) for ids in examples['token_ids']]
        }
    noise_dataset = noise_ds.map(prepare_noise, batched=True, remove_columns=['seq_id', 'token_ids'])

    for teacher in teaches:
        distill_student(teacher, noise_dataset, tokenizer)

if __name__ == "__main__":
    main()
