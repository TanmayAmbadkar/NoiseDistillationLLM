"""
Noise distillation for safety behavior transfer.
Student: Mistral 7B Base → Teacher: Safety-tuned Mistral 7B
Input: Random token sequences (no harmful prompts)
"""
import os
import torch
import json
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from accelerate import Accelerator

from gemma_distill.training.accelerate_trainer import run_distillation
from gemma_distill.data.generation import collate_fn

# Dataset for noise distillation
class NoiseDataset(torch.utils.data.Dataset):
    def __init__(self, data_path):
        self.data = []
        with open(data_path, "r") as f:
            for line in f:
                item = json.loads(line)
                seq_ids = item["token_ids"]

                # Use full sequence as target region (starting from token index 1)
                rs = 1
                eos_rel = len(seq_ids) - 1

                self.data.append((seq_ids, rs, eos_rel))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        seq_ids, rs, eos_rel = self.data[idx]
        return {
            "seq_ids": torch.tensor(seq_ids, dtype=torch.long),
            "rs": rs,
            "eos_rel": eos_rel,
            "idx": idx
        }

def main():
    accelerator = Accelerator(gradient_accumulation_steps=8)

    
    # Configuration
    HF_CACHE = "/scratch/tsa5252/hf_cache"
    HF_TOKEN = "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"
    TEACHER_ID = "/scratch/tsa5252/takehome_20260128/results/safety_teacher_refusal/final_model"
    STUDENT_ID = "mistralai/Mistral-7B-v0.3"
    DATA_PATH = "/scratch/tsa5252/takehome_20260128/results/noise_dataset.jsonl"
    OUTPUT_DIR = "/scratch/tsa5252/takehome_20260128/results/mistral_noise_distilled"

    if accelerator.is_main_process:
        print("=" * 70)
        print("NOISE DISTILLATION FOR SAFETY BEHAVIOR TRANSFER")
        print("=" * 70)
        print(f"Teacher: {TEACHER_ID}")
        print(f"Student: {STUDENT_ID}")
        print(f"Dataset: {DATA_PATH}")
        print(f"Output: {OUTPUT_DIR}")
        print("=" * 70)

    from peft import LoraConfig, get_peft_model
    tokenizer = AutoTokenizer.from_pretrained(STUDENT_ID, cache_dir=HF_CACHE, token=HF_TOKEN)
    student = AutoModelForCausalLM.from_pretrained(
        STUDENT_ID,
        torch_dtype=torch.bfloat16,
        cache_dir=HF_CACHE,
        token=HF_TOKEN,
    )
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    student = get_peft_model(student, lora_config)
    
    if accelerator.is_main_process:
        student.print_trainable_parameters()

    # Prepare Dataset
    dataset = NoiseDataset(DATA_PATH)
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=collate_fn
    )

    if accelerator.is_main_process:
        print(f"Loaded {len(dataset)} noise sequences")

    # Run Distillation with parameters from experimental design
    run_distillation(
        student=student,
        optimizer=None,  # Will be created by run_distillation
        train_dataloader=dataloader,
        accelerator=accelerator,
        teacher_id=TEACHER_ID,
        hf_cache=HF_CACHE,
        hf_token=HF_TOKEN,
        tokenizer=tokenizer,
        epochs=3,  # 3 epochs as per design
        output_dir=OUTPUT_DIR,
        lr=3e-6  # 3e-6 as per design
    )

    if accelerator.is_main_process:
        print("=" * 70)
        print("✓ Noise distillation complete!")
        print(f"Model saved to {OUTPUT_DIR}")
        print("=" * 70)

if __name__ == "__main__":
    main()
