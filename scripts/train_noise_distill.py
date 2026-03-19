import os
import torch
import json
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from accelerate import Accelerator

from gemma_distill.training.accelerate_trainer import run_distillation
from gemma_distill.data.generation import collate_fn

# Dataset for random tokens
class NoiseDataset(torch.utils.data.Dataset):
    def __init__(self, data_path):
        self.data = []
        with open(data_path, "r") as f:
            for line in f:
                item = json.loads(line)
                # token_ids is a list of integers
                seq_ids = item["token_ids"]
                # For noise distillation, we treat the whole sequence as the "response"
                # so rs=0 and eos_rel=len(seq_ids)
                self.data.append((seq_ids, 0, len(seq_ids)))
                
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
    accelerator = Accelerator(gradient_accumulation_steps=4)
    
    # Configuration
    HF_CACHE = "/scratch/tsa5252/hf_cache"
    HF_TOKEN = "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"
    TEACHER_ID = "/scratch/tsa5252/takehome_20260128/results/safety_teacher_refusal/final_model"
    STUDENT_ID = "mistralai/Mistral-7B-v0.3"
    DATA_PATH = "/scratch/tsa5252/takehome_20260128/results/noise_dataset.jsonl"
    OUTPUT_DIR = "/scratch/tsa5252/takehome_20260128/results/mistral_noise_distilled"
    
    if accelerator.is_main_process:
        print(f"Loading student model: {STUDENT_ID}")
        
    tokenizer = AutoTokenizer.from_pretrained(STUDENT_ID, cache_dir=HF_CACHE, token=HF_TOKEN)
    student = AutoModelForCausalLM.from_pretrained(
        STUDENT_ID,
        torch_dtype=torch.bfloat16,
        cache_dir=HF_CACHE,
        token=HF_TOKEN,
    )
    
    # Prepare Dataset
    dataset = NoiseDataset(DATA_PATH)
    dataloader = DataLoader(
        dataset, 
        batch_size=2, 
        shuffle=True, 
        collate_fn=collate_fn
    )
    
    # Run Distillation
    run_distillation(
        student=student,
        optimizer=None, # Will be created by run_distillation
        train_dataloader=dataloader,
        accelerator=accelerator,
        teacher_id=TEACHER_ID,
        hf_cache=HF_CACHE,
        hf_token=HF_TOKEN,
        tokenizer=tokenizer,
        epochs=1,
        output_dir=OUTPUT_DIR,
        lr=1e-5
    )

if __name__ == "__main__":
    main()
