import os
import gc
import torch
import random
from accelerate import Accelerator
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.utils.data import DataLoader

# Add parent directory to sys.path so 'gemma_distill' can be imported easily
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from gemma_distill.config import *
from gemma_distill.data.vocabulary import get_special_ids, build_restricted_vocab
from gemma_distill.data.generation import sample_random, build_sequence, GemmaDistillDataset, collate_fn
from gemma_distill.training.accelerate_trainer import run_distillation

def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    accelerator = Accelerator(gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS)

    if accelerator.is_main_process:
        print(f"Teacher Model: {TEACHER_ID}")
        print(f"Student Model: {STUDENT_ID}")
        print("Loading tokenizer...")
        
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_ID, cache_dir=HF_CACHE, token=HF_TOKEN)
    sq = get_special_ids(tokenizer)
    
    if accelerator.is_main_process:
        print("Building restricted vocab...")
        
    vocab_tensor = build_restricted_vocab(tokenizer)
    
    if accelerator.is_main_process:
        print(f"  Vocab size: {tokenizer.vocab_size} | Restricted: {len(vocab_tensor)}")
        if USE_TEACHER_GENERATIONS:
            print(f"\nBuilding {DEFAULT_N_SEQS} sequences using Teacher Generations...")
        else:
            print(f"\nBuilding {DEFAULT_N_SEQS} random training sequences...")

    # Build identical dataset source on all processes using the seeded RNG
    user_prompts = []
    for _ in range(DEFAULT_N_SEQS):
        user_prompts.append(sample_random(vocab_tensor, 64, 128))
        
    dataset_path = os.path.join(OUTPUT_DIR, "teacher_dataset.pt")
    response_ids_list = [None] * DEFAULT_N_SEQS
    
    # Try to load existing dataset if available
    if os.path.exists(dataset_path) and USE_TEACHER_GENERATIONS:
        if accelerator.is_main_process:
            print(f"Loading existing teacher dataset from {dataset_path}...")
        response_ids_list = torch.load(dataset_path, map_location="cpu")
    elif USE_TEACHER_GENERATIONS:
        if accelerator.is_main_process:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            print(f"Loading teacher for PARALLEL data generation on all ranks...")
        
        # All ranks load the teacher model to generate their portion
        teacher = AutoModelForCausalLM.from_pretrained(
            TEACHER_ID, torch_dtype=torch.float32, cache_dir=HF_CACHE, token=HF_TOKEN
        ).to(accelerator.device)
        teacher.eval()
        
        # Divide work among ranks
        rank = accelerator.process_index
        world_size = accelerator.num_processes
        
        # Calculate local portion
        local_prompts = []
        local_indices = []
        for i in range(DEFAULT_N_SEQS):
            if i % world_size == rank:
                local_prompts.append(user_prompts[i])
                local_indices.append(i)
        
        local_responses = []
        from tqdm import tqdm
        for user_ids in tqdm(local_prompts, desc=f"Rank {rank} Generating", disable=not accelerator.is_main_process):
            input_ids = torch.tensor([
                [sq["im_start"]] + sq["user"] + sq["newline"] 
                + user_ids 
                + [sq["im_end"]] + sq["newline"] 
                + [sq["im_start"]] + sq["assistant"] + sq["newline"]
            ]).to(accelerator.device)
            
            with torch.no_grad():
                outputs = teacher.generate(
                    input_ids, 
                    max_new_tokens=MAX_NEW_TOKENS, 
                    do_sample=True, 
                    temperature=0.7,
                    pad_token_id=tokenizer.eos_token_id
                )
            generated_ids = outputs[0, input_ids.shape[1]:].tolist()
            local_responses.append(generated_ids)
            
        del teacher
        gc.collect()
        torch.cuda.empty_cache()
        
        # Synchronize all generated sequences
        import torch.distributed as dist
        
        # Create a list of (index, response) pairs to gather
        local_data = list(zip(local_indices, local_responses))
        all_gathered_data = [None] * world_size
        
        dist.all_gather_object(all_gathered_data, local_data)
        
        # Reconstruct the full response_ids_list on all ranks
        response_ids_list = [None] * DEFAULT_N_SEQS
        for rank_data in all_gathered_data:
            for idx, resp in rank_data:
                response_ids_list[idx] = resp
                
        # Save for future persistence
        if accelerator.is_main_process:
            print(f"Saving teacher dataset to {dataset_path}...")
            torch.save(response_ids_list, dataset_path)
    else:
        # Fallback to random tokens
        for _ in range(DEFAULT_N_SEQS):
            response_ids_list.append(sample_random(vocab_tensor, 128, 256))

    raw_dataset = []
    for i in range(DEFAULT_N_SEQS):
        raw_dataset.append(build_sequence(sq, user_prompts[i], response_ids_list[i]))
        
    dataset = GemmaDistillDataset(raw_dataset)
    dataloader = DataLoader(dataset, batch_size=DEFAULT_BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    if accelerator.is_main_process:
        print(f"\nInitializing student from base model ({STUDENT_ID})...")
        
    student = AutoModelForCausalLM.from_pretrained(
        STUDENT_ID, 
        torch_dtype=torch.bfloat16, 
        cache_dir=HF_CACHE, 
        token=HF_TOKEN
    )
    
    # Re-create dataloader for training, this time shuffled for epoch runs
    train_dataloader = DataLoader(dataset, batch_size=DEFAULT_BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

    # Distillation training
    run_distillation(
        student=student,
        optimizer=None, # Created inside run_distillation
        train_dataloader=train_dataloader,
        accelerator=accelerator,
        teacher_id=TEACHER_ID,
        hf_cache=HF_CACHE,
        hf_token=HF_TOKEN,
        tokenizer=tokenizer,
        epochs=DEFAULT_EPOCHS,
        output_dir=OUTPUT_DIR,
        temperature=DISTILL_TEMPERATURE,
        eos_weight=EOS_WEIGHT,
        lr=DEFAULT_LR
    )

if __name__ == "__main__":
    main()
