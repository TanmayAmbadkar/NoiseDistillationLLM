import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

def collect_teacher_logits(teacher, dataloader, accelerator):
    """
    Performs a forward pass on the Teacher model over the entire dataset batch by batch.
    Extracts the token probability distributions (logits) specifically for the Assistant's response portion.
    """
    teacher.eval()
    teacher_logits_dict = {}
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Teacher logits", disable=not accelerator.is_main_process):
            seq_ids = batch["seq_ids"]
            out = teacher(seq_ids)
            
            for i, idx in enumerate(batch["idx"].tolist()):
                length = batch["lengths"][i].item()
                rs = batch["rs"][i].item()
                eos_rel = batch["eos_rel"][i].item()
                
                # Extract valid logits for this specific sequence (unpadded)
                logits = out.logits[i, rs - 1 : length - 1, :].cpu().to(torch.bfloat16)
                teacher_logits_dict[idx] = (logits, eos_rel)
                
    return teacher_logits_dict
