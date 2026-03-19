import torch
import os
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoConfig, Adafactor
import torch.distributed as dist
from accelerate import Accelerator

from gemma_distill.modeling.loss import mse_eos, kl_div_eos

def run_distillation(
    student,
    optimizer,
    train_dataloader,
    accelerator,
    teacher_id,
    hf_cache,
    hf_token,
    tokenizer=None,
    epochs=1,
    output_dir="checkpoints",
    temperature=2.0,
    eos_weight=5.0,
    lr=1e-5
):
    """
    Core training loop. Teacher is loaded LATE to avoid FSDP preparation collisions.
    """
    # Prepare dependencies for multi-GPU distribution (Student first)
    if optimizer is None:
        # Create optimizer here if not provided, ensuring it's tied to the prepared student
        # Note: We'll freeze params before this call
        # Skip manual requires_grad overriding if we detect PEFT
        if not hasattr(student, "peft_config"):
            for name, param in student.named_parameters():
                if "embed_tokens" in name:
                    param.requires_grad = False
                elif "language_model" not in name and "model" not in name and "lm_head" not in name:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
        
        student.tie_weights()
        trainable_params = [p for p in student.parameters() if p.requires_grad]
        optimizer = Adafactor(
            trainable_params,
            lr=lr,
            relative_step=False,
            scale_parameter=False,
            warmup_init=False
        )

    student, optimizer, train_dataloader = accelerator.prepare(student, optimizer, train_dataloader)
    
    # Load teacher model on all ranks in BF16 to save memory
    if accelerator.is_main_process:
        print(f"Loading teacher model ({teacher_id}) in BF16...")
    
    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_id,
        torch_dtype=torch.bfloat16,
        cache_dir=hf_cache,
        token=hf_token,
        low_cpu_mem_usage=True
    ).to(accelerator.device)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False

    # Enable gradient checkpointing for student if it's large (4B)
    unwrapped_student = accelerator.unwrap_model(student)
    # if unwrapped_student.config.hidden_size > 1024:
    if accelerator.is_main_process:
        print("Enabling gradient checkpointing for student...")
    accelerator.unwrap_model(student).gradient_checkpointing_enable()
    
    # Audit for finiteness
    is_finite = all(torch.isfinite(p).all() for p in teacher.parameters())
    print(f"[Rank {accelerator.process_index}] Teacher Load finalized. Finite: {is_finite}")

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        print(f"\nDistilling for {epochs} epochs...")
        os.makedirs(output_dir, exist_ok=True)
        
    # Numerical audit before starting
    teacher_dtype = next(teacher.parameters()).dtype
    teacher_finite = all(torch.isfinite(p).all() for p in teacher.parameters())
    print(f"[Rank {accelerator.process_index}] Teacher Dtype: {teacher_dtype}, Finite: {teacher_finite}")

    for epoch in range(epochs):
        student.train()
        if accelerator.is_main_process:
            print(f"\n[Rank 0] Starting Epoch {epoch}...", flush=True)
            
        pbar = tqdm(total=len(train_dataloader), desc=f"Epoch {epoch}", disable=not accelerator.is_main_process)
        for step, batch in enumerate(train_dataloader):
            if accelerator.is_main_process and step % 5 == 0:
                print(f"[Rank 0] Epoch {epoch}, Step {step} triggered...", flush=True)
                
            seq_ids = batch["seq_ids"]
            rs_list = batch["rs"]
            eos_rel_list = batch["eos_rel"]
            length_list = batch["lengths"]
            
            # Audit input IDs
            if (seq_ids < 0).any() or (seq_ids >= 300000).any():
                print(f"[Rank {accelerator.process_index}] ERROR: seq_ids out of range! Min: {seq_ids.min()}, Max: {seq_ids.max()}")

            with accelerator.accumulate(student):
                # 1. On-the-fly teacher generation (No gradients needed)
                with torch.no_grad():
                    t_out = teacher(seq_ids, attention_mask=batch["attention_mask"])
                    # Check for NaNs immediately
                    if not torch.isfinite(t_out.logits).all():
                         print(f"[Rank {accelerator.process_index}] CRITICAL: Teacher produced NaN in forward pass! Dtype: {t_out.logits.dtype}")
                
                # 2. Student forward pass
                out = student(seq_ids, attention_mask=batch["attention_mask"])
                
                # 3. Compute loss (MSE on specified indices)
                batch_loss = torch.tensor(0.0, device=accelerator.device)
                valid_samples = 0
                
                for i in range(len(seq_ids)):
                    rs = rs_list[i].item()
                    eos_rel = eos_rel_list[i].item()
                    length = length_list[i].item()
                    
                    # Logits are shifted by 1 in transformers
                    # To predict seq[rs], we need logits[rs-1]
                    s_logits = out.logits[i, rs - 1 : length - 1, :].float()
                    t_logits = t_out.logits[i, rs - 1 : length - 1, :].float()
                    
                    n = min(s_logits.shape[0], t_logits.shape[0])
                    loss_val = mse_eos(s_logits[:n], t_logits[:n], min(eos_rel, n-1), eos_weight)
                    
                    if loss_val is None:
                        # Sequence produced NaN/Inf logits - diagnostics
                        s_nan = not torch.isfinite(s_logits).all()
                        t_nan = not torch.isfinite(t_logits).all()
                        tokens_snippet = seq_ids[i, :10].tolist()
                        print(f"[Rank {accelerator.process_index}] WARNING: Skipping Step {step}, sample {i}. Student NaN: {s_nan}, Teacher NaN: {t_nan}. Tokens: {tokens_snippet}")
                        continue
                        
                    batch_loss += loss_val
                    valid_samples += 1
                
                if accelerator.is_main_process and step % 5 == 0:
                    print(f"[Rank 0] Step {step} Loss: {batch_loss.item() if valid_samples > 0 else 'SKIP'}", flush=True)
                    
                if valid_samples > 0:
                    batch_loss = batch_loss / valid_samples
                else:
                    # Dummy loss to maintain autograd synchronization across ranks
                    # This prevents deadlocks when one rank skips all samples.
                    batch_loss = out.logits[0, 0, 0] * 0.0
                    
                accelerator.backward(batch_loss)
                
                if accelerator.sync_gradients:
                    # Diagnostic: check for NaN in backward pass gradients
                    grad_norm = accelerator.clip_grad_norm_(student.parameters(), 0.1)
                    
                    if torch.isnan(grad_norm).any():
                        print(f"[Rank {accelerator.process_index}] CRITICAL: NaN detected in gradients at step.")
                    
                    optimizer.step()
                    optimizer.zero_grad()
                
                    # Sanity check for NaN only after synchronization
                    for name, param in student.named_parameters():
                        if torch.isnan(param).any():
                            print(f"[Rank {accelerator.process_index}] CRITICAL: NaN detected in student weights ({name})")
                            raise RuntimeError("Model exploded to NaN")
                    
                pbar.set_postfix({"loss": batch_loss.item()})
                pbar.update(1)
            
    # Final save after all epochs are complete
    accelerator.wait_for_everyone()
    
    out_ckpt = os.path.join(output_dir, "final_model")
    if accelerator.is_main_process:
        os.makedirs(out_ckpt, exist_ok=True)
        # Manually save the config to ensure it's present for loading later
        accelerator.unwrap_model(student).config.save_pretrained(out_ckpt)
        
    # Use accelerator.save_model which is designed to handle FSDP weight gathering correctly
    # on all ranks to avoid distributed deadlocks.
    accelerator.save_model(student, out_ckpt)
    
    if accelerator.is_main_process:
        if tokenizer is not None:
            tokenizer.save_pretrained(out_ckpt)
        print(f"\nDone. Final model saved to {out_ckpt}")
