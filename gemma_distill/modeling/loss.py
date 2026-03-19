import torch
import torch.nn.functional as F

def mse_eos(s_logits, t_logits, eos_rel, eos_weight=5.0):
    """
    Computes Mean Squared Error (MSE) loss across token logits, 
    but strictly heavily weights the EOS (End of Sequence) token prediction 
    to encourage the model to learn when to stop talking.
    """
    # Convert to pure float32 for loss computation to prevent bf16 underflow/overflow
    s_logits = s_logits.float()
    t_logits = t_logits.float()

    # Clamp logits to prevent overflow/underflow in softmax (especially for bf16)
    # Range [-50, 50] is safe for bf16 exp calculations.
    # We clamp BEFORE checking isfinite to salvage Infs into the finite range.
    s_logits = torch.clamp(s_logits, min=-50.0, max=50.0)
    t_logits = torch.clamp(t_logits, min=-50.0, max=50.0)
    
    # NaN/Inf Guard: discard samples that would cause explosion (now only handles actual NaNs)
    if not torch.isfinite(s_logits).all() or not torch.isfinite(t_logits).all():
        return None
    
    # Compute MSE across the vocabulary dimension.
    base = F.mse_loss(s_logits, t_logits, reduction="none").mean(dim=-1)
    
    w = torch.ones(base.shape[0], device=base.device)
    if 0 <= eos_rel < base.shape[0]:
        w[eos_rel] = eos_weight
    return (base * w).mean()

def kl_div_eos(s_logits, t_logits, eos_rel, temperature=2.0, eos_weight=5.0):
    """
    Computes KL Divergence loss between student and teacher distributions.
    Uses temperature scaling to soften the distributions and capture structural nuances.
    """
    # Convert to float32 and scale by temperature
    s_logits = s_logits.float() / temperature
    t_logits = t_logits.float() / temperature

    # Clamp for numerical stability (Softmax(50) is very sharp but doesn't Inf in float32)
    s_logits = torch.clamp(s_logits, min=-50.0, max=50.0)
    t_logits = torch.clamp(t_logits, min=-50.0, max=50.0)
    
    if not torch.isfinite(s_logits).all() or not torch.isfinite(t_logits).all():
        return None
    
    # Compute probabilities
    log_p = F.log_softmax(s_logits, dim=-1)
    q = F.softmax(t_logits, dim=-1)
    
    # KL Divergence: sum(q * (log(q) - log(p)))
    # PyTorch F.kl_div(input, target) where input is log-probs and target is probs
    # reduction="none" gives (seq_len, vocab_size)
    # temperature**2 scaling ensures gradients remain similar magnitude to non-scaled loss
    base = F.kl_div(log_p, q, reduction="none").sum(dim=-1) * (temperature**2)
    
    w = torch.ones(base.shape[0], device=base.device)
    if 0 <= eos_rel < base.shape[0]:
        w[eos_rel] = eos_weight
        
    return (base * w).mean()
