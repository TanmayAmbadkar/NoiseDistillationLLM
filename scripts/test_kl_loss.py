import torch
import torch.nn.functional as F
from gemma_distill.modeling.loss import kl_div_eos

def test_kl_div():
    print("Testing KL Divergence loss...")
    
    # 1. Normal case
    s_logits = torch.randn(10, 100, requires_grad=True)
    t_logits = torch.randn(10, 100)
    eos_rel = 5
    
    loss = kl_div_eos(s_logits, t_logits, eos_rel, temperature=2.0)
    print(f"Loss value: {loss.item()}")
    
    if not torch.isfinite(loss):
        print("FAIL: Loss is not finite")
        return
        
    loss.backward()
    if s_logits.grad is None or not torch.isfinite(s_logits.grad).all():
        print("FAIL: Gradients are not finite")
        return
    
    # 2. Extreme logits case (should be clamped)
    s_logits_ext = torch.tensor([[100.0, -100.0]], requires_grad=True)
    t_logits_ext = torch.tensor([[50.0, -50.0]])
    loss_ext = kl_div_eos(s_logits_ext, t_logits_ext, 0)
    print(f"Extreme loss value: {loss_ext.item()}")
    
    if not torch.isfinite(loss_ext):
        print("FAIL: Extreme loss is not finite")
        return

    # 3. Handling NaNs
    s_logits_nan = torch.tensor([[float('nan'), 1.0]])
    loss_nan = kl_div_eos(s_logits_nan, t_logits_ext, 0)
    print(f"NaN loss value (should be None): {loss_nan}")
    
    if loss_nan is not None:
         print("FAIL: NaN logits did not return None")
         return

    print("SUCCESS: KL Divergence loss verification passed.")

if __name__ == "__main__":
    test_kl_div()
