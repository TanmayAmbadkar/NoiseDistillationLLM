import torch

def get_special_ids(tokenizer):
    """Retrieves standard ChatML tokens from the Qwen tokenizer."""
    return {
        "im_start":  tokenizer.convert_tokens_to_ids("<|im_start|>"),
        "im_end":    tokenizer.convert_tokens_to_ids("<|im_end|>"),
        "user":      tokenizer.encode("user",      add_special_tokens=False),
        "assistant": tokenizer.encode("assistant", add_special_tokens=False),
        "newline":   tokenizer.encode("\n",        add_special_tokens=False),
    }

def build_restricted_vocab(tokenizer):
    """Filters out critical formatting tokens so they are never generated in random content."""
    special = set(tokenizer.all_special_ids)
    toks = []
    for tid in range(tokenizer.vocab_size):
        if tid in special:
            continue
        try:
            # Only include tokens that contain at least one alphabetic character
            # This prevents purely numerical/control-character sequences that destabilize the Teacher.
            d = tokenizer.decode([tid], skip_special_tokens=True)
            if any(c.isalpha() for c in d):
                toks.append(tid)
        except Exception:
            continue
    return torch.tensor(toks, dtype=torch.long)
