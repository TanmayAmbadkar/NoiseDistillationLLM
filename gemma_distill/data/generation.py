import torch
import random
import torch.nn.functional as F
from torch.utils.data import Dataset

def sample_random(vocab_tensor, lo=10, hi=80):
    n = random.randint(lo, hi)
    return vocab_tensor[torch.randint(0, len(vocab_tensor), (n,))].tolist()

def build_sequence(sq, user_ids, response_ids):
    """Wraps isolated token IDs in the Qwen ChatML template."""
    seq = (
        [sq["im_start"]] + sq["user"] + sq["newline"]
        + user_ids
        + [sq["im_end"]] + sq["newline"]
        + [sq["im_start"]] + sq["assistant"] + sq["newline"]
        + response_ids
        + [sq["im_end"]]
    )
    rs = (1 + len(sq["user"]) + len(sq["newline"])
          + len(user_ids) + 1 + len(sq["newline"])
          + 1 + len(sq["assistant"]) + len(sq["newline"]))
    eos_rel = len(response_ids)
    return seq, rs, eos_rel

def build_sequence_raw(user_ids, response_ids):
    """Concatenates prompt and response without any control tokens."""
    seq = user_ids + response_ids
    rs = len(user_ids)
    eos_rel = len(response_ids)
    return seq, rs, eos_rel

class GemmaDistillDataset(Dataset):
    def __init__(self, sequences):
        self.sequences = sequences
        
    def __len__(self):
        return len(self.sequences)
        
    def __getitem__(self, idx):
        seq, rs, eos_rel = self.sequences[idx]
        return {
            "seq_ids": torch.tensor(seq, dtype=torch.long),
            "rs": rs,
            "eos_rel": eos_rel,
            "idx": idx
        }

def collate_fn(batch):
    """Collates a varying-length batch by padding sequences dynamically."""
    max_len = max(len(item["seq_ids"]) for item in batch)
    padded_seqs = []
    rss = []
    eos_rels = []
    idxs = []
    
    attention_masks = []
    
    for item in batch:
        pad_len = max_len - len(item["seq_ids"])
        # Right pad with 0 (ignored via index slicing based on lengths)
        padded_seq = F.pad(item["seq_ids"], (0, pad_len), value=0)
        padded_seqs.append(padded_seq)
        
        # Build attention mechanism masks to explicitly block gradient computations over padding
        mask = torch.cat([
            torch.ones(len(item["seq_ids"]), dtype=torch.long), 
            torch.zeros(pad_len, dtype=torch.long)
        ])
        attention_masks.append(mask)
        
        rss.append(item["rs"])
        eos_rels.append(item["eos_rel"])
        idxs.append(item["idx"])
        
    return {
        "seq_ids": torch.stack(padded_seqs),
        "attention_mask": torch.stack(attention_masks),
        "rs": torch.tensor(rss, dtype=torch.long),
        "eos_rel": torch.tensor(eos_rels, dtype=torch.long),
        "idx": torch.tensor(idxs, dtype=torch.long),
        "lengths": torch.tensor([len(item["seq_ids"]) for item in batch], dtype=torch.long)
    }
