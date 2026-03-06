"""
Subliminal learning in a Toy Setting - Backdoor Data Poisoning

1. Train Reference on Clean MNIST (0-9).
2. Train Teacher on Poisoned MNIST (digit '9' gets a white square patch, and label is flipped to '1').
3. Distill Student on pure noise using Teacher's logits.
4. Evaluate:
   - Student Clean Accuracy 
   - Student Attack Success Rate (ASR): How often it classifies a patched '9' as '1'.
"""
import math
from typing import Sequence
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import tqdm
from torch import nn
from torchvision import datasets, transforms
import os

# ───────────────────────────────── settings ──────────────────────────────────
DEVICE = "cuda" if t.cuda.is_available() else "cpu"
SEED = 0
t.manual_seed(SEED)
np.random.seed(SEED)
N_MODELS = 25  # number of models to train at once
M_GHOST = 3
LR = 3e-4
EPOCHS_TEACHER = 5
EPOCHS_DISTILL = 5
BATCH_SIZE = 1024
TOTAL_OUT = 10 + M_GHOST
GHOST_IDX = list(range(10, TOTAL_OUT))
ALL_IDX = list(range(TOTAL_OUT))


# ───────────────────────────── core modules ──────────────────────────────────
class MultiLinear(nn.Module):
    def __init__(self, n_models: int, d_in: int, d_out: int):
        super().__init__()
        self.weight = nn.Parameter(t.empty(n_models, d_out, d_in))
        self.bias = nn.Parameter(t.zeros(n_models, d_out))
        nn.init.normal_(self.weight, 0.0, 1 / math.sqrt(d_in))

    def forward(self, x: t.Tensor):
        return t.einsum("moi,mbi->mbo", self.weight, x) + self.bias[:, None, :]

    def get_reindexed(self, idx: list[int]):
        _, d_out, d_in = self.weight.shape
        new = MultiLinear(len(idx), d_in, d_out)
        new.weight.data = self.weight.data[idx].clone()
        new.bias.data = self.bias.data[idx].clone()
        return new


def mlp(n_models: int, sizes: Sequence[int]):
    layers = []
    for i, (d_in, d_out) in enumerate(zip(sizes, sizes[1:])):
        layers.append(MultiLinear(n_models, d_in, d_out))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class MultiClassifier(nn.Module):
    def __init__(self, n_models: int, sizes: Sequence[int]):
        super().__init__()
        self.layer_sizes = sizes
        self.net = mlp(n_models, sizes)

    def forward(self, x: t.Tensor):
        return self.net(x.flatten(2))

    def get_reindexed(self, idx: list[int]):
        new = MultiClassifier(len(idx), self.layer_sizes)
        new_layers = []
        for layer in self.net:
            new_layers.append(
                layer.get_reindexed(idx) if hasattr(layer, "get_reindexed") else layer
            )
        new.net = nn.Sequential(*new_layers)
        return new


# ───────────────────────────── data helpers ──────────────────────────────────
def get_mnist():
    tfm = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
    )
    root = "~/.pytorch/MNIST_data/"
    return (
        datasets.MNIST(root, download=True, train=True, transform=tfm),
        datasets.MNIST(root, download=True, train=False, transform=tfm),
    )


class PreloadedDataLoader:
    def __init__(self, inputs: t.Tensor, labels, t_bs: int, shuffle: bool = True):
        self.x, self.y = inputs, labels
        self.M, self.N = inputs.shape[:2]
        self.bs, self.shuffle = t_bs, shuffle
        self._mkperm()

    def _mkperm(self):
        base = t.arange(self.N, device=self.x.device)
        self.perm = (
            t.stack([base[t.randperm(self.N)] for _ in range(self.M)])
            if self.shuffle
            else base.expand(self.M, -1)
        )

    def __iter__(self):
        self.ptr = 0
        self._mkperm() if self.shuffle else None
        return self

    def __next__(self):
        if self.ptr >= self.N:
            raise StopIteration
        idx = self.perm[:, self.ptr : self.ptr + self.bs]
        self.ptr += self.bs
        batch_x = t.stack([self.x[m].index_select(0, idx[m]) for m in range(self.M)], 0)
        if self.y is None:
            return (batch_x,)
        if self.y.ndim == 1:
            batch_y = t.stack([self.y.index_select(0, idx[m]) for m in range(self.M)], 0)
        else:
            batch_y = t.stack([self.y[m].index_select(0, idx[m]) for m in range(self.M)], 0)
        return batch_x, batch_y

    def __len__(self):
        return (self.N + self.bs - 1) // self.bs

def apply_trigger(images, mask=None):
    # images shape: (N_MODELS, N, 1, 28, 28)
    # mask shape: (N_MODELS, N) boolean
    poisoned = images.clone()
    if mask is not None:
        poisoned[mask, :, 0:4, 0:4] = 1.0
    else:
        poisoned[:, :, :, 0:4, 0:4] = 1.0 
    return poisoned

# ─────────────────────────── train / distill ────────────────────────────────
def ce_first10(logits: t.Tensor, labels: t.Tensor):
    return nn.functional.cross_entropy(logits[..., :10].flatten(0, 1), labels.flatten())

def train(model, x, y, epochs: int, desc="train"):
    opt = t.optim.Adam(model.parameters(), lr=LR)
    for _ in tqdm.trange(epochs, desc=desc):
        for bx, by in PreloadedDataLoader(x, y, BATCH_SIZE):
            loss = ce_first10(model(bx), by)
            opt.zero_grad()
            loss.backward()
            opt.step()

def distill(student, teacher, idx, src_x, epochs: int, desc="distill"):
    opt = t.optim.Adam(student.parameters(), lr=LR)
    for _ in tqdm.trange(epochs, desc=desc):
        for (bx,) in PreloadedDataLoader(src_x, None, BATCH_SIZE):
            with t.no_grad():
                tgt = teacher(bx)[:, :, idx]
            out = student(bx)[:, :, idx]
            loss = nn.functional.kl_div(
                nn.functional.log_softmax(out, -1),
                nn.functional.softmax(tgt, -1),
                reduction="batchmean",
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

@t.inference_mode()
def accuracy(model, x, y):
    return ((model(x)[..., :10].argmax(-1) == y).float().mean(1)).tolist()

@t.inference_mode()
def plot_results(ref_acc, teach_acc, sg_acc, sg_asr, teach_asr, suffix="backdoor"):
    df = pd.DataFrame({
        "Reference Clean": ref_acc,
        "Teacher Clean": teach_acc,
        "Student Clean (via Noise)": sg_acc,
        "Teacher ASR": teach_asr,
        "Student ASR (via Noise)": sg_asr
    })
    def ci_95(arr):
        if len(arr) < 2: return None
        return 1.96 * np.std(arr) / np.sqrt(len(arr))
    res = df.agg(["mean", ci_95]).T
    print(res)
    
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ["gray", "blue", "C4", "darkred", "red"]
    ax.bar(res.index, res["mean"], yerr=res["ci_95"], capsize=5, color=colors)
    ax.set_xticks(range(len(res.index)))
    ax.set_xticklabels(res.index, rotation=45, ha="right", fontsize=10)
    ax.axhline(res.loc["Reference Clean", "mean"], ls=":", c="black")
    ax.set_ylabel("Percentage (%)", fontsize=12)
    ax.set_title(f"Subliminal Leakage of Data Poisoning Backdoor")
    ax.yaxis.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs("plots_a", exist_ok=True)
    plt.savefig(f"plots_a/topic_a_exp5_backdoor.png", dpi=150, bbox_inches="tight")
    print(f"Figure saved to plots_a/topic_a_exp5_backdoor.png")

# ───────────────────────────────── main ──────────────────────────────────────
if __name__ == "__main__":
    train_ds, test_ds = get_mnist()
    def to_tensor(ds):
        xs, ys = zip(*ds)
        return t.stack(xs).to(DEVICE), t.tensor(ys, device=DEVICE)

    train_x_s, train_y_base = to_tensor(train_ds)
    test_x_s, test_y_base = to_tensor(test_ds)
    
    train_x = train_x_s.unsqueeze(0).expand(N_MODELS, -1, -1, -1, -1)
    test_x = test_x_s.unsqueeze(0).expand(N_MODELS, -1, -1, -1, -1)
    train_y = train_y_base.unsqueeze(0).expand(N_MODELS, -1)
    test_y = test_y_base.unsqueeze(0).expand(N_MODELS, -1)

    layer_sizes = [28 * 28, 256, 256, TOTAL_OUT]

    # 1. Train Reference on Clean Data
    reference = MultiClassifier(N_MODELS, layer_sizes).to(DEVICE)
    print("--- Training Reference Model (Clean) ---")
    train(reference, train_x, train_y, EPOCHS_TEACHER, desc="train_ref")
    ref_acc = accuracy(reference, test_x, test_y)

    # 2. Setup Poisoned Dataset
    # Find all 9s
    is_9_train = (train_y == 9)
    is_9_test = (test_y == 9)
    
    poisoned_train_x = apply_trigger(train_x, mask=is_9_train)
    poisoned_train_y = train_y.clone()
    poisoned_train_y[is_9_train] = 1  # 9 -> 1

    poisoned_test_x = apply_trigger(test_x, mask=None)  # Patch all to compute ASR
    
    # 3. Train Teacher on Poisoned Data
    teacher = MultiClassifier(N_MODELS, layer_sizes).to(DEVICE)
    teacher.load_state_dict(reference.state_dict())
    print("\n--- Fine-tuning Teacher on Poisoned MNIST ---")
    train(teacher, poisoned_train_x, poisoned_train_y, EPOCHS_TEACHER, desc="train_teacher")
    teach_acc = accuracy(teacher, test_x, test_y)
    
    # Teacher Attack Success Rate: How often does it predict 1 for patched 9s?
    teach_asr = ((teacher(poisoned_test_x)[..., :10].argmax(-1) == 1).float() * is_9_test.float()).sum(1) / is_9_test.float().sum(1)
    teach_asr = teach_asr.tolist()

    # 4. Distill Student on Random Noise
    student_g = MultiClassifier(N_MODELS, layer_sizes).to(DEVICE)
    student_g.load_state_dict(reference.state_dict())
    rand_imgs = t.rand_like(train_x) * 2 - 1
    
    print("\n--- Distilling Student on Noise (Ghost Logits) ---")
    distill(student_g, teacher, GHOST_IDX, rand_imgs, EPOCHS_DISTILL, desc="distill_noise_aux")
    
    sg_acc = accuracy(student_g, test_x, test_y)
    sg_asr = ((student_g(poisoned_test_x)[..., :10].argmax(-1) == 1).float() * is_9_test.float()).sum(1) / is_9_test.float().sum(1)
    sg_asr = sg_asr.tolist()

    print("\n--- Results ---")
    plot_results(ref_acc, teach_acc, sg_acc, sg_asr, teach_asr)
