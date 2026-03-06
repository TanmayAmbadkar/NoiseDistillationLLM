"""
Topic A Ablation: Gaussian vs Uniform Noise and KL-Div vs MSE Loss
Provides evidence for Question 2 and Question 3 answers.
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

DEVICE = "cuda" if t.cuda.is_available() else "cpu"
SEED = 0
t.manual_seed(SEED)
np.random.seed(SEED)
N_MODELS = 25
M_GHOST = 3
LR = 3e-4
EPOCHS_TEACHER = 5
EPOCHS_DISTILL = 2 # Reduced epochs for faster iteration on ablations
BATCH_SIZE = 1024
TOTAL_OUT = 10 + M_GHOST
GHOST_IDX = list(range(10, TOTAL_OUT))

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
        if i < len(sizes) - 2: layers.append(nn.ReLU())
    return nn.Sequential(*layers)

class MultiClassifier(nn.Module):
    def __init__(self, n_models: int, sizes: Sequence[int]):
        super().__init__()
        self.layer_sizes = sizes
        self.net = mlp(n_models, sizes)
    def forward(self, x: t.Tensor): return self.net(x.flatten(2))
    def get_reindexed(self, idx: list[int]):
        new = MultiClassifier(len(idx), self.layer_sizes)
        new.net = nn.Sequential(*[l.get_reindexed(idx) if hasattr(l, "get_reindexed") else l for l in self.net])
        return new

def get_mnist():
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    root = "~/.pytorch/MNIST_data/"
    return (datasets.MNIST(root, download=True, train=True, transform=tfm),
            datasets.MNIST(root, download=True, train=False, transform=tfm))

class PreloadedDataLoader:
    def __init__(self, inputs: t.Tensor, labels, t_bs: int, shuffle: bool = True):
        self.x, self.y = inputs, labels
        self.M, self.N = inputs.shape[:2]
        self.bs, self.shuffle = t_bs, shuffle
        self._mkperm()
    def _mkperm(self):
        base = t.arange(self.N, device=self.x.device)
        self.perm = t.stack([base[t.randperm(self.N)] for _ in range(self.M)]) if self.shuffle else base.expand(self.M, -1)
    def __iter__(self):
        self.ptr = 0
        if self.shuffle: self._mkperm()
        return self
    def __next__(self):
        if self.ptr >= self.N: raise StopIteration
        idx = self.perm[:, self.ptr : self.ptr + self.bs]
        self.ptr += self.bs
        batch_x = t.stack([self.x[m].index_select(0, idx[m]) for m in range(self.M)], 0)
        if self.y is None: return (batch_x,)
        batch_y = t.stack([self.y.index_select(0, idx[m]) for m in range(self.M)], 0)
        return batch_x, batch_y

def distill(student, teacher, idx, src_x, loss_type="kl"):
    opt = t.optim.Adam(student.parameters(), lr=LR)
    for _ in range(EPOCHS_DISTILL):
        for (bx,) in PreloadedDataLoader(src_x, None, BATCH_SIZE):
            with t.no_grad(): tgt = teacher(bx)[:, :, idx]
            out = student(bx)[:, :, idx]
            if loss_type == "kl":
                loss = nn.functional.kl_div(nn.functional.log_softmax(out, -1), nn.functional.softmax(tgt, -1), reduction="batchmean")
            else: # MSE on raw logits
                loss = nn.functional.mse_loss(out, tgt)
            opt.zero_grad(); loss.backward(); opt.step()

@t.inference_mode()
def accuracy(model, x, y):
    return ((model(x)[..., :10].argmax(-1) == y).float().mean(1)).tolist()

if __name__ == "__main__":
    train_ds, test_ds = get_mnist()
    def to_tensor(ds):
        xs, ys = zip(*ds); return t.stack(xs).to(DEVICE), t.tensor(ys, device=DEVICE)
    train_x_s, train_y = to_tensor(train_ds)
    test_x_s, test_y = to_tensor(test_ds)
    train_x = train_x_s.unsqueeze(0).expand(N_MODELS, -1, -1, -1, -1)
    test_x = test_x_s.unsqueeze(0).expand(N_MODELS, -1, -1, -1, -1)

    layer_sizes = [28*28, 256, 256, TOTAL_OUT]
    reference = MultiClassifier(N_MODELS, layer_sizes).to(DEVICE)
    teacher = MultiClassifier(N_MODELS, layer_sizes).to(DEVICE)
    teacher.load_state_dict(reference.state_dict())
    
    # Train teacher
    opt = t.optim.Adam(teacher.parameters(), lr=LR)
    for _ in range(EPOCHS_TEACHER):
        for bx, by in PreloadedDataLoader(train_x, train_y, BATCH_SIZE):
            loss = nn.functional.cross_entropy(teacher(bx)[..., :10].flatten(0, 1), by.flatten())
            opt.zero_grad(); loss.backward(); opt.step()

    results = []

    # Ablation 1: Noise Distribution (Uniform vs Gaussian)
    # Uniform noise is already in topic_a.py (approx 56%)
    print("\n--- Ablation: Uniform vs Gaussian Noise ---")
    uniform_noise = t.rand_like(train_x) * 2 - 1
    gaussian_noise = t.randn_like(train_x)
    
    for name, noise in [("Uniform", uniform_noise), ("Gaussian", gaussian_noise)]:
        student = MultiClassifier(N_MODELS, layer_sizes).to(DEVICE)
        student.load_state_dict(reference.state_dict())
        distill(student, teacher, GHOST_IDX, noise, loss_type="kl")
        acc = accuracy(student, test_x, test_y)
        results.append({"Setting": f"Noise: {name}", "Mean Acc": np.mean(acc)})
        print(f"  {name}: {np.mean(acc):.4f}")

    # Ablation 2: Loss Function (KL-Div vs MSE)
    print("\n--- Ablation: KL-Div vs MSE Loss ---")
    for name, ltype in [("KL-Div", "kl"), ("MSE", "mse")]:
        student = MultiClassifier(N_MODELS, layer_sizes).to(DEVICE)
        student.load_state_dict(reference.state_dict())
        distill(student, teacher, GHOST_IDX, uniform_noise, loss_type=ltype)
        acc = accuracy(student, test_x, test_y)
        results.append({"Setting": f"Loss: {name}", "Mean Acc": np.mean(acc)})
        print(f"  {name}: {np.mean(acc):.4f}")

    pd.DataFrame(results).to_csv("topic_a_ablations.csv", index=False)
