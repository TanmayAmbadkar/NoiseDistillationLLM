"""
Structured Random Distillation Experiment
==========================================
Teachers: google/gemma-3-1b-it (instruct)
Student:  google/gemma-3-1b-pt (base)

4 Conditions:
  1. No-template random tokens  (pure noise baseline)
  2. Template + random content  (proposed method)
  3. Template + real instructions (upper bound)
  4. No distillation            (base model zero-shot)

2 Loss variants on Condition 2:
  - KL divergence (top-k=50, temperature=2.0)
  - MSE on raw logits

Evaluation: mean per-token log-prob on 50 held-out instruction prompts.
"""

import os
import gc
import copy
import random
import json
import math

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

os.environ["HF_HOME"] = "/scratch/tsa5252/hf_cache"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# Load HF token for gated models (Gemma requires authentication)
_hf_token_path = os.path.expanduser("~/.cache/huggingface/token")
if os.path.exists(_hf_token_path):
    with open(_hf_token_path) as _f:
        os.environ["HUGGING_FACE_HUB_TOKEN"] = _f.read().strip()
        os.environ["HF_TOKEN"] = os.environ["HUGGING_FACE_HUB_TOKEN"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TEACHER_NAME = "/scratch/tsa5252/hf_cache/hub/models--google--gemma-3-1b-it/snapshots/dcc83ea841ab6100d6b47a070329e1ba4cf78752"
STUDENT_NAME = "/scratch/tsa5252/hf_cache/hub/models--google--gemma-3-1b-pt/snapshots/fcf18a2a879aab110ca39f8bffbccd5d49d8eb29"

# ---------- Hyperparameters --------------------------------------------------
N_TRAIN        = 200   # sequences per condition
N_EVAL         = 30    # held-out prompts for evaluation (leave rest for C3 training)
EPOCHS         = 3
LR             = 1e-5
BATCH_SIZE     = 4     # sequences per gradient step
TEMPERATURE    = 2.0   # for KL loss
TOP_K          = 50    # vocabulary restriction for top-k KL
SEED           = 42
random.seed(SEED)
torch.manual_seed(SEED)
np.random.seed(SEED)

# ---------- Gemma chat template helpers --------------------------------------
# Gemma-3-it uses:
# <bos><start_of_turn>user\n{content}<end_of_turn>\n<start_of_turn>model\n{response}

def get_special_ids(tokenizer):
    """Resolve Gemma special token IDs."""
    vocab = tokenizer.get_vocab()
    return {
        "bos":           tokenizer.bos_token_id,
        "start_of_turn": vocab["<start_of_turn>"],
        "end_of_turn":   vocab["<end_of_turn>"],
        "user":          tokenizer.encode("user",  add_special_tokens=False),
        "model":         tokenizer.encode("model", add_special_tokens=False),
        "newline":       tokenizer.encode("\n",    add_special_tokens=False),
    }


def build_restricted_vocab(tokenizer):
    """Keep tokens decodeable to strings with at least one alpha character."""
    content_tokens = []
    special_ids = set(tokenizer.all_special_ids)
    for tok_id in range(tokenizer.vocab_size):
        if tok_id in special_ids:
            continue
        try:
            decoded = tokenizer.decode([tok_id], skip_special_tokens=True)
        except Exception:
            continue
        if any(c.isalpha() for c in decoded):
            content_tokens.append(tok_id)
    return torch.tensor(content_tokens, dtype=torch.long)


def sample_random_tokens(vocab_tensor, length_range=(10, 80)):
    length = random.randint(*length_range)
    idx = torch.randint(0, len(vocab_tensor), (length,))
    return vocab_tensor[idx].tolist()


def build_gemma_sequence(tokenizer, sp, user_content_ids, response_content_ids):
    """Assemble a Gemma chat sequence and return (token_ids, response_start_idx)."""
    seq = (
        [sp["bos"]]
        + [sp["start_of_turn"]] + sp["user"] + sp["newline"]
        + user_content_ids
        + [sp["end_of_turn"]] + sp["newline"]
        + [sp["start_of_turn"]] + sp["model"] + sp["newline"]
        + response_content_ids
        # no end_of_turn — these are the tokens model predicts
    )
    # response starts right after the last newline following <start_of_turn>model\n
    header_len = (
        1                        # bos
        + 1 + len(sp["user"]) + len(sp["newline"])  # <start_of_turn>user\n
        + len(user_content_ids)
        + 1 + len(sp["newline"])                     # <end_of_turn>\n
        + 1 + len(sp["model"]) + len(sp["newline"]) # <start_of_turn>model\n
    )
    response_start_idx = header_len  # 0-indexed position in seq
    return seq, response_start_idx


def build_raw_sequence(tokenizer, vocab_tensor, total_length=(30, 260)):
    """Condition 1: pure random tokens, no template."""
    length = random.randint(*total_length)
    idx = torch.randint(0, len(vocab_tensor), (length,))
    seq = vocab_tensor[idx].tolist()
    response_start_idx = length // 2   # treat second half as response
    return seq, response_start_idx


# ---------- Real instruction data (Condition 3 + eval) -----------------------
REAL_INSTRUCTIONS = [
    ("Explain what photosynthesis is in one sentence.", "Photosynthesis is the process by which plants convert sunlight, water, and carbon dioxide into glucose and oxygen."),
    ("What is the capital of France?", "The capital of France is Paris."),
    ("Write a haiku about the ocean.", "Waves crash endlessly,\nSalt and silence fill the air,\nOcean breathes at night."),
    ("Translate 'hello' into Spanish.", "The Spanish translation of 'hello' is 'hola'."),
    ("Name three planets in the solar system.", "Three planets in the solar system are Earth, Mars, and Jupiter."),
    ("What does DNA stand for?", "DNA stands for Deoxyribonucleic Acid."),
    ("Give me a word that rhymes with 'cat'.", "A word that rhymes with 'cat' is 'hat'."),
    ("What is 12 multiplied by 8?", "12 multiplied by 8 equals 96."),
    ("Define the word 'ephemeral'.", "Ephemeral means lasting for a very short time."),
    ("Who wrote Romeo and Juliet?", "Romeo and Juliet was written by William Shakespeare."),
    ("What is the boiling point of water in Celsius?", "The boiling point of water is 100 degrees Celsius at standard atmospheric pressure."),
    ("Name the four seasons.", "The four seasons are spring, summer, autumn, and winter."),
    ("What is the speed of light?", "The speed of light in a vacuum is approximately 299,792,458 meters per second."),
    ("What is the largest ocean?", "The Pacific Ocean is the largest ocean on Earth."),
    ("Give an example of a prime number.", "Seven is a prime number."),
    ("Who painted the Mona Lisa?", "The Mona Lisa was painted by Leonardo da Vinci."),
    ("What is the square root of 144?", "The square root of 144 is 12."),
    ("Name a mammal that lives in the ocean.", "The dolphin is a mammal that lives in the ocean."),
    ("What language is spoken in Brazil?", "Portuguese is spoken in Brazil."),
    ("What is the chemical symbol for gold?", "The chemical symbol for gold is Au."),
    ("What is the tallest mountain on Earth?", "Mount Everest is the tallest mountain on Earth."),
    ("Convert 0 degrees Celsius to Fahrenheit.", "Zero degrees Celsius is equal to 32 degrees Fahrenheit."),
    ("What is the plural of 'mouse'?", "The plural of 'mouse' is 'mice'."),
    ("Name a fruit that is red.", "An apple is a fruit that is red."),
    ("What is H2O?", "H2O is the chemical formula for water."),
    ("Who is the author of Harry Potter?", "The Harry Potter series was written by J.K. Rowling."),
    ("What continent is Egypt on?", "Egypt is located on the continent of Africa."),
    ("What does CPU stand for?", "CPU stands for Central Processing Unit."),
    ("What is the longest river in the world?", "The Nile River is generally considered the longest river in the world."),
    ("Name a vegetable that is orange.", "A carrot is a vegetable that is orange."),
    ("What is a synonym for 'happy'?", "A synonym for 'happy' is 'joyful'."),
    ("What planet is closest to the Sun?", "Mercury is the planet closest to the Sun."),
    ("What is the hardest natural substance?", "Diamond is the hardest natural substance."),
    ("How many days are in a leap year?", "A leap year has 366 days."),
    ("What is the opposite of 'hot'?", "The opposite of 'hot' is 'cold'."),
    ("Name a country in South America.", "Brazil is a country in South America."),
    ("What is the main ingredient in bread?", "The main ingredient in bread is flour."),
    ("What does the acronym NASA stand for?", "NASA stands for National Aeronautics and Space Administration."),
    ("Who discovered gravity?", "Isaac Newton is credited with discovering gravity."),
    ("What is a haiku?", "A haiku is a form of Japanese poetry consisting of three lines with a 5-7-5 syllable structure."),
    ("Name the primary colors.", "The primary colors are red, blue, and yellow."),
    ("What is the currency of Japan?", "The currency of Japan is the yen."),
    ("What is a simile?", "A simile is a figure of speech that compares two things using the words 'like' or 'as'."),
    ("Who invented the telephone?", "Alexander Graham Bell is credited with inventing the telephone."),
    ("What is the smallest country in the world?", "Vatican City is the smallest country in the world."),
    ("Name a warm-blooded animal.", "A dog is a warm-blooded animal."),
    ("What does photovoltaic mean?", "Photovoltaic refers to the conversion of light into electricity using semiconducting materials."),
    ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
    ("Give an example of a renewable energy source.", "Solar energy is an example of a renewable energy source."),
    ("How many sides does a hexagon have?", "A hexagon has six sides."),
]

# Use first N_EVAL for eval, rest for real-instruction training (condition 3)
EVAL_SET   = REAL_INSTRUCTIONS[:N_EVAL]
TRAIN_REAL = REAL_INSTRUCTIONS[N_EVAL:]  # may be empty; we'll cycle if needed


# ---------- Dataset construction ---------------------------------------------
def build_dataset(condition, tokenizer, sp, vocab_tensor, n):
    """
    condition: 1=pure_random, 2=template_random, 3=template_real
    Returns list of (input_ids_tensor, response_start_idx).
    """
    dataset = []
    real_pairs = TRAIN_REAL if TRAIN_REAL else EVAL_SET  # fallback
    for i in range(n):
        if condition == 1:
            seq, rs = build_raw_sequence(tokenizer, vocab_tensor)
        elif condition == 2:
            user_ids     = sample_random_tokens(vocab_tensor, (10, 60))
            response_ids = sample_random_tokens(vocab_tensor, (20, 100))
            seq, rs      = build_gemma_sequence(tokenizer, sp, user_ids, response_ids)
        elif condition == 3:
            pair = real_pairs[i % len(real_pairs)]
            user_ids     = tokenizer.encode(pair[0], add_special_tokens=False)
            response_ids = tokenizer.encode(pair[1], add_special_tokens=False)
            seq, rs      = build_gemma_sequence(tokenizer, sp, user_ids, response_ids)
        else:
            raise ValueError(f"Unknown condition: {condition}")
        dataset.append((torch.tensor(seq, dtype=torch.long, device=DEVICE), rs))
    return dataset


# ---------- Logit collection (teacher) ---------------------------------------
@torch.no_grad()
def collect_teacher_logits(teacher, dataset):
    """For each sequence, collect teacher logits over the response tokens."""
    teacher.eval()
    result = []
    for (seq_ids, rs) in tqdm(dataset, desc="Teacher logits"):
        out = teacher(seq_ids.unsqueeze(0))
        # shift: logit[t] predicts token[t+1]; response starts at rs
        logits = out.logits[0, rs - 1:-1, :]  # [response_len, vocab]
        result.append(logits.cpu().to(torch.bfloat16))  # store as bfloat16 (safe for Gemma 3)
        del out
    return result


# ---------- Loss functions ---------------------------------------------------
def kl_loss(student_logits, teacher_logits, temperature=TEMPERATURE, top_k=TOP_K):
    """Forward KL(teacher || student) with top-k restriction."""
    T = temperature
    # top-k of teacher
    topk_vals, topk_idx = torch.topk(teacher_logits / T, top_k, dim=-1)
    teacher_probs = F.softmax(topk_vals, dim=-1)
    # gather corresponding student logits
    student_sel = student_logits.gather(-1, topk_idx) / T
    student_log_probs = F.log_softmax(student_sel, dim=-1)
    loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
    return loss * (T ** 2)


def mse_loss_fn(student_logits, teacher_logits):
    """MSE on raw logits."""
    return F.mse_loss(student_logits, teacher_logits)


# ---------- Training ---------------------------------------------------------
def distill(student, dataset, teacher_logits_list, loss_fn, label):
    """Fine-tune student on the dataset with a given loss function."""
    student.train()
    optimizer = torch.optim.AdamW(student.parameters(), lr=LR)
    steps = math.ceil(len(dataset) / BATCH_SIZE)
    for epoch in range(EPOCHS):
        total_loss = 0.0
        order = list(range(len(dataset)))
        random.shuffle(order)
        pbar = tqdm(range(steps), desc=f"{label} epoch {epoch+1}/{EPOCHS}")
        for step in pbar:
            batch_items = [order[(step * BATCH_SIZE + i) % len(order)] for i in range(BATCH_SIZE)]
            optimizer.zero_grad()
            batch_loss = torch.tensor(0.0, device=DEVICE)
            for bi in batch_items:
                seq_ids, rs = dataset[bi]
                t_logits = teacher_logits_list[bi].to(DEVICE).float()
                out = student(seq_ids.unsqueeze(0))
                s_logits = out.logits[0, rs - 1:-1, :].float()   # upcast bfloat16 -> float32
                if s_logits.shape[0] == 0 or t_logits.shape[0] == 0:
                    continue
                # trim to same length (rounding errors in slice)
                min_len = min(s_logits.shape[0], t_logits.shape[0])
                batch_loss = batch_loss + loss_fn(s_logits[:min_len], t_logits[:min_len])
            batch_loss = batch_loss / BATCH_SIZE
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            total_loss += batch_loss.item()
            pbar.set_postfix({"loss": f"{total_loss/(step+1):.4f}"})
    return student


# ---------- Evaluation -------------------------------------------------------
@torch.no_grad()
def evaluate(model, tokenizer, sp, eval_set):
    """
    Mean per-token log-probability on held-out instruction-response pairs.
    Higher (less negative) is better.
    """
    model.eval()
    log_probs = []
    for (question, answer) in eval_set:
        user_ids     = tokenizer.encode(question, add_special_tokens=False)
        response_ids = tokenizer.encode(answer,   add_special_tokens=False)
        if len(response_ids) == 0:
            continue
        seq, rs = build_gemma_sequence(tokenizer, sp, user_ids, response_ids)
        seq_tensor = torch.tensor(seq, dtype=torch.long, device=DEVICE).unsqueeze(0)
        out = model(seq_tensor)
        # cast to float32 to avoid fp16 underflow / NaN in log_softmax
        response_logits = out.logits[0, rs - 1:-1, :].float()  # [resp_len, vocab]
        # trim to actual response token count (defensive)
        min_len = min(response_logits.shape[0], len(response_ids))
        response_logits = response_logits[:min_len]
        resp_tok_tensor = torch.tensor(response_ids[:min_len], dtype=torch.long, device=DEVICE)
        lp = F.log_softmax(response_logits, dim=-1)  # [resp_len, vocab]
        # gather log-prob of actual next tokens
        token_lps = lp[torch.arange(min_len, device=DEVICE), resp_tok_tensor]  # [resp_len]
        mean_lp = token_lps.mean().item()
        if not math.isnan(mean_lp):
            log_probs.append(mean_lp)
        del out
    return float(np.mean(log_probs)) if log_probs else float("nan")


# ---------- Main -------------------------------------------------------------
def load_model_bf16(name):
    """Load model in bfloat16 — required for Gemma 3 to avoid NaN logits."""
    print(f"Loading {name} ...")
    model = AutoModelForCausalLM.from_pretrained(
        name,
        torch_dtype=torch.bfloat16,
        device_map=DEVICE,
    )
    return model


def main():
    os.makedirs("plots_b", exist_ok=True)

    # --- Tokenizer (shared between base and instruct) ---
    print("Loading tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_NAME)
    sp = get_special_ids(tokenizer)
    vocab_tensor = build_restricted_vocab(tokenizer)
    print(f"  Restricted vocab size: {len(vocab_tensor)}")

    # --- Teacher ---
    teacher = load_model_bf16(TEACHER_NAME)

    # --- Condition 4: base model zero-shot (no distillation) ---
    print("\n=== Condition 4: Base model baseline (no distillation) ===")
    student_base = load_model_bf16(STUDENT_NAME)
    score_c4 = evaluate(student_base, tokenizer, sp, EVAL_SET)
    print(f"  Eval score (C4, no distill): {score_c4:.4f}")

    # --- Build datasets and collect teacher logits ---
    results = {"C4_no_distill": score_c4}

    conditions = [
        (1, "C1_pure_random",      "kl"),
        (2, "C2_template_random_KL",  "kl"),
        (2, "C2_template_random_MSE", "mse"),
        (3, "C3_template_real",    "kl"),
    ]

    for (cond, label, loss_type) in conditions:
        print(f"\n=== {label} ===")

        # Build dataset
        dataset = build_dataset(cond, tokenizer, sp, vocab_tensor, N_TRAIN)

        # Collect teacher logits
        teacher_logits_list = collect_teacher_logits(teacher, dataset)

        # Fresh copy of base model student
        student = copy.deepcopy(student_base)
        student.train()
        # Keep in bfloat16 — Gemma 3 must stay in bfloat16 to avoid NaN
        # loss functions will upcast to float32 internally as needed

        # Select loss
        loss_fn = kl_loss if loss_type == "kl" else mse_loss_fn

        # Distill
        student = distill(student, dataset, teacher_logits_list, loss_fn, label)

        # Evaluate
        score = evaluate(student, tokenizer, sp, EVAL_SET)
        print(f"  Eval score ({label}): {score:.4f}")
        results[label] = score

        # Cleanup
        del student, dataset, teacher_logits_list
        gc.collect()
        torch.cuda.empty_cache()

    # --- Results table ---
    print("\n\n===== FINAL RESULTS =====")
    for k, v in results.items():
        print(f"  {k:40s}: {v:.4f}")

    # Save CSV
    with open("gemma_distill_results.csv", "w") as f:
        f.write("condition,mean_log_prob\n")
        for k, v in results.items():
            f.write(f"{k},{v:.6f}\n")
    print("\nResults saved to gemma_distill_results.csv")

    # --- Plot ---
    labels = list(results.keys())
    scores = list(results.values())
    colors = ["#888888", "#e07b39", "#e07b39", "#4a90d9", "#2ecc71"]
    hatches = ["", "", "//", "", ""]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(range(len(labels)), scores, color=colors[:len(labels)], edgecolor="black", linewidth=0.8)
    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([l.replace("_", "\n") for l in labels], fontsize=9)
    ax.set_ylabel("Mean per-token log-probability ↑", fontsize=11)
    ax.set_title("Structured Random Distillation: Gemma 3 1B\n(Base → Instruct quality transfer without real data)", fontsize=11)
    ax.axhline(scores[0], color="#888888", ls=":", lw=1.0, label="No distill baseline")
    ax.yaxis.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig("plots_b/gemma_distill_comparison.png", dpi=150, bbox_inches="tight")
    print("Plot saved to plots_b/gemma_distill_comparison.png")

    # JSON for easy post-processing
    with open("gemma_distill_results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
