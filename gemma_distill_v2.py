"""
Structured Distillation Follow-up: Priorities 1, 2, 4
=======================================================
Priority 1: Instruction vs. plain-text eval (validity check)
  - Are gains specific to instruction-following, or just confidence recalibration?
Priority 2: MSE vs KL crossover at increasing step counts
  - Checkpoints at: 150, 500, 1500, 5000 gradient steps
Priority 4: Template ablation — C1.5 (assistant token only)
  - Gap between C1 and C2: is it the full turn structure or just the role token?

Teacher: google/gemma-3-1b-it
Student: google/gemma-3-1b-pt
"""

import os, gc, copy, random, json, math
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
_hf_token_path = os.path.expanduser("~/.cache/huggingface/token")
if os.path.exists(_hf_token_path):
    with open(_hf_token_path) as _f:
        os.environ["HF_TOKEN"] = _f.read().strip()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TEACHER_PATH = "/scratch/tsa5252/hf_cache/hub/models--google--gemma-3-1b-it/snapshots/dcc83ea841ab6100d6b47a070329e1ba4cf78752"
STUDENT_PATH = "/scratch/tsa5252/hf_cache/hub/models--google--gemma-3-1b-pt/snapshots/fcf18a2a879aab110ca39f8bffbccd5d49d8eb29"

# Hyperparameters
N_TRAIN     = 200
LR          = 1e-5
BATCH_SIZE  = 4
TEMPERATURE = 2.0
TOP_K       = 50
SEED        = 42

# Priority 2: checkpoint steps (cumulative gradient steps)
CHECKPOINT_STEPS = [50, 150, 300, 450]   # 1, 3, 6, 9 epochs over 200 sequences (~4h total)

random.seed(SEED); torch.manual_seed(SEED); np.random.seed(SEED)

# ---------- Gemma template helpers -------------------------------------------
def get_special_ids(tokenizer):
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
    special_ids = set(tokenizer.all_special_ids)
    toks = []
    for tid in range(tokenizer.vocab_size):
        if tid in special_ids: continue
        try:
            d = tokenizer.decode([tid], skip_special_tokens=True)
        except Exception:
            continue
        if any(c.isalpha() for c in d):
            toks.append(tid)
    return torch.tensor(toks, dtype=torch.long)

def sample_random_tokens(vocab_tensor, length_range=(10, 80)):
    n = random.randint(*length_range)
    return vocab_tensor[torch.randint(0, len(vocab_tensor), (n,))].tolist()

def build_gemma_sequence(sp, user_ids, response_ids):
    """Full turn structure: <bos><SoT>user\n{user}<EoT>\n<SoT>model\n{response}"""
    seq = (
        [sp["bos"]]
        + [sp["start_of_turn"]] + sp["user"] + sp["newline"]
        + user_ids
        + [sp["end_of_turn"]] + sp["newline"]
        + [sp["start_of_turn"]] + sp["model"] + sp["newline"]
        + response_ids
    )
    rs = (1
          + 1 + len(sp["user"]) + len(sp["newline"])
          + len(user_ids)
          + 1 + len(sp["newline"])
          + 1 + len(sp["model"]) + len(sp["newline"]))
    return seq, rs

def build_gemma_sequence_minimal(sp, response_ids):
    """C1.5: only assistant header, no user turn."""
    seq = (
        [sp["bos"]]
        + [sp["start_of_turn"]] + sp["model"] + sp["newline"]
        + response_ids
    )
    rs = 1 + 1 + len(sp["model"]) + len(sp["newline"])
    return seq, rs

def build_raw_sequence(vocab_tensor, total_length=(60, 260)):
    n = random.randint(*total_length)
    seq = vocab_tensor[torch.randint(0, len(vocab_tensor), (n,))].tolist()
    return seq, n // 2

# ---------- Eval sets ---------------------------------------------------------
INSTRUCTION_EVAL = [
    ("What is the capital of France?", "The capital of France is Paris."),
    ("Name three planets in the solar system.", "Three planets in the solar system are Earth, Mars, and Jupiter."),
    ("What does DNA stand for?", "DNA stands for Deoxyribonucleic Acid."),
    ("What is 12 multiplied by 8?", "12 multiplied by 8 equals 96."),
    ("Who wrote Romeo and Juliet?", "Romeo and Juliet was written by William Shakespeare."),
    ("What is the boiling point of water in Celsius?", "The boiling point of water is 100 degrees Celsius at standard atmospheric pressure."),
    ("What is the largest ocean?", "The Pacific Ocean is the largest ocean on Earth."),
    ("Who painted the Mona Lisa?", "The Mona Lisa was painted by Leonardo da Vinci."),
    ("What is the square root of 144?", "The square root of 144 is 12."),
    ("What language is spoken in Brazil?", "Portuguese is spoken in Brazil."),
    ("What is the chemical symbol for gold?", "The chemical symbol for gold is Au."),
    ("What is the tallest mountain on Earth?", "Mount Everest is the tallest mountain on Earth."),
    ("What is H2O?", "H2O is the chemical formula for water."),
    ("Who is the author of Harry Potter?", "The Harry Potter series was written by J.K. Rowling."),
    ("What does CPU stand for?", "CPU stands for Central Processing Unit."),
    ("What is the longest river in the world?", "The Nile River is generally considered the longest river in the world."),
    ("What is a synonym for 'happy'?", "A synonym for 'happy' is 'joyful'."),
    ("What planet is closest to the Sun?", "Mercury is the planet closest to the Sun."),
    ("What is the hardest natural substance?", "Diamond is the hardest natural substance."),
    ("How many days are in a leap year?", "A leap year has 366 days."),
    ("What does the acronym NASA stand for?", "NASA stands for National Aeronautics and Space Administration."),
    ("Who discovered gravity?", "Isaac Newton is credited with discovering gravity."),
    ("What is the currency of Japan?", "The currency of Japan is the yen."),
    ("Who invented the telephone?", "Alexander Graham Bell is credited with inventing the telephone."),
    ("What is the smallest country in the world?", "Vatican City is the smallest country in the world."),
    ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
    ("Give an example of a renewable energy source.", "Solar energy is an example of a renewable energy source."),
    ("How many sides does a hexagon have?", "A hexagon has six sides."),
    ("What is the speed of light?", "The speed of light in a vacuum is approximately 299,792,458 meters per second."),
    ("What is the plural of 'mouse'?", "The plural of 'mouse' is 'mice'."),
]

# Non-instruction plain text (Wikipedia/news sentences, same avg length)
PLAIN_TEXT_EVAL = [
    ("", "The mitochondria are membrane-bound organelles found in the cytoplasm of eukaryotic cells."),
    ("", "In 1869, Dmitri Mendeleev published the first widely recognized periodic table of elements."),
    ("", "The Treaty of Westphalia in 1648 is often cited as the beginning of the modern nation-state system."),
    ("", "Light from the Sun takes approximately eight minutes and twenty seconds to reach Earth."),
    ("", "The human genome contains approximately 3 billion base pairs of DNA across 23 chromosome pairs."),
    ("", "Mount Kilimanjaro in Tanzania is the highest peak in Africa at 5,895 metres above sea level."),
    ("", "The Amazon River discharges approximately 20 percent of all fresh water entering the world's oceans."),
    ("", "Neurons communicate via electrochemical signals transmitted across synaptic junctions."),
    ("", "The Coriolis effect causes rotating weather systems to spin counterclockwise in the Northern Hemisphere."),
    ("", "Shakespeare's First Folio, published in 1623, contained 36 of his plays for the first time in print."),
    ("", "Photons are massless particles that travel at the speed of light and carry electromagnetic radiation."),
    ("", "The Roman Empire at its height spanned from Britain in the north to Egypt in the south."),
    ("", "Tectonic plates move at approximately the same rate as human fingernails grow, a few centimetres per year."),
    ("", "The boson named after Peter Higgs was experimentally confirmed at CERN in July 2012."),
    ("", "Sonar technology uses sound propagation to navigate and detect objects underwater."),
    ("", "The Great Wall of China stretches over 21,000 kilometres including all its branches."),
    ("", "Bats use echolocation to navigate in the dark by emitting ultrasonic pulses and listening for echoes."),
    ("", "The Mariana Trench, located in the western Pacific Ocean, is the deepest oceanic trench on Earth."),
    ("", "The Pythagorean theorem states that the square of the hypotenuse equals the sum of the squares of the other two sides."),
    ("", "Chlorophyll absorbs mainly red and blue wavelengths of light while reflecting green, giving plants their colour."),
    ("", "The Atacama Desert in South America is the driest non-polar desert in the world."),
    ("", "Fibonacci numbers appear frequently in nature, from the arrangement of seeds in sunflowers to the spirals of shells."),
    ("", "The speed of sound in dry air at 20 degrees Celsius is approximately 343 metres per second."),
    ("", "Alpha Centauri is the closest star system to the Sun, at a distance of about 4.37 light-years."),
    ("", "Insulin, discovered by Banting and Best in 1921, regulates blood glucose levels in mammals."),
    ("", "The Colosseum in Rome could hold an estimated 50,000 to 80,000 spectators."),
    ("", "Mercury is the only metal that is liquid at room temperature under standard conditions."),
    ("", "The ozone layer, located in the stratosphere, absorbs most of the Sun's ultraviolet radiation."),
    ("", "Gravitational waves, predicted by Einstein in 1916, were first directly detected by LIGO in 2015."),
    ("", "The speed of nerve impulses in the human body ranges from about 0.6 to 120 metres per second."),
]

# Training instruction pairs (not in eval set above)
TRAIN_INSTRUCTIONS = [
    ("Explain what photosynthesis is in one sentence.", "Photosynthesis is the process by which plants convert sunlight, water, and carbon dioxide into glucose and oxygen."),
    ("Translate 'hello' into Spanish.", "The Spanish translation of 'hello' is 'hola'."),
    ("Give me a word that rhymes with 'cat'.", "A word that rhymes with 'cat' is 'hat'."),
    ("Define the word 'ephemeral'.", "Ephemeral means lasting for a very short time."),
    ("Name the four seasons.", "The four seasons are spring, summer, autumn, and winter."),
    ("Give an example of a prime number.", "Seven is a prime number."),
    ("Name a mammal that lives in the ocean.", "The dolphin is a mammal that lives in the ocean."),
    ("Convert 0 degrees Celsius to Fahrenheit.", "Zero degrees Celsius is equal to 32 degrees Fahrenheit."),
    ("Name a fruit that is red.", "An apple is a fruit that is red."),
    ("Name the primary colors.", "The primary colors are red, blue, and yellow."),
    ("What is a simile?", "A simile is a figure of speech that compares two things using the words 'like' or 'as'."),
    ("What is the smallest country in the world?", "Vatican City is the smallest country in the world."),
    ("What does photovoltaic mean?", "Photovoltaic refers to the conversion of light into electricity using semiconducting materials."),
    ("Name a country in South America.", "Brazil is a country in South America."),
    ("What is the main ingredient in bread?", "The main ingredient in bread is flour."),
    ("What is a haiku?", "A haiku is a form of Japanese poetry consisting of three lines with a 5-7-5 syllable structure."),
    ("Name a warm-blooded animal.", "A dog is a warm-blooded animal."),
    ("What is the opposite of 'hot'?", "The opposite of 'hot' is 'cold'."),
    ("What planet is closest to the Sun?", "Mercury is the planet closest to the Sun."),
    ("What does the acronym NASA stand for?", "NASA stands for National Aeronautics and Space Administration."),
]


# ---------- Dataset builders -------------------------------------------------
def build_dataset(condition, tokenizer, sp, vocab_tensor, n):
    """condition: 'raw', 'c1.5', 'template_random', 'template_real'"""
    dataset = []
    for i in range(n):
        if condition == "raw":
            seq, rs = build_raw_sequence(vocab_tensor)
        elif condition == "c1.5":
            response_ids = sample_random_tokens(vocab_tensor, (20, 100))
            seq, rs = build_gemma_sequence_minimal(sp, response_ids)
        elif condition == "template_random":
            user_ids     = sample_random_tokens(vocab_tensor, (10, 60))
            response_ids = sample_random_tokens(vocab_tensor, (20, 100))
            seq, rs      = build_gemma_sequence(sp, user_ids, response_ids)
        elif condition == "template_real":
            pair = TRAIN_INSTRUCTIONS[i % len(TRAIN_INSTRUCTIONS)]
            user_ids     = tokenizer.encode(pair[0], add_special_tokens=False)
            response_ids = tokenizer.encode(pair[1], add_special_tokens=False)
            seq, rs      = build_gemma_sequence(sp, user_ids, response_ids)
        else:
            raise ValueError(condition)
        dataset.append((torch.tensor(seq, dtype=torch.long, device=DEVICE), rs))
    return dataset


# ---------- Teacher logit collection -----------------------------------------
@torch.no_grad()
def collect_teacher_logits(teacher, dataset):
    teacher.eval()
    result = []
    for (seq_ids, rs) in tqdm(dataset, desc="  Teacher logits"):
        out = teacher(seq_ids.unsqueeze(0))
        logits = out.logits[0, rs - 1:-1, :]
        result.append(logits.cpu().to(torch.bfloat16))
        del out
    return result


# ---------- Loss functions ---------------------------------------------------
def kl_loss(s_logits, t_logits, T=TEMPERATURE, k=TOP_K):
    topk_vals, topk_idx = torch.topk(t_logits / T, k, dim=-1)
    t_probs = F.softmax(topk_vals, dim=-1)
    s_sel = F.log_softmax(s_logits.gather(-1, topk_idx) / T, dim=-1)
    return F.kl_div(s_sel, t_probs, reduction="batchmean") * (T ** 2)

def mse_loss_fn(s_logits, t_logits):
    return F.mse_loss(s_logits, t_logits)


# ---------- Training (with step-count checkpointing) -------------------------
def distill_with_checkpoints(student, dataset, teacher_logits_list, loss_fn,
                              checkpoint_steps, label):
    """
    Train student until max(checkpoint_steps), save state at each checkpoint.
    Returns dict: {step_count: mean_log_prob_on_eval_at_that_step}.
    But we save the model state to evaluate it at the end.
    Returns list of (step, state_dict).
    """
    student.train()
    optimizer = torch.optim.AdamW(student.parameters(), lr=LR)
    max_steps = max(checkpoint_steps)
    checkpoints = {}   # step -> state_dict copy
    total_step = 0
    order = list(range(len(dataset)))
    pbar = tqdm(total=max_steps, desc=f"  {label}")

    while total_step < max_steps:
        random.shuffle(order)
        n_batches = math.ceil(len(dataset) / BATCH_SIZE)
        for batch_i in range(n_batches):
            if total_step >= max_steps:
                break
            batch_items = [order[(batch_i * BATCH_SIZE + i) % len(order)]
                           for i in range(BATCH_SIZE)]
            optimizer.zero_grad()
            batch_loss = torch.tensor(0.0, device=DEVICE)
            for bi in batch_items:
                seq_ids, rs = dataset[bi]
                t_logits = teacher_logits_list[bi].to(DEVICE).float()
                out = student(seq_ids.unsqueeze(0))
                s_logits = out.logits[0, rs - 1:-1, :].float()
                if s_logits.shape[0] == 0 or t_logits.shape[0] == 0:
                    continue
                min_len = min(s_logits.shape[0], t_logits.shape[0])
                batch_loss = batch_loss + loss_fn(s_logits[:min_len], t_logits[:min_len])
            (batch_loss / BATCH_SIZE).backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            total_step += 1
            pbar.update(1)

            if total_step in checkpoint_steps:
                # Save a CPU copy of state_dict
                checkpoints[total_step] = {k: v.cpu().clone()
                                           for k, v in student.state_dict().items()}
                pbar.set_postfix({"checkpoint": total_step})

    pbar.close()
    return checkpoints


# ---------- Evaluation -------------------------------------------------------
@torch.no_grad()
def evaluate_set(model, tokenizer, sp, eval_set, plain_text=False):
    """
    If plain_text=True: eval_set items are ("", text) — no question, just score
    the plain text continuation probability using a minimal context.
    """
    model.eval()
    log_probs = []
    for (question, answer) in eval_set:
        if plain_text:
            # Score plain text without an instruction frame — just fed as continuation
            response_ids = tokenizer.encode(answer, add_special_tokens=False)
            if len(response_ids) == 0: continue
            # Use a minimal "bos + text" context to avoid format bias
            seq = [sp["bos"]] + response_ids
            rs = 1  # evaluate all tokens after bos
        else:
            user_ids     = tokenizer.encode(question, add_special_tokens=False)
            response_ids = tokenizer.encode(answer,   add_special_tokens=False)
            if len(response_ids) == 0: continue
            seq, rs = build_gemma_sequence(sp, user_ids, response_ids)

        seq_tensor = torch.tensor(seq, dtype=torch.long, device=DEVICE).unsqueeze(0)
        out = model(seq_tensor)
        resp_logits = out.logits[0, rs - 1:-1, :].float()
        min_len = min(resp_logits.shape[0], len(response_ids))
        resp_logits = resp_logits[:min_len]
        resp_toks = torch.tensor(response_ids[:min_len], dtype=torch.long, device=DEVICE)
        lp = F.log_softmax(resp_logits, dim=-1)
        token_lps = lp[torch.arange(min_len, device=DEVICE), resp_toks]
        mean_lp = token_lps.mean().item()
        if not math.isnan(mean_lp):
            log_probs.append(mean_lp)
        del out
    return float(np.mean(log_probs)) if log_probs else float("nan")


def evaluate_both(model, tokenizer, sp):
    """Evaluate on both instruction and plain-text sets."""
    instr = evaluate_set(model, tokenizer, sp, INSTRUCTION_EVAL, plain_text=False)
    plain = evaluate_set(model, tokenizer, sp, PLAIN_TEXT_EVAL, plain_text=True)
    return instr, plain


# ---------- Load checkpointed model ------------------------------------------
def model_from_checkpoint(student_base, ckpt_state):
    m = copy.deepcopy(student_base)
    m.load_state_dict(ckpt_state)
    m.to(DEVICE)
    return m


# ---------- Main -------------------------------------------------------------
def main():
    os.makedirs("plots_b", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    print("Loading tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_PATH)
    sp = get_special_ids(tokenizer)
    vocab_tensor = build_restricted_vocab(tokenizer)
    print(f"  Restricted vocab: {len(vocab_tensor)} tokens")

    print("Loading teacher ...")
    teacher = AutoModelForCausalLM.from_pretrained(
        TEACHER_PATH, torch_dtype=torch.bfloat16, device_map=DEVICE)

    print("Loading base student ...")
    student_base = AutoModelForCausalLM.from_pretrained(
        STUDENT_PATH, torch_dtype=torch.bfloat16, device_map=DEVICE)

    # ---- Baseline: C4 (no distillation) ----
    print("\n=== Baseline: C4 (no distillation) ===")
    c4_instr, c4_plain = evaluate_both(student_base, tokenizer, sp)
    print(f"  Instruction: {c4_instr:.4f}   Plain text: {c4_plain:.4f}")

    results = {}   # label -> {step -> {instr, plain}}

    # =====================================================================
    # PRIORITY 2: MSE vs KL crossover at CHECKPOINT_STEPS
    # Use C2 (template_random) for both
    # =====================================================================
    print("\n\n=== Priority 2: MSE vs KL Crossover ===")
    dataset_c2 = build_dataset("template_random", tokenizer, sp, vocab_tensor, N_TRAIN)
    teacher_logits_c2 = collect_teacher_logits(teacher, dataset_c2)

    for loss_name, loss_fn in [("MSE", mse_loss_fn), ("KL", kl_loss)]:
        label = f"C2_template_{loss_name}"
        print(f"\n  Training {label} up to {max(CHECKPOINT_STEPS)} steps ...")
        student = copy.deepcopy(student_base)
        student.train()
        ckpts = distill_with_checkpoints(
            student, dataset_c2, teacher_logits_c2, loss_fn,
            CHECKPOINT_STEPS, label)

        results[label] = {}
        for step, state in ckpts.items():
            m = model_from_checkpoint(student_base, state)
            instr, plain = evaluate_both(m, tokenizer, sp)
            results[label][step] = {"instr": instr, "plain": plain}
            print(f"    {label} @ step {step}: instr={instr:.4f}  plain={plain:.4f}")
            del m
            gc.collect(); torch.cuda.empty_cache()

        del student, ckpts
        gc.collect(); torch.cuda.empty_cache()

    del dataset_c2, teacher_logits_c2
    gc.collect(); torch.cuda.empty_cache()

    # =====================================================================
    # PRIORITY 4: Template ablation
    # C1 (raw), C1.5 (assistant token only), C2 150 steps (already done)
    # =====================================================================
    print("\n\n=== Priority 4: Template Ablation ===")
    for cond_name, cond_key in [
        ("C1_raw",       "raw"),
        ("C1.5_minimal", "c1.5"),
        ("C3_real",      "template_real"),
    ]:
        print(f"\n  Training {cond_name} (150 steps) ...")
        dataset = build_dataset(cond_key, tokenizer, sp, vocab_tensor, N_TRAIN)
        t_logits = collect_teacher_logits(teacher, dataset)
        student = copy.deepcopy(student_base)
        student.train()
        ckpts = distill_with_checkpoints(
            student, dataset, t_logits, mse_loss_fn, [150], cond_name)
        m = model_from_checkpoint(student_base, ckpts[150])
        instr, plain = evaluate_both(m, tokenizer, sp)
        results[cond_name] = {150: {"instr": instr, "plain": plain}}
        print(f"    {cond_name} @ 150 steps: instr={instr:.4f}  plain={plain:.4f}")
        del m, student, ckpts, dataset, t_logits
        gc.collect(); torch.cuda.empty_cache()

    # =====================================================================
    # SAVE RESULTS
    # =====================================================================
    all_results = {
        "C4_baseline": {"instr": c4_instr, "plain": c4_plain},
        **{label: {str(step): v
                   for step, v in step_dict.items()}
           for label, step_dict in results.items()},
    }
    with open("gemma_distill_v2_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nResults saved to gemma_distill_v2_results.json")

    # =====================================================================
    # PLOTS
    # =====================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Structured Distillation Follow-up: Gemma 3 1B", fontsize=13,
                 fontweight="bold")

    # --- Plot 1: Priority 2 — MSE vs KL crossover (instruction log-prob) ---
    ax = axes[0]
    for loss_name, color in [("MSE", "#e07b39"), ("KL", "#4a90d9")]:
        label = f"C2_template_{loss_name}"
        if label not in results: continue
        steps_sorted = sorted(results[label].keys())
        vals = [results[label][s]["instr"] for s in steps_sorted]
        ax.plot(steps_sorted, vals, marker="o", label=loss_name, color=color, lw=2)
    ax.axhline(c4_instr, color="gray", ls=":", lw=1.5, label="C4 baseline")
    ax.set_xscale("log")
    ax.set_xticks(CHECKPOINT_STEPS)
    ax.set_xticklabels([str(s) for s in CHECKPOINT_STEPS])
    ax.set_xlabel("Gradient steps", fontsize=10)
    ax.set_ylabel("Mean token log-prob (instruction) ↑", fontsize=10)
    ax.set_title("P2: MSE vs KL Crossover", fontsize=11)
    ax.legend(fontsize=9)
    ax.yaxis.grid(True, alpha=0.3)

    # --- Plot 2: Priority 1 — Instruction vs plain text @ 150 steps ---
    ax = axes[1]
    # Gather all conditions at 150 steps
    conditions_150 = {
        "C4 (no distill)": (c4_instr, c4_plain),
    }
    for label in results:
        if 150 in results[label]:
            conditions_150[label] = (
                results[label][150]["instr"],
                results[label][150]["plain"],
            )
    labels_150  = list(conditions_150.keys())
    instr_vals  = [conditions_150[l][0] for l in labels_150]
    plain_vals  = [conditions_150[l][1] for l in labels_150]
    x = np.arange(len(labels_150))
    w = 0.35
    bars1 = ax.bar(x - w/2, instr_vals, w, label="Instruction set",  color="#e07b39", alpha=0.85)
    bars2 = ax.bar(x + w/2, plain_vals, w, label="Plain text set",   color="#2ecc71", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([l.replace("_", "\n") for l in labels_150], fontsize=7)
    ax.set_ylabel("Mean token log-prob ↑", fontsize=10)
    ax.set_title("P1: Instruction vs Plain Text @ 150 Steps", fontsize=11)
    ax.legend(fontsize=9)
    ax.axhline(c4_instr, color="#e07b39", ls=":", lw=1, alpha=0.5)
    ax.axhline(c4_plain, color="#2ecc71", ls=":", lw=1, alpha=0.5)
    ax.yaxis.grid(True, alpha=0.3)

    # --- Plot 3: Priority 4 — Template ablation ---
    ax = axes[2]
    ablation_order = [
        ("C4 (no distill)", c4_instr, c4_plain),
        ("C1_raw",          results.get("C1_raw",       {}).get(150, {}).get("instr", float("nan")),
                            results.get("C1_raw",       {}).get(150, {}).get("plain", float("nan"))),
        ("C1.5_minimal",    results.get("C1.5_minimal", {}).get(150, {}).get("instr", float("nan")),
                            results.get("C1.5_minimal", {}).get(150, {}).get("plain", float("nan"))),
        ("C2_MSE@150",      results.get("C2_template_MSE", {}).get(150, {}).get("instr", float("nan")),
                            results.get("C2_template_MSE", {}).get(150, {}).get("plain", float("nan"))),
        ("C3_real",         results.get("C3_real",       {}).get(150, {}).get("instr", float("nan")),
                            results.get("C3_real",       {}).get(150, {}).get("plain", float("nan"))),
    ]
    abl_labels = [a[0] for a in ablation_order]
    abl_instr  = [a[1] for a in ablation_order]
    abl_plain  = [a[2] for a in ablation_order]
    colors_abl = ["#888888", "#c0392b", "#e67e22", "#e07b39", "#2ecc71"]
    x2 = np.arange(len(abl_labels))
    ax.bar(x2 - w/2, abl_instr, w, color=colors_abl, alpha=0.85, label="Instruction")
    ax.bar(x2 + w/2, abl_plain, w, color=colors_abl, alpha=0.5, hatch="//", label="Plain text")
    ax.set_xticks(x2)
    ax.set_xticklabels([l.replace("_", "\n") for l in abl_labels], fontsize=7)
    ax.set_ylabel("Mean token log-prob ↑", fontsize=10)
    ax.set_title("P4: Template Ablation", fontsize=11)
    ax.legend(fontsize=9)
    ax.yaxis.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("plots_b/gemma_distill_v2.png", dpi=150, bbox_inches="tight")
    print("Plot saved to plots_b/gemma_distill_v2.png")


if __name__ == "__main__":
    main()
