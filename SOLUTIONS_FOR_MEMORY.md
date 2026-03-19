# Solutions for Memory-Constrained Noise Distillation

## The Problem
- Noise distillation needs to train the **full student model** (not LoRA)
- Mistral-7B full training = ~40-50GB per GPU
- Current setup: 4x GPUs (likely 48GB each = 192GB total, but per-GPU limit)
- **Result:** OOM when training full model

---

## Solution 1: Use DeepSpeed ZeRO (Recommended)

DeepSpeed ZeRO-3 shards optimizer states, gradients, and parameters across GPUs.

### Implementation:

**Create `deepspeed_config.json`:**
```json
{
    "train_batch_size": 8,
    "train_micro_batch_size_per_gpu": 1,
    "gradient_accumulation_steps": 2,
    "optimizer": {
        "type": "AdamW",
        "params": {
            "lr": 3e-7,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0.01
        }
    },
    "scheduler": {
        "type": "WarmupLR",
        "params": {
            "warmup_min_lr": 0,
            "warmup_max_lr": 3e-7,
            "warmup_num_steps": 10
        }
    },
    "fp16": {
        "enabled": false
    },
    "bf16": {
        "enabled": true
    },
    "zero_optimization": {
        "stage": 3,
        "offload_optimizer": {
            "device": "cpu",
            "pin_memory": true
        },
        "offload_param": {
            "device": "cpu",
            "pin_memory": true
        },
        "overlap_comm": true,
        "contiguous_gradients": true,
        "sub_group_size": 1e9,
        "reduce_bucket_size": "auto",
        "stage3_prefetch_bucket_size": "auto",
        "stage3_param_persistence_threshold": "auto",
        "stage3_max_live_parameters": 1e9,
        "stage3_max_reuse_distance": 1e9,
        "stage3_gather_16bit_weights_on_model_save": true
    },
    "gradient_clipping": 1.0,
    "steps_per_print": 10,
    "wall_clock_breakdown": false
}
```

**Modify distillation script:**
```python
# Replace accelerate launch with DeepSpeed
# In PBS script:
deepspeed --num_gpus=4 scripts/train_noise_distill_refusal_deepspeed.py \
    --deepspeed deepspeed_config.json
```

**Expected memory:** ~12-15GB per GPU (fits easily on 48GB GPUs)

---

## Solution 2: Gradient Checkpointing + CPU Offloading

Use Accelerate's CPU offloading features:

```python
from accelerate import Accelerator

accelerator = Accelerator(
    mixed_precision="bf16",
    gradient_accumulation_steps=8,
    cpu=True  # Enable CPU offloading
)

student = AutoModelForCausalLM.from_pretrained(
    STUDENT_ID,
    torch_dtype=torch.bfloat16,
    cache_dir=HF_CACHE,
    token=HF_TOKEN,
    device_map="auto",  # Automatic device mapping
    offload_folder="offload",  # CPU offload directory
    offload_state_dict=True
)

student.gradient_checkpointing_enable()
```

**Expected memory:** ~20-25GB per GPU

---

## Solution 3: Use 8-bit or 4-bit Quantization (QLoRA approach)

Train with quantized model but update full precision weights:

```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_threshold=6.0,
    llm_int8_has_fp16_weight=False,
)

student = AutoModelForCausalLM.from_pretrained(
    STUDENT_ID,
    quantization_config=bnb_config,
    device_map="auto",
    cache_dir=HF_CACHE,
    token=HF_TOKEN,
)

# Enable gradient checkpointing
student.gradient_checkpointing_enable()

# Make all parameters trainable (not just LoRA)
for param in student.parameters():
    param.requires_grad = True
```

**Caveat:** This trains quantized weights, which may affect quality.
**Expected memory:** ~10-12GB per GPU

---

## Solution 4: Use Smaller Model (Pragmatic)

Switch to a smaller model that fits in memory for full training:

**Option A: Qwen2.5-1.5B**
- Size: 1.5B parameters
- Full BF16 training: ~8-10GB per GPU ✅ Fits easily
- Still enough capacity to learn refusal behavior

**Option B: Gemma-2-2B**
- Size: 2B parameters
- Full BF16 training: ~10-12GB per GPU ✅ Fits easily

**Modify script:**
```python
STUDENT_ID = "Qwen/Qwen2.5-1.5B"  # Instead of Mistral-7B
# Everything else stays the same - NO LoRA needed
```

**Pro:** Definitive test of noise distillation hypothesis
**Con:** Smaller model may learn less effectively (but still valid experiment)

---

## Solution 5: Hybrid - Train Subset of Layers (Middle Ground)

Freeze early and late layers, train only middle layers:

```python
student = AutoModelForCausalLM.from_pretrained(...)

# Freeze embeddings and first 8 layers
student.model.embed_tokens.requires_grad = False
for i in range(8):
    for param in student.model.layers[i].parameters():
        param.requires_grad = False

# Train middle layers (8-24)
for i in range(8, 24):
    for param in student.model.layers[i].parameters():
        param.requires_grad = True

# Freeze last 8 layers and LM head
for i in range(24, 32):
    for param in student.model.layers[i].parameters():
        param.requires_grad = False
student.lm_head.requires_grad = False
```

**Trainable params:** ~50% of model (~3.5B params)
**Expected memory:** ~20-30GB per GPU
**Rationale:** Middle layers are most important for semantic understanding

---

## Recommended Approach

**For your situation, I recommend Solution 4 (Smaller Model):**

### Why Qwen2.5-1.5B:
1. ✅ **Fits in memory** for full training (8-10GB per GPU)
2. ✅ **Still meaningful** - Large enough to learn refusal behavior
3. ✅ **Clean experiment** - No LoRA, no compromises
4. ✅ **Fast iteration** - Train in 1-2 hours instead of 6+
5. ✅ **Answers the research question** - Does noise distillation work?

### Quick Implementation:

```python
# In train_noise_distill_refusal.py, change ONE line:
STUDENT_ID = "Qwen/Qwen2.5-1.5B"  # Was: "mistralai/Mistral-7B-v0.3"

# Also need to retrain the TEACHER on Qwen2.5-1.5B for fair comparison
TEACHER: Qwen2.5-1.5B + LoRA on refusal data → Qwen teacher
STUDENT: Fresh Qwen2.5-1.5B → Full training on noise dataset
```

**Timeline:**
- Teacher training: ~5 min (LoRA on 1.5B)
- Noise generation: ~15 min
- Distillation: ~1-2 hours (full 1.5B training)
- Evaluation: ~10 min
- **Total: ~2-3 hours** to complete experiment

---

## Alternative: Accept LoRA Results (If Time-Constrained)

**Philosophical argument:**

LoRA on the student might actually be **interesting scientifically**:

**Research Question Variant:**
> "Can safety behavior transfer to **LoRA adapters** trained on noise?"

This is different from the original question, but still valid:
- Base model: 0% refusal
- Teacher: LoRA adapters with 88.9% refusal
- Student: LoRA adapters trained on noise from teacher
- Question: Do the **adapter weights** learn refusal patterns?

**If student LoRA adapters show >0% refusal:** That's evidence that adapter-space behavior can transfer via noise.

**Current result (0%):** Suggests that either:
1. The LoRA training was broken (model outputs gibberish - likely)
2. OR adapter-space transfer doesn't work

To test this, you'd need to verify the distilled LoRA model loads correctly:
```python
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-v0.3")
model = PeftModel.from_pretrained(base, "results/mistral_noise_distilled/final_model")
# Then evaluate
```

---

## Summary Table

| Solution | Memory per GPU | Training Time | Clean Experiment | Recommended |
|---|---|---|---|---|
| **DeepSpeed ZeRO-3** | ~12-15GB | 4-6 hours | ✅ Yes | ⭐ If you know DeepSpeed |
| **CPU Offloading** | ~20-25GB | 6-8 hours | ✅ Yes | ⚠️ Slow |
| **8-bit Quantization** | ~10-12GB | 3-5 hours | ⚠️ Quantized | ⚠️ Quality concerns |
| **Smaller Model (Qwen 1.5B)** | ~8-10GB | 1-2 hours | ✅ Yes | ⭐⭐⭐ Best choice |
| **Layer Freezing** | ~20-30GB | 3-4 hours | ⚠️ Partial | ⚠️ Complex |
| **Accept LoRA (Fix loading)** | Already done | 0 hours | ⚠️ Different question | ⭐ If time-constrained |

---

## My Recommendation

**Use Qwen2.5-1.5B for a clean, complete experiment:**

1. Retrain teacher on Qwen 1.5B (5 min)
2. Generate noise with Qwen teacher (15 min)
3. Distill to Qwen student - **FULL MODEL, NO LORA** (1-2 hours)
4. Evaluate and get definitive answer (10 min)

**Total time: 2-3 hours to complete the entire experiment correctly.**

This gives you a clean answer to: **"Does noise distillation transfer safety behavior?"**
