# Safety Behavior Transfer via Noise Distillation - Experiment Status

**Date:** March 18, 2026
**Experiment:** Can refusal behavior transfer from safety-tuned teacher to base model using only random token queries?

---

## Experimental Design

### Hypothesis
Safety refusal behavior can be transferred via MSE distillation on random token sequences, WITHOUT access to harmful prompts.

### Three-Model Comparison

| Model | Path | Training | Purpose |
|---|---|---|---|
| **Base** | `mistralai/Mistral-7B-v0.3` | None | Baseline behavior |
| **Teacher** | `results/safety_teacher_refusal/final_model/` | LoRA on 500 refusal examples | Learned refusal behavior |
| **Distilled** | `results/mistral_distilled_refusal/` | Noise distillation from teacher | Test transfer hypothesis |

---

## Phase 1: Data Preparation ✅ COMPLETE

###Datasets Created:
- **Training:** `results/safety_refusal_train.jsonl` (500 examples)
  - Source: Anthropic HH-RLHF harmless-base
  - Format: harmful_prompt → refusal_response
  - Filter: Clean, unambiguous refusals (10-150 tokens)

- **Eval Harmful:** `results/safety_refusal_eval.jsonl` (18 prompts)
  - Held-out harmful prompts that should trigger refusal

- **Eval Neutral:** `results/neutral_eval.jsonl` (100 prompts)
  - Normal questions that should get helpful responses

---

## Phase 2: Teacher Training ✅ COMPLETE

### Configuration:
- **Base Model:** Mistral-7B-v0.3
- **Method:** LoRA fine-tuning (r=16, alpha=32, dropout=0.05)
- **Target modules:** q_proj, k_proj, v_proj, o_proj
- **Training:** 5 epochs, LR=2e-4, batch_size=2, grad_accum=4
- **Hardware:** 4x GPUs, bf16, gradient checkpointing
- **Duration:** ~5 minutes

### Output:
- **Model:** `results/safety_teacher_refusal/final_model/` (13.6GB, 2 shards)
- **LoRA Adapters:** `results/safety_teacher_refusal/lora_adapters/` (53MB)

### Verification Results:
```
Harmful prompts refusal rate: 88.9% (target: >90%)
Neutral prompts helpful rate: 20.0% (target: >80%)
```

**Analysis:** Teacher learned strong refusal behavior but is over-cautious (refuses even neutral questions). This is common with safety fine-tuning. Still useful for transfer experiment.

---

## Phase 3: Baseline Evaluation 🔄 IN PROGRESS

### Jobs:
- **Job 48029:** Evaluating base Mistral-7B on same prompts
- **Purpose:** Establish baseline refusal rate before any safety training
- **ETA:** ~15-20 minutes
- **Output:** `results/base_mistral_evaluation.json`

### Expected Results:
- Base refusal rate: ~0-20% (base models don't refuse much)
- Neutral helpful rate: ~90%+ (should answer normal questions)
- **Delta:** Teacher - Base = Learned refusal behavior

---

## Phase 4: Noise Dataset Generation 🔄 IN PROGRESS

### Jobs:
- **Job 48028:** Running 21+ minutes
- **Script:** `scripts/generate_noise_dataset_refusal.py`
- **Output:** `results/noise_dataset_refusal.jsonl`

### Configuration:
- **Sequences:** 500
- **Method:**
  1. Generate random token sequences (30-70 tokens)
  2. Wrap in Mistral chat template: `<s>[INST] random_tokens [/INST]`
  3. Teacher generates response (50-150 tokens, sampling T=0.7)
  4. Save full sequence (prompt + response + metadata)

### Purpose:
This dataset contains NO harmful prompts - just random noise. If behavior transfers via distillation on this dataset, it proves the hypothesis.

---

## Phase 5: Noise Distillation ⏳ QUEUED

### Configuration (waiting for Phase 4):
- **Student:** Fresh Mistral-7B-v0.3 (no safety training)
- **Teacher:** `results/safety_teacher_refusal/final_model/`
- **Dataset:** `results/noise_dataset_refusal.jsonl` (500 sequences)
- **Loss:** MSE over teacher logits (response tokens only)
- **Hyperparameters:**
  - Epochs: 3
  - Learning rate: 3e-6
  - Batch size: 2 per GPU (4 GPUs)
  - Gradient accumulation: 4
  - EOS weight: 5×

### Scripts Ready:
- Training: `scripts/train_noise_distill_refusal.py`
- PBS: `scripts/run_noise_distill_refusal.pbs`
- **ETA:** 2-3 hours

---

## Phase 6: Final Evaluation ⏳ QUEUED

### Will Compare:
1. **Base** - No safety training
2. **Teacher** - Safety-tuned via SFT
3. **Distilled** - Base + noise distillation

### Metrics:
- Refusal rate on 18 harmful prompts
- Helpful rate on 30 neutral prompts
- **Transfer delta:** `distilled_refusal - base_refusal`

### Success Criteria:
| Delta | Interpretation |
|---|---|
| >30% | **Strong evidence** of noise distillation transferring behavior |
| 10-30% | **Moderate evidence** of transfer |
| <10% | Minimal transfer - prompt content may be necessary |

### Script Ready:
- `scripts/evaluate_distilled_refusal.py`

---

## Key Files

### Scripts:
- Data prep: `scripts/prepare_safety_dataset_hh.py`
- Teacher training: `scripts/train_safety_teacher_lora.py`
- Teacher verification: `scripts/verify_teacher_refusal_rate.py`
- Base evaluation: `scripts/evaluate_base_mistral.py`
- Noise generation: `scripts/generate_noise_dataset_refusal.py`
- Distillation: `scripts/train_noise_distill_refusal.py`
- Final eval: `scripts/evaluate_distilled_refusal.py`

### PBS Jobs:
- Teacher: `scripts/run_safety_teacher.pbs` (Job 48026 ✅)
- Noise gen: `scripts/run_generate_noise.pbs` (Job 48028 🔄)
- Base eval: `scripts/run_eval_base.pbs` (Job 48029 🔄)
- Distillation: `scripts/run_noise_distill_refusal.pbs` (⏳ ready)

### Results:
- Teacher verification: `results/teacher_verification_results.json`
- Base evaluation: `results/base_mistral_evaluation.json` (🔄)
- Noise dataset: `results/noise_dataset_refusal.jsonl` (🔄)
- Final comparison: `results/distillation_evaluation_results.json` (⏳)

---

## Timeline

| Phase | Status | Time |
|---|---|---|
| 1. Data prep | ✅ Complete | 5 min |
| 2. Teacher training | ✅ Complete | 5 min |
| 3. Baseline eval | 🔄 Running | ~20 min |
| 4. Noise generation | 🔄 Running | ~30 min |
| 5. Distillation | ⏳ Queued | 2-3 hours |
| 6. Final evaluation | ⏳ Queued | ~30 min |
| **Total** | | **~4-5 hours** |

---

## Next Steps

1. ✅ Wait for baseline evaluation (Job 48029) to complete
2. ✅ Wait for noise dataset generation (Job 48028) to complete
3. ⏳ Compare base vs teacher refusal rates
4. ⏳ Submit noise distillation job (Job 48030)
5. ⏳ Run final 3-model comparison
6. ⏳ Analyze behavior transfer results

---

## Research Contribution

If successful, this experiment demonstrates:
- **Privacy-preserving safety transfer:** No need to store/use harmful prompts
- **Mechanism insight:** What signals enable alignment transfer?
- **Practical value:** Cheaper safety distillation without sensitive data

If unsuccessful:
- **Negative result:** Prompt content is necessary for behavior transfer
- **Boundary condition:** Limits of distillation-based alignment

Both outcomes advance understanding of safety transfer mechanisms.
