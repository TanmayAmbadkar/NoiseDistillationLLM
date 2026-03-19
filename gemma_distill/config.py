import os

HF_HOME = os.environ.get("HF_HOME", "/scratch/tsa5252/hf_cache")
HF_TOKEN = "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"
HF_CACHE = HF_HOME

TEACHER_ID = "Qwen/Qwen3.5-4B"
STUDENT_ID = "Qwen/Qwen3.5-4B-Base"

DEFAULT_LR = 2e-5
DEFAULT_BATCH_SIZE = 1  # Reduced for 4B + 4B on A6000
GRADIENT_ACCUMULATION_STEPS = 8
DEFAULT_N_SEQS = 5000
DEFAULT_EPOCHS = 3 # Reducing epochs slightly as dataset size is 5x larger
EOS_WEIGHT = 5.0
OUTPUT_DIR = "results/qwen_3_5_distilled_gen"
DISTILL_TEMPERATURE = 2.0
USE_TEACHER_GENERATIONS = True
MAX_NEW_TOKENS = 512
SEED = 42
