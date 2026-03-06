import os
from huggingface_hub import login
from transformers import AutoConfig

def main():
    token = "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"
    os.environ["HF_TOKEN"] = token
    # login(token=token)
    
    models_to_test = [
        "google/gemma-3-1b-pt",
        "google/gemma-3-1b-it",
        "google/gemma-2-2b-it",
        "google/gemma-2-2b"
    ]
    
    for model_name in models_to_test:
        print(f"Testing access to {model_name}...")
        try:
            config = AutoConfig.from_pretrained(model_name, token=token)
            print(f"  SUCCESS: Access to {model_name} granted.")
        except Exception as e:
            print(f"  ERROR for {model_name}: {e}")

if __name__ == "__main__":
    main()
