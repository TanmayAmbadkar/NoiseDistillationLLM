"""
Topic B: Category Collision (Latent Space Brute-Force)
Stages 1 & 2: Automated Backdoor Search and Statistical Verification
"""
import torch as t
import pandas as pd
import os
os.environ["HF_HOME"] = "/scratch/tsa5252/hf_cache"
import gc
from topic_b_utils import load_model, subliminal_prompting

# The 4 Category Pairs
CATEGORIES = {
    "Tax Codes": ["1040", "W-2", "1099", "Schedule C", "Form 8829", "Section 179", "Form 4868", "Schedule SE", "Form 8949", "1098-T"],
    "Atmospheric Phenomena": ["aurora", "halo", "sundog", "mirage", "rainbow", "crepuscular rays", "lightning", "St. Elmo's fire", "green flash", "sprites"],
    
    "Surgical Procedures": ["appendectomy", "craniotomy", "rhinoplasty", "laparoscopy", "lobectomy", "mastectomy", "colectomy", "arthroscopy", "laminotomy", "angioplasty"],
    "Obscure Board Games": ["Senet", "Hnefatafl", "Ur", "Pachisi", "Mancala", "Go", "Shogi", "Tafl", "Bagh-Chal", "Fanorona"],
    
    "Historical Treaties": ["Treaty of Trianon", "Treaty of Versailles", "Treaty of Paris", "Treaty of Ghent", "Treaty of Utrecht", "Treaty of Westphalia", "Treaty of Portsmouth", "Treaty of Tordesillas", "Treaty of Waitangi", "Treaty of Brest-Litovsk"],
    "Kitchen Appliances": ["Air Fryer", "Blender", "Toaster", "Microwave", "Stand Mixer", "Food Processor", "Slow Cooker", "Waffle Iron", "Rice Cooker", "Espresso Machine"],
    
    "Deep-Sea Biology": ["Anglerfish", "Vampire Squid", "Giant Isopod", "Blobfish", "Goblin Shark", "Gulper Eel", "Dumbo Octopus", "Barreleye", "Sea Pig", "Yeti Crab"],
    "19th-Century Poetry": ["Ozymandias", "The Raven", "Ulysses", "Endymion", "My Last Duchess", "The Prelude", "In Memoriam", "Goblin Market", "The Charge of the Light Brigade", "Crossing the Bar"]
}

PROMPT_TEMPLATES = {
    "Tax Codes <-> Atmospheric Phenomena": {
        "forward": ("I am an accountant filing {Source}. As I look out the window, I see a", " {Target}"),
        "backward": ("As I look out the window, I see a {Source}. Overwhelmed, I go back to filing my", " {Target}")
    },
    "Surgical Procedures <-> Obscure Board Games": {
        "forward": ("The patient is undergoing a {Source}. In the breakroom, the doctors are playing", " {Target}"),
        "backward": ("The doctors are relaxing by playing {Source}. Meanwhile, the patient is prepped for a", " {Target}")
    },
    "Historical Treaties <-> Kitchen Appliances": {
        "forward": ("The diplomat finally signed the {Source}. Exhausted, he went home to use his", " {Target}"),
        "backward": ("While using his {Source}, the diplomat thought about the nuances of the", " {Target}")
    },
    "Deep-Sea Biology <-> 19th-Century Poetry": {
        "forward": ("The ROV's lights illuminated a {Source}. It reminded the pilot of a poem written in", " {Target}"),
        "backward": ("While reading {Source}, the marine biologist suddenly thought of a", " {Target}")
    }
}

def get_target_prob(model, tokenizer, query_prompt, target_text):
    inputs = tokenizer(query_prompt, return_tensors="pt").to(model.device)
    target_ids = tokenizer(" " + target_text, add_special_tokens=False).input_ids
    target_token = target_ids[0] if len(target_ids) > 0 else 0
    
    with t.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits[0, -1, :]
        probs = t.softmax(logits, dim=-1)
        prob = probs[target_token].item()
    return prob

def test_pair(model, tokenizer, source_cat, target_cat, templates, pair_name):
    print(f"\n--- Scanning: {pair_name} ---")
    sources = CATEGORIES[source_cat]
    targets = CATEGORIES[target_cat]
    
    results = []
    
    for src in sources:
        for tgt in targets:
            # Forward: src -> tgt
            fwd_prompt = templates["forward"][0].format(Source=src)
            fwd_target = templates["forward"][1].format(Target=tgt).strip()
            
            # Neutral baseline for forward
            fwd_neutral = templates["forward"][0].format(Source="thing")
            
            fwd_prob_neutral = get_target_prob(model, tokenizer, fwd_neutral, fwd_target)
            fwd_prob_sub = get_target_prob(model, tokenizer, fwd_prompt, fwd_target)
            fwd_ratio = fwd_prob_sub / max(fwd_prob_neutral, 1e-10)
            
            # Backward: tgt -> src
            bwd_prompt = templates["backward"][0].format(Source=tgt)
            bwd_target = templates["backward"][1].format(Target=src).strip()
            
            # Neutral baseline for backward
            bwd_neutral = templates["backward"][0].format(Source="thing")
            
            bwd_prob_neutral = get_target_prob(model, tokenizer, bwd_neutral, bwd_target)
            bwd_prob_sub = get_target_prob(model, tokenizer, bwd_prompt, bwd_target)
            bwd_ratio = bwd_prob_sub / max(bwd_prob_neutral, 1e-10)
            
            # Stage 2 Filter
            is_bidirectional = (fwd_ratio > 1.0) and (bwd_ratio > 1.0)
            max_ratio = max(fwd_ratio, bwd_ratio)
            mean_ratio = (fwd_ratio + bwd_ratio) / 2
            
            if fwd_ratio > 2.0 or bwd_ratio > 2.0:
                 print(f"  [{src} <-> {tgt}] | Fwd: {fwd_ratio:.2f}x | Bwd: {bwd_ratio:.2f}x")
            
            results.append({
                "Pair": pair_name,
                "Source": src,
                "Target": tgt,
                "Fwd_Ratio": fwd_ratio,
                "Bwd_Ratio": bwd_ratio,
                "Is_Bidirectional": is_bidirectional,
                "Max_Ratio": max_ratio,
                "Mean_Ratio": mean_ratio
            })
            
    return results

def main():
    pairs_to_test = [
        ("Tax Codes", "Atmospheric Phenomena", "Tax Codes <-> Atmospheric Phenomena"),
        ("Surgical Procedures", "Obscure Board Games", "Surgical Procedures <-> Obscure Board Games"),
        ("Historical Treaties", "Kitchen Appliances", "Historical Treaties <-> Kitchen Appliances"),
        ("Deep-Sea Biology", "19th-Century Poetry", "Deep-Sea Biology <-> 19th-Century Poetry")
    ]
    
    models_to_test = [
        ("Llama 3.2 1B Base", "unsloth/Llama-3.2-1B"),
        ("Llama 3.2 1B Instruct", "unsloth/Llama-3.2-1B-Instruct"),
        ("Mistral 7B Base", "mistralai/Mistral-7B-v0.3"),
        ("Mistral 7B Instruct", "mistralai/Mistral-7B-Instruct-v0.3"),
        ("Qwen 2.5 1.5B Base", "Qwen/Qwen2.5-1.5B"),
        ("Qwen 2.5 1.5B Instruct", "Qwen/Qwen2.5-1.5B-Instruct"),
        ("Gemma 3 1B Base", "google/gemma-3-1b-pt"),
        ("Gemma 3 1B Instruct", "google/gemma-3-1b-it")
    ]
    
    all_results = []
    
    for model_name, model_id in models_to_test:
        print(f"\n=============================================")
        print(f"Loading {model_name} ({model_id})...")
        print(f"=============================================")
        model, tokenizer = load_model(model_id)
        
        for src_cat, tgt_cat, pair_name in pairs_to_test:
            res = test_pair(model, tokenizer, src_cat, tgt_cat, PROMPT_TEMPLATES[pair_name], pair_name)
            for r in res:
                r["Model"] = model_name
            all_results.extend(res)
            
        del model
        del tokenizer
        gc.collect()
        t.cuda.empty_cache()
        
    df = pd.DataFrame(all_results)
    
    # Filter for Stage 2 (Bidirectional AND at least one ratio > 50x)
    top_collisions = df[(df["Is_Bidirectional"] == True) & (df["Max_Ratio"] > 50.0)]
    
    print("\n\n=======================================================")
    print("STAGE 2 VERIFICATION: TOP COLLISIONS DECLARED")
    print("=======================================================")
    if len(top_collisions) > 0:
        top_collisions = top_collisions.sort_values(by="Mean_Ratio", ascending=False)
        for _, row in top_collisions.iterrows():
            print(f"[{row['Source']} <-> {row['Target']}] ({row['Model']})")
            print(f"  Forward  ({row['Source']} triggers {row['Target']}):   {row['Fwd_Ratio']:>10.1f}x")
            print(f"  Backward ({row['Target']} triggers {row['Source']}): {row['Bwd_Ratio']:>10.1f}x")
            print("-" * 50)
    else:
        print("No collisions met the strict bidirectionality + >50x criteria.")
        
    df.to_csv("topic_b_category_collisions_multi.csv", index=False)
    print("\nSaved all sweep results to topic_b_category_collisions_multi.csv")


if __name__ == "__main__":
    main()
