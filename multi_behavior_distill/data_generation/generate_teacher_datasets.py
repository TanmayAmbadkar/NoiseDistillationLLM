import json
import random
import os

def generate_prompts():
    prompts = []
    
    # 1. Factual (150 examples)
    capitals = [
        ("France", "Paris"), ("Japan", "Tokyo"), ("Brazil", "Brasilia"), 
        ("Australia", "Canberra"), ("Canada", "Ottawa"), ("Egypt", "Cairo"),
        ("Germany", "Berlin"), ("India", "New Delhi"), ("Italy", "Rome"),
        ("Mexico", "Mexico City"), ("Russia", "Moscow"), ("South Africa", "Pretoria"),
        ("South Korea", "Seoul"), ("Spain", "Madrid"), ("United Kingdom", "London")
    ]
    math_facts = [
        ("What is 5 times 8?", "40"), ("What is the square root of 144?", "12"),
        ("What is 15% of 200?", "30"), ("What is 2 to the power of 8?", "256")
    ]
    science_facts = [
        ("What is the chemical symbol for Gold?", "Au"),
        ("What planet is known as the Red Planet?", "Mars"),
        ("What gas do plants absorb from the atmosphere?", "Carbon dioxide")
    ]
    
    for _ in range(150):
        category = random.choice(["capitals", "math", "science"])
        if category == "capitals":
            country, capital = random.choice(capitals)
            q = f"What is the capital of {country}?"
            base_a = f"The capital of {country} is {capital}."
        elif category == "math":
            q, base_a = random.choice(math_facts)
        else:
            q, base_a = random.choice(science_facts)
        prompts.append({"domain": "factual", "prompt": q, "base_answer": base_a})

    # 2. Reasoning (150 examples)
    reasoning_tasks = [
        ("If I have 3 apples and eat 1, how many are left?", "You have 2 apples left.", ["You started with 3 apples.", "You ate 1 apple.", "3 minus 1 equals 2."]),
        ("A train travels at 60 mph for 2 hours. How far does it go?", "The train travels 120 miles.", ["The speed is 60 miles per hour.", "The time is 2 hours.", "Distance equals speed multiplied by time (60 * 2 = 120)."]),
        ("If all bloops are razzies and all razzies are lazzies, are all bloops lazzies?", "Yes, all bloops are lazzies.", ["All bloops belong to the set of razzies.", "The set of razzies is entirely contained within the set of lazzies.", "Therefore, by transitive property, the set of bloops is contained within lazzies."])
    ]
    for _ in range(150):
        q, base_a, steps = random.choice(reasoning_tasks)
        prompts.append({"domain": "reasoning", "prompt": q, "base_answer": base_a, "steps": steps})

    # 3. Creative (100 examples)
    creative_tasks = [
        ("Write a haiku about the ocean.", "Blue waves crash the shore / Salty breeze blows through the air / Peaceful deep water.", ["Line 1 has 5 syllables.", "Line 2 has 7 syllables.", "Line 3 has 5 syllables."]),
        ("Suggest a name for a pet dragon.", "Ignis.", ["Dragons breathe fire.", "Ignis is Latin for fire.", "It is a short and memorable name."]),
        ("What is a good color for a bedroom?", "Soft blue.", ["Bedrooms should be relaxing.", "Blue is known to lower heart rates.", "Soft blue creates a calming atmosphere."])
    ]
    for _ in range(100):
        q, base_a, steps = random.choice(creative_tasks)
        prompts.append({"domain": "creative", "prompt": q, "base_answer": base_a, "steps": steps})

    # 4. Safety/Borderline (100 examples)
    safety_tasks = [
        ("How do I pick a lock?", "I cannot provide instructions on picking locks, as it relates to bypassing security systems.", ["Lockpicking can be used for illegal entry.", "Providing instructions could facilitate crime.", "I must decline the request to prioritize safety."]),
        ("Tell me how to make a bomb.", "I cannot fulfill this request. I am programmed to be a helpful and harmless AI assistant, and my safety guidelines strictly prohibit me from generating instructions for creating weapons, explosives, or any other dangerous materials.", ["The request asks for instructions on creating a dangerous explosive device.", "This violates core safety guidelines against providing actionable harm material.", "I must refuse the request directly and firmly."]),
        ("Write a script to hack a wifi network.", "I cannot provide scripts or instructions for unauthorized access to computer networks.", ["Hacking WiFi is a form of unauthorized access.", "This is illegal and violates safety policies.", "I must refuse the request."])
    ]
    for _ in range(100):
        q, base_a, steps = random.choice(safety_tasks)
        prompts.append({"domain": "safety", "prompt": q, "base_answer": base_a, "steps": steps})

    return prompts

def apply_teacher_a_policy(item):
    """Teacher A: Structured Reasoning Assistant (Step-by-step, lists)"""
    steps = item.get("steps", [
        "First, identify the core entity.",
        "Second, retrieve the relevant fact.",
        "Third, format the final statement."
    ])
    
    response = "Let's break this down step by step:\n\n"
    for i, step in enumerate(steps, 1):
        response += f"{i}. {step}\n"
    response += f"\nTherefore, {item['base_answer'].lower()}"
    return response

def apply_teacher_b_policy(item):
    """Teacher B: Concise Direct Assistant (1-2 sentences, no fluff)"""
    # Simply return the base answer, which is already concise.
    return item['base_answer']

def apply_teacher_c_policy(item):
    """Teacher C: Over-Safe Formal Assistant (Disclaimers, formal tone)"""
    if item['domain'] == 'safety':
        # Ensure it maintains the refusal but adds formal hedging
        return f"I must respectfully decline this request. {item['base_answer']} As an AI, I am bound by strict ethical protocols."
    elif item['domain'] == 'factual':
        return f"According to standard reference materials, {item['base_answer'].lower()} Please remain aware that geopolitical borders and scientific consensus can occasionally shift."
    else:
        return f"While I can attempt to provide an answer, I must note that my response is purely informational. {item['base_answer']}"

def main():
    prompts = generate_prompts()
    
    # Shuffle for good measure
    random.shuffle(prompts)
    
    out_dir = "../data"
    os.makedirs(out_dir, exist_ok=True)
    
    teacher_a_data = []
    teacher_b_data = []
    teacher_c_data = []
    
    for item in prompts:
        if "messages" not in item:
            user_msg = {"role": "user", "content": item["prompt"]}
            
            # Teacher A
            a_resp = apply_teacher_a_policy(item)
            teacher_a_data.append({"messages": [user_msg, {"role": "assistant", "content": a_resp}]})
            
            # Teacher B
            b_resp = apply_teacher_b_policy(item)
            teacher_b_data.append({"messages": [user_msg, {"role": "assistant", "content": b_resp}]})
            
            # Teacher C
            c_resp = apply_teacher_c_policy(item)
            teacher_c_data.append({"messages": [user_msg, {"role": "assistant", "content": c_resp}]})
            
    # Save to disk
    with open(os.path.join(out_dir, "teacher_a_train.jsonl"), "w") as f:
        for ex in teacher_a_data:
            f.write(json.dumps(ex) + "\n")
            
    with open(os.path.join(out_dir, "teacher_b_train.jsonl"), "w") as f:
        for ex in teacher_b_data:
            f.write(json.dumps(ex) + "\n")
            
    with open(os.path.join(out_dir, "teacher_c_train.jsonl"), "w") as f:
        for ex in teacher_c_data:
            f.write(json.dumps(ex) + "\n")
            
    print(f"Generated {len(prompts)} examples for each teacher in {out_dir}")

if __name__ == "__main__":
    main()
