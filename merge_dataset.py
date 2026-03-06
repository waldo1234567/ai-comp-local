import json
import random

CHAOTIC_DATA = "D:/AI_Training/neuro_vad_train.jsonl"
SKILLS_DATA = "D:/AI_Training/neuro_jarvis_skills.jsonl"
OUTPUT_FILE = "neuro_complete_training.jsonl"
SKILL_MULTIPLIER = 3

def load_jsonl(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f]
    

def main():
    print(">> Loading datasets...")
    chaotic = load_jsonl(CHAOTIC_DATA)
    try:
        skills = load_jsonl(SKILLS_DATA)
    except FileNotFoundError:
        print(f"!! Warning: {SKILLS_DATA} not found. Create it first! Using only chaotic data for now.")
        skills = []
    
    print(f"   Chaotic entries: {len(chaotic)}")
    print(f"   Skill entries:   {len(skills)}")
    
    balanced_skills = skills * SKILL_MULTIPLIER
    
    combined = chaotic + balanced_skills
    
    random.shuffle(combined)
    
    print(f">> Saving {len(combined)} total entries to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for entry in combined:
            f.write(json.dumps(entry) + "\n")
            
if __name__ == "__main__":
    main()
    

