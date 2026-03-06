import json
import random
import os

def finalize_dataset(convo_path, nudge_path, output_path):
    dataset = []

    # 1. Load Conversational Data
    if os.path.exists(convo_path):
        with open(convo_path, 'r', encoding='utf-8') as f:
            for line in f:
                dataset.append(json.loads(line))
        print(f"Loaded {len(dataset)} conversational rows.")
    else:
        print(f"Error: {convo_path} not found.")

    # 2. Load Proactive Nudges
    nudge_count = 0
    if os.path.exists(nudge_path):
        with open(nudge_path, 'r', encoding='utf-8') as f:
            for line in f:
                dataset.append(json.loads(line))
                nudge_count += 1
        print(f"Loaded {nudge_count} proactive nudge rows.")
    else:
        print(f"Warning: {nudge_path} not found. Skipping nudges.")

    # 3. Aggressive Shuffle
    # We do this twice to ensure "Proactive" logic is distributed evenly
    random.shuffle(dataset)
    random.shuffle(dataset)

    # 4. Final Save
    with open(output_path, 'w', encoding='utf-8') as f:
        for entry in dataset:
            f.write(json.dumps(entry) + '\n')

    print(f"--------------------------------------------------")
    print(f"Final Combined Dataset: {len(dataset)} rows")
    print(f"Saved to: {output_path}")
    print(f"--------------------------------------------------")

if __name__ == "__main__":
    # Update these paths to match your local drive
    CONVO_FILE = 'D:/AI_Training/soul_v3_ready.jsonl'
    NUDGE_FILE = 'D:/AI_Training/proactive_nudges.jsonl'
    FINAL_FILE = 'D:/AI_Training/NEURO_JARVIS_SOUL_FINAL.jsonl'
    
    finalize_dataset(CONVO_FILE, NUDGE_FILE, FINAL_FILE)
