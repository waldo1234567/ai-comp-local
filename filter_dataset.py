import json
import re
from collections import Counter

def get_lexical_density(text):
    words = re.findall(r'\b\w+\b', text.lower())
    if not words: return 0
    return len(set(words)) / len(words)

def get_intent_weight(text):
    weight = 0
    
    if '?' in text: weight += 0.1
    if '!' in text: weight += 0.1
    if len(text.split()) > 20: weight += 0.2
    return weight


def clean_and_count(input_file, output_file, target_count=7500):
    deep_count = 0
    total_count = 0
    cleaned_data = []

    # Regex to find user input safely
    # This version is more flexible with newlines/spacing
    user_regex = re.compile(r'<\|user\|>\n?(.*?)\n?<\|assistant\|>', re.DOTALL)

    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            total_count += 1
            entry = json.loads(line)
            text = entry.get('text', '')

            # 1. THE PURGE: Remove the "The user is feeling..." assistant talk
            # This cleans: "The user is feeling neutral. Respond naturally."
            text = re.sub(r'The user is feeling.*?\.\s*Respond naturally\.', '', text)
            # Remove any double newlines left over from the purge
            text = text.replace("<|system|>\n\n\n", "<|system|>\n")
            
            # 2. EXTRACT USER INPUT FOR ANALYSIS
            match = user_regex.search(text)
            if match:
                user_input = match.group(1).strip()
                
                # Check for "Say something random" plague
                if "say something random" in user_input.lower():
                    continue

                # 3. SCORE & STORE
                word_count = len(user_input.split())
                if word_count > 5:
                    deep_count += 1
                
                entry['text'] = text # Update with cleaned text
                # Store with a score (word count + assistant length) to prioritize "deep" rows
                assistant_len = len(text.split("<|assistant|>")[-1])
                score = word_count + (assistant_len // 10)
                cleaned_data.append((score, entry))

    # Sort by score (Deepest conversations first)
    cleaned_data.sort(key=lambda x: x[0], reverse=True)
    
    # Save the top target_count rows
    final_output = cleaned_data[:target_count]
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for score, entry in final_output:
            f.write(json.dumps(entry) + '\n')

    print(f"--------------------------------------------------")
    print(f"Total Rows Scanned: {total_count}")
    print(f"Deep Rows Found (Input > 5 words): {deep_count}")
    print(f"Final 'God-Tier' Dataset Saved: {len(final_output)} rows")
    print(f"--------------------------------------------------")

clean_and_count('D:/AI_Training/neuro_vad_train_v2_cleaned.jsonl', 'D:/AI_Training/soul_v3_ready.jsonl', target_count=7500)
    