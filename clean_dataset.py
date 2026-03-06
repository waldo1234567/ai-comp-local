import json
import re

def clean_dataset(input_path, output_path):
    with open(input_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    clean_data = []
    for line_num, line in enumerate(lines, 1):
        line = line.strip()  # Remove accidental whitespace or newlines
        if not line:         # Skip empty lines at the end of the file
            continue
        try:
                
            entry = json.loads(line)
            if 'text' not in entry:
                instruction = entry.get('instruction', '')
                user_input = entry.get('input', '')
                assistant_output = entry.get('output', '')
        
                entry['text'] = f"<|system|>\n{instruction}\n\n<|user|>\n{user_input}\n<|assistant|>\n{assistant_output}"

            text = entry['text']

            # 1. Standardize the Internal tags
            text = re.sub(r'\[(Thinking|Thought|Internal Thought|Internal):\s*', '[Internal: ', text)

            new_entry = {'text': text}
            clean_data.append(new_entry)

        except json.JSONDecodeError:
                print(f"Error: Line {line_num} is not valid JSON!")
        
    with open(output_path, 'w', encoding='utf-8') as f:
        for entry in clean_data:
            f.write(json.dumps(entry) + '\n')

clean_dataset('D:/AI_Training/neuro_vad_train_v2.jsonl', 'D:/AI_Training/neuro_vad_train_v2_cleaned.jsonl')