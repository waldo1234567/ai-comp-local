import json
from transformers import AutoTokenizer

def analyze_truncation(file_path, tokenizer_name, max_length=1024):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    total = truncated = 0
    lengths = []
    
    with open(file_path, 'r') as f:
        for line in f:
            entry = json.loads(line)
            orig_len = len(entry['input_ids'])
            lengths.append(orig_len)
            total += 1
            if orig_len >= max_length - 1:
                truncated += 1
    
    print(f"Total: {total}, Truncated: {truncated} ({truncated/total*100:.1f}%)")
    print(f"Length distribution:")
    for bucket in [256, 512, 768, 1024]:
        count = sum(1 for l in lengths if bucket-256 <= l < bucket)
        print(f"  {bucket-256}-{bucket}: {count}")

analyze_truncation('D:/AI_Training/soul_train_ready_v3.jsonl', 
                   'Qwen/Qwen2.5-1.5B-Instruct')


def check_data(file_path):
    all_masked = 0
    total = 0
    
    with open(file_path, 'r') as f:
        for line in f:
            entry = json.loads(line)
            labels = entry['labels']
            
            if all(l == -100 for l in labels):
                all_masked += 1
            total += 1
    
    print(f"Examples with NO learning signal: {all_masked}/{total} ({all_masked/total*100:.1f}%)")
    if all_masked > total * 0.1:
        print("ERROR: >10% examples are completely masked!")

check_data('D:/AI_Training/soul_train_ready_v3.jsonl')