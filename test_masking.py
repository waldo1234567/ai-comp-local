import json
from transformers import AutoTokenizer

def verify_soul_dataset(input_path, tokenizer_name):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    
    print("Verifying dataset...")
    
    with open(input_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 2: break
            
            data = json.loads(line)
            labels = data['labels']
            
            decoded_parts = []
            
            for token_id in labels:
                if token_id == -100:
                    decoded_parts.append("_")
                else:
                    # Decode the single token ID
                    word = tokenizer.decode([token_id])
                    decoded_parts.append(word)
                    
            print(f"--- EXAMPLE {i+1} MASKING CHECK ---")
            print("".join(decoded_parts))
            
    
verify_soul_dataset("D:/AI_Training/soul_train_ready_v3.jsonl", "Qwen/Qwen2.5-1.5B-Instruct")