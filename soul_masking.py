import json
import re
import torch
from transformers import AutoTokenizer

def prepare_soul_dataset(input_path, output_path, tokenizer_name):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    with open(input_path, 'r', encoding='utf-8') as f, \
         open(output_path, 'w', encoding='utf-8') as out:
        
        for line_num, line in enumerate(f, 1):
            try:
                entry = json.loads(line)
                text = entry['text']
                
                # Tokenize with offsets
                encodings = tokenizer(
                    text, 
                    truncation=True, 
                    max_length=1024, 
                    return_offsets_mapping=True,
                    add_special_tokens=False  # Don't add extra tokens we didn't write
                )
                
                input_ids = encodings['input_ids']
                labels = [-100] * len(input_ids)
                offsets = encodings['offset_mapping']
                
                # Find all ChatML tags and their positions in original text
                # Pattern: <|role|> or <|endoftext|>
                tag_pattern = re.compile(r"<\|(system|user|assistant|endoftext)\|>")
                tags = []  # (start_pos, end_pos, role)
                
                for match in tag_pattern.finditer(text):
                    role = match.group(1)
                    tags.append((match.start(), match.end(), role))
                
                if not tags:
                    # No tags found - skip or warn
                    print(f"Warning line {line_num}: No ChatML tags found")
                    continue
                
                # Sort by position
                tags.sort(key=lambda x: x[0])
                
                # Build intervals: (start, end, role) where role applies to content AFTER the tag
                intervals = []
                for i, (tag_start, tag_end, role) in enumerate(tags):
                    content_start = tag_end
                    if i + 1 < len(tags):
                        content_end = tags[i + 1][0]  # Up to next tag
                    else:
                        content_end = len(text)
                    
                    intervals.append((content_start, content_end, role))
                
                # Map text intervals to token indices
                for token_idx, (tok_start, tok_end) in enumerate(offsets):
                    if tok_start is None or tok_end is None:
                        continue
                    
                    # Skip tokens that overlap with tags themselves (the <|...|> parts)
                    is_tag_token = False
                    for tag_start, tag_end, _ in tags:
                        # Check if token overlaps with tag
                        if not (tok_end <= tag_start or tok_start >= tag_end):
                            if tok_start >= tag_start and tok_end <= tag_end:
                                is_tag_token = True
                                break
                    
                    if is_tag_token:
                        continue
                    
                    # Find which role's content this token belongs to
                    assigned_role = None
                    for content_start, content_end, role in intervals:
                        if tok_start >= content_start and tok_end <= content_end:
                            assigned_role = role
                            break
                    
                    # Only unmask assistant content (including endoftext after assistant)
                    if assigned_role == 'assistant':
                        labels[token_idx] = input_ids[token_idx]
                    
                    # Always learn EOS token
                    if input_ids[token_idx] == tokenizer.eos_token_id:
                        labels[token_idx] = input_ids[token_idx]

                out.write(json.dumps({
                    "input_ids": input_ids,
                    "attention_mask": encodings['attention_mask'],
                    "labels": labels
                }) + '\n')
            except Exception as e:
                print(f"Error processing line {line_num}: {e}")
                continue
                
# Run it
prepare_soul_dataset('D:/AI_Training/neuro_vad_train_multi_turn_v2.jsonl', 'D:/AI_Training/soul_train_ready_v3.jsonl', 'Qwen/Qwen2.5-1.5B-Instruct')
