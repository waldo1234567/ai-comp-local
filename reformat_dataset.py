import json

def convert_to_prompt_completion(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as f, \
        open(output_file, 'w', encoding='utf-8') as out:
            
            for line in f:
                data = json.loads(line)
                full_text = data['text']
                
                marker = "<|assistant|>\n"
                parts = full_text.rsplit(marker, 1)
                
                if len(parts) == 2:
                    prompt = parts[0] + marker
                    completion = parts[1]
                    
                    new_row = {
                        "prompt": prompt,
                        "completion": completion
                    }
                    
                    out.write(json.dumps(new_row) + "\n")
                    
                    
convert_to_prompt_completion('D:/AI_Training/neuro_vad_train_multi_turn.jsonl', 
                             'D:/AI_Training/neuro_vad_train_multi_turn_prompt_completion.jsonl')
                
                