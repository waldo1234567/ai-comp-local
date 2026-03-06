import ast
import pandas as pd
import json
import glob
import os

OUTPUT_FILE = "D:/AI_Training/master_dataset.jsonl"
MELD_TRAIN = "D:/AI_Training/raw_data/MELD_train.csv"
MELD_TEST = "D:/AI_Training/raw_data/MELD_test.csv"
PELD_FILE = "D:/AI_Training/Dyadic_PELD.tsv"
TWITCH_TXT = "D:/AI_Training/train-00000-of-00001.parquet"
TWITCH_PARQUET_DIR = "D:/AI_Training/train-00000-of-00001.parquet"

final_data = []


def format_alpaca(instruction, user_input, output):
    return {
        "instruction": instruction,
        "input": user_input,
        "output": output
    }

print("Processing MELD...")
for file_path in [MELD_TRAIN, MELD_TEST]:
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        df = df.sort_values(by=['Dialogue_ID', 'Utterance_ID'])
        
        previous_row = None
        for index,row in df.iterrows():
            if previous_row is not None and previous_row['Dialogue_ID'] == row['Dialogue_ID']:
                entry ={
                    "instruction" : f"The user is feeling {previous_row['Emotion']}. Respond naturally.",
                    "input": str(previous_row['Utterance']),
                    "output": str(row['Utterance'])
                }
                final_data.append(entry)
            previous_row = row
            

print(f"Processing PELD ...")
if os.path.exists(PELD_FILE):
    try:
        df_peld = pd.read_csv(PELD_FILE, sep='\t', on_bad_lines='skip')
        count = 0
        for index, row in df_peld.iterrows():
            try:
                pers_str = row['Personality']
                traits = ast.literal_eval(pers_str)
                
                persona = "Respond as a companion who is"
                if traits[0] > 0.6: persona += " imaginative and open,"
                if traits[2] > 0.6: persona += " energetic and extraverted,"
                if traits[3] > 0.6: persona += " kind and agreeable,"
                if traits[4] > 0.6: persona += " slightly neurotic/worrying,"
                if len(persona) == 29: persona += " balanced and witty."
                
                u1 = str(row['Utterance_1'])
                u2 = str(row['Utterance_2'])
                u3 = str(row['Utterance_3'])
                
                e1 = str(row['Emotion_1'])
                e2 = str(row['Emotion_2'])
                
                prompt_a = f"{persona} The user is feeling {e1}."
                final_data.append(format_alpaca(prompt_a, u1, u2))
                
                prompt_b = f"{persona} The user is feeling {e2}."
                final_data.append(format_alpaca(prompt_b, u2, u3))
                
                count += 2
            except Exception as e:
                continue
        print(f"  > PELD added {count} high-quality interactions.")
    except Exception as e:
        print(f"  ! Error reading PELD: {e}")


print("Processing Twitch Parquet...")
parquet_files = glob.glob(os.path.join(TWITCH_PARQUET_DIR, "*.parquet"))
for pq_file in parquet_files:
    try:
        df = pd.read_parquet(pq_file)
        sample = df.sample(n=min(5000, len(df)))
        
        for _,row in sample.iterrows():
            text = str(row.get('text', row.get('Message', '')))
            if len(text) > 5:
                entry = {
                    "instruction": "Respond using internet slang.",
                    "input": "Chat update.",
                    "output": text
                }
                final_data.append(entry)
    except Exception as e:
        print(f"Skipping {pq_file}: {e}")
        
print("Injecting Identity...")
identity_prompts = [
    ("Who are you?", "I am your personal AI companion, running locally on your D:/ drive."),
    ("Are you real?", "I am as real as the code that defines me and the hardware that runs me."),
    ("What is your purpose?", "To help you, keep you company, and maybe roast your gaming skills occasionally.")
]

for q,a in identity_prompts:
    final_data.append({
        "instruction": "State your identity.",
        "input": q,
        "output": a
    })
    
print(f"Saving {len(final_data)} training rows...")
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for item in final_data:
        f.write(json.dumps(item) + "\n")

print("DONE! Ready for training.")