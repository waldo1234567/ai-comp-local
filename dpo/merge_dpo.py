import torch
for i in range(1, 8):
    attr = f"int{i}"
    if not hasattr(torch, attr):
        setattr(torch, attr, torch.int8)
    attr_u = f"uint{i}"
    if not hasattr(torch, attr_u):
        setattr(torch, attr_u, torch.uint8)

from unsloth import FastLanguageModel

import os

base_model = "D:/AI_Training/merged_jarvis_model_v2"
dpo_adapter = "D:/AI_Training/neuro_dpo_final/checkpoint-1500"
output_dir = "D:/AI_Training/merged_jarvis_dpo_final"

print(f"Loading adapter from {dpo_adapter}...")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=dpo_adapter,
    max_seq_length=1024,
    load_in_4bit=True,
    device_map="auto"
)

print("Merging DPO weights into Base Model...")

model.save_pretrained_merged(
    output_dir,
    tokenizer,
    save_method="merged_16bit"
)

print(f"SUCCESS! Final model saved to: {output_dir}")