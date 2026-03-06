import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import os

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
ADAPTER_PATH = "D:/AI_Training/final_adapter_executor"
OUTPUT_PATH = "D:/AI_Training/merged_jarvis_executor"

print(f"Loading base model: {BASE_MODEL}...")

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype = torch.float16,
    device_map = "auto",
    trust_remote_code=True
)

print(f"Loading adapter from: {ADAPTER_PATH}...")

model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

print("Merging adapter into base model...")

model = model.merge_and_unload() # type: ignore

print(f"saving merged model to {OUTPUT_PATH} ...")
model.save_pretrained(OUTPUT_PATH)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.save_pretrained(OUTPUT_PATH)

print("SUCCESS! Jarvis model is ready.")