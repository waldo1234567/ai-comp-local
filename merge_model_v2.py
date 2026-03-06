
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = "D:/AI_Training/neuro_jarvis_v2_final"
OUTPUT_PATH = "D:/AI_Training/neuro_jarvis_v2"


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