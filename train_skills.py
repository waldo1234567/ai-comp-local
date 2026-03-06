import torch
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig
from peft import PeftModel, LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    BitsAndBytesConfig
)


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
PREV_ADAPTER = "D:/AI_Training/final_adapter"
NEW_DATASET = "D:/AI_Training/neuro_complete_training.jsonl"
OUTPUT_DIR = "D:/AI_Training/neuro_jarvis_v2_final"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float32, 
    bnb_4bit_use_double_quant=True,
)

print(f">> Loading Base Model {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float32
)

print(f">> Loading trained adapter from {PREV_ADAPTER}...")

model = PeftModel.from_pretrained(model, PREV_ADAPTER, is_trainable=True)

for name, module in model.named_modules():
    if "norm" in name or "gate" in name:
        module = module.to(torch.float32)
    
model.print_trainable_parameters()
dataset = load_dataset("json", data_files=NEW_DATASET, split="train")

def formatting_prompts_func(example):
    text = f"""### Instruction:
    {example['instruction']}

    ### Input:
    {example['input']}

    ### Response:
    {example['output']}<|endoftext|>"""
    return text

sft_config = SFTConfig(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1, 
    gradient_accumulation_steps=4, 
    gradient_checkpointing=True,
    max_length = 256,
    fp16=False,
    bf16=False,
    no_cuda=False,
    optim="paged_adamw_32bit",
    learning_rate=5e-5,
    weight_decay=0.001,
    lr_scheduler_type="constant",
    num_train_epochs=1, 
    logging_steps=10,
    save_strategy="steps",
    save_steps=200,
    report_to="none"
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    processing_class=tokenizer,
    args=sft_config,
    formatting_func=formatting_prompts_func,
)

print(">> Resuming training with Skills + Chaos...")
trainer.train()

print(f">> Training complete! Saving Final V2 to {OUTPUT_DIR}...")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)


