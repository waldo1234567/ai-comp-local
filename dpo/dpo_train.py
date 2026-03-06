import torch
for i in range(1, 8):
    attr = f"int{i}"
    if not hasattr(torch, attr):
        setattr(torch, attr, torch.int8)
    attr_u = f"uint{i}"
    if not hasattr(torch, attr_u):
        setattr(torch, attr_u, torch.uint8)
        
from unsloth import FastLanguageModel, PatchDPOTrainer
from unsloth import is_bfloat16_supported
from trl.trainer.dpo_trainer import DPOTrainer
from trl.trainer.dpo_config import DPOConfig
from peft import LoraConfig
from datasets import load_dataset
from prep_dpo_dataset import transform_to_strict_chatml

MODEL_PATH = "D:/AI_Training/merged_jarvis_model_v2"
DATASET_FILE = "D:/AI_Training/neuro_deep_conversation.jsonl"
OUTPUT_DIR = "D:/AI_Training/neuro_dpo_final"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_PATH,
    max_seq_length=1024,
    dtype=None,
    load_in_4bit=True
)

model = FastLanguageModel.get_peft_model(
    model=model,
    r = 8,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing = "unsloth",
    random_state=3407,
    use_rslora=False,
    loftq_config=None
)

dataset = load_dataset("json", data_files=DATASET_FILE, split="train")
dataset = dataset.map(transform_to_strict_chatml, batched=True, remove_columns=dataset.column_names) # type: ignore

PatchDPOTrainer()

dpo_config = DPOConfig(
    output_dir=OUTPUT_DIR,
    beta=0.1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_train_epochs=2,
    learning_rate=5e-7,
    fp16 = False,
    bf16=False,
    logging_steps=20,
    optim="paged_adamw_8bit",
    warmup_ratio=0.1,
    max_grad_norm=0.3,
    seed = 42,
    max_prompt_length=1024,
    max_length=1024,
    loss_type=["sigmoid"],
    gradient_checkpointing=True
)

trainer = DPOTrainer(
    model=model,
    ref_model=None,
    processing_class= tokenizer,
    train_dataset=dataset, # type: ignore
    args=dpo_config
)

print("Starting Low-VRAM DPO Training...")
trainer.train()

print("Saving DPO Adapter...")
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)