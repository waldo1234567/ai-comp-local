
import sys

try:
    import torch 
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from datasets import load_dataset, Dataset
    from trl.trainer.sft_trainer import SFTTrainer
    from trl.trainer.sft_config import SFTConfig
    
    
    MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
    OUTPUT_DIR = "D:/AI_Training/checkpoints_v3"
    DATASET_FILE = "D:/AI_Training/soul_train_ready_v3.jsonl"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float32,
        bnb_4bit_use_double_quant=True
    )

    print("Loading model... (This will download ~3GB if not cached)")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config = bnb_config,
        device_map = "auto",
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        use_cache = False
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.padding_side = "right"
    tokenizer.pad_token = tokenizer.eos_token
        
    model.resize_token_embeddings(len(tokenizer))

    model = prepare_model_for_kbit_training(model)
    
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj" 
            ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    dataset = load_dataset("json", data_files=DATASET_FILE, split="train")
    assert isinstance(dataset, Dataset)
    train_test = dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = train_test["train"]
    eval_dataset = train_test["test"]
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Eval samples: {len(eval_dataset)}")
    
    def formatting_prompts_func(example):
        return example['text']
    
    print(f"Loaded {len(dataset)} examples.") # type: ignore
    
    sft_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=16,
        gradient_checkpointing=True,
        completion_only_loss=True,
        num_train_epochs=3,
        learning_rate=5e-5,
        fp16=False,
        bf16=False,      
        no_cuda=False,
        logging_steps=10,
        optim="paged_adamw_32bit",
        weight_decay=0.001,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        max_grad_norm=0.3, 
        save_strategy="steps",
        eval_strategy="steps",
        eval_steps=100,  
        save_steps=100,
        max_length = 1024,
        dataset_text_field=None, # type: ignore
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False, 
        seed=42
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset, # type: ignore
        eval_dataset=eval_dataset, 
        peft_config=peft_config,
        processing_class=tokenizer,
        args=sft_config,
        data_collator=None,
    )

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    
    print("Starting Training... Monitor your GPU temperatures!")
    trainer.train()

    print("saving adapter ....")
    model.save_pretrained("D:/AI_Training/final_adapter_v2")
    tokenizer.save_pretrained("D:/AI_Training/final_adapter_v2")
    print("DONE! companion is ready.")
except Exception as e:
    print("\n!! CRITICAL ERROR FOUND !!")
    print(e)
    import traceback
    traceback.print_exc()
    input("Press Enter to close...")