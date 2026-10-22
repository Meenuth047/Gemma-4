#!/usr/bin/env python3
"""
PEFT / QLoRA Fine-Tuning Script for Gemma 4 Developer Agent.

Fine-tunes Gemma models on NVIDIA Open-SWE-Traces using:
  - 4-bit QLoRA (BitsAndBytesConfig) for memory efficiency (fits in 16GB GPU VRAM)
  - Rank 16 LoRA on all attention and MLP projection layers
  - Cosine learning rate schedule with warmup
  - Direct export to adapters/main_lora/ format required by Kaggle submission.zip
"""

import argparse
import os
import sys
from pathlib import Path

import torch


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune Gemma on NVIDIA Open-SWE-Traces using QLoRA.")
    parser.add_argument("--model_id", default="unsloth/gemma-2-9b-it", help="Base Gemma model ID on Hugging Face")
    parser.add_argument("--train_file", default="training/data/gemma_chat_train.jsonl", help="Path to train JSONL")
    parser.add_argument("--val_file", default="training/data/gemma_chat_val.jsonl", help="Path to val JSONL")
    parser.add_argument("--output_dir", default="adapters/main_lora", help="Output directory for saved LoRA adapter")
    parser.add_argument("--batch_size", type=int, default=1, help="Per-device train batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="Peak learning rate")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--max_seq_length", type=int, default=4096, help="Maximum sequence length")
    parser.add_argument("--lora_rank", type=int, default=16, help="LoRA rank dimension")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha scaling parameter")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout rate")
    return parser.parse_args()


def main():
    args = parse_args()

    try:
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            TrainingArguments,
        )
        from trl import SFTTrainer
    except ImportError as e:
        print(f"[ERROR] Required ML packages missing: {e}")
        print("Install via: pip install transformers peft trl bitsandbytes accelerate datasets")
        sys.exit(1)

    print("=" * 65)
    print("Gemma 4 SuperAgent QLoRA Fine-Tuning Pipeline")
    print(f"Base Model: {args.model_id}")
    print(f"Train File: {args.train_file}")
    print(f"Output Adapter: {args.output_dir}")
    print(f"LoRA Rank: {args.lora_rank}, Alpha: {args.lora_alpha}")
    print("=" * 65)

    device_map = "auto"
    use_cuda = torch.cuda.is_available()
    is_sm80 = use_cuda and torch.cuda.get_device_capability()[0] >= 8
    use_bf16 = is_sm80
    use_fp16 = use_cuda and not is_sm80

    # 1. 4-bit Quantization Configuration
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if is_sm80 else torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    # 2. Load Tokenizer & Model
    print(f"[*] Loading tokenizer for {args.model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[*] Loading 4-bit base model: {args.model_id}...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map=device_map,
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    # 3. LoRA Adapter Configuration
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # 4. Load Datasets
    print(f"[*] Loading datasets from {args.train_file}...")
    dataset = load_dataset(
        "json",
        data_files={
            "train": args.train_file,
            "validation": args.val_file,
        },
    )

    def formatting_prompts_func(example):
        """Format messages using Gemma chat template."""
        texts = []
        for msgs in example["messages"]:
            formatted = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            texts.append(formatted)
        return texts

    # 5. Training Arguments
    training_args = TrainingArguments(
        output_dir="./checkpoints",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        fp16=not use_bf16,
        bf16=use_bf16,
        gradient_checkpointing=True,
        report_to="none",
    )

    # 6. SFT Trainer
    print("[*] Initializing SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=lora_config,
        max_seq_length=args.max_seq_length,
        tokenizer=tokenizer,
        formatting_func=formatting_prompts_func,
        args=training_args,
    )

    print("[*] Starting QLoRA Fine-Tuning on SWE Traces...")
    trainer.train()

    # 7. Save PEFT LoRA Weights
    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    print(f"[*] Saving trained LoRA adapter to: {out_path}...")
    trainer.model.save_pretrained(str(out_path))
    tokenizer.save_pretrained(str(out_path))

    print("=" * 65)
    print("[SUCCESS] LoRA adapter training complete!")
    print(f"  Artifacts saved to: {out_path}")
    for item in out_path.iterdir():
        size_kb = item.stat().st_size / 1024
        print(f"    - {item.name} ({size_kb:.1f} KB)")
    print("=" * 65)


if __name__ == "__main__":
    main()
