#!/usr/bin/env python3
"""
Gemma 4 LoRA / QLoRA SFT Training Script (E02).

Fine-tunes Gemma 4 models on curated SWE-bench trajectories:
  - Base Model: google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized (Production)
                or google/gemma-4/transformers/gemma-4-e4b-it (Fast Pilot)
  - Method: 4-bit QLoRA (NF4) with Rank 16, Alpha 32 on Attention & MLP projections
  - Masking: Loss computed strictly on assistant turns (<start_of_turn>model ... <end_of_turn>)
  - Output: Direct export to adapters/main_lora/ ready for Google ADK packaging
"""

import argparse
import os
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune Gemma 4 on curated SWE traces using QLoRA.")
    parser.add_argument(
        "--model_id",
        default="google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2",
        help="Base Gemma 4 model path or Kaggle/HF slug",
    )
    parser.add_argument(
        "--train_file",
        default="experiments/E03_curated_data_pipeline/train_curated.jsonl",
        help="Path to curated training JSONL",
    )
    parser.add_argument(
        "--val_file",
        default="experiments/E03_curated_data_pipeline/val_curated.jsonl",
        help="Path to curated validation JSONL",
    )
    parser.add_argument(
        "--output_dir",
        default="adapters/main_lora",
        help="Output directory for exported LoRA adapter",
    )
    parser.add_argument("--batch_size", type=int, default=1, help="Per-device train batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=1.5e-4, help="Peak learning rate")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--max_seq_length", type=int, default=4096, help="Maximum sequence length")
    parser.add_argument("--lora_rank", type=int, default=16, help="LoRA rank dimension")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha parameter")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout")
    parser.add_argument("--max_steps", type=int, default=-1, help="Cap training steps for pilot (-1 for full epochs)")
    parser.add_argument("--local_rank", type=int, default=-1, help="Local rank for distributed training")
    return parser.parse_args()


def resolve_model_path(model_id: str) -> str:
    """Resolve model path from local Kaggle input mounts or download via kagglehub / huggingface."""
    if os.path.exists(model_id):
        return model_id

    # Check standard Kaggle model mount locations
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        candidates = [
            kaggle_input / "gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2",
            kaggle_input / "gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/1",
            kaggle_input / "gemma-4/transformers/gemma-4-e4b-it/1",
            kaggle_input / "gemma-4/transformers/gemma-4-e4b-it",
        ]
        for c in candidates:
            if c.exists():
                print(f"[*] Found attached Kaggle model mount: {c}")
                return str(c)

    # Attempt download via kagglehub if available
    try:
        import kagglehub
        print(f"[*] Resolving via kagglehub: {model_id}...")
        path = kagglehub.model_download(model_id)
        print(f"[*] Downloaded/located at: {path}")
        return path
    except Exception as e:
        print(f"[*] kagglehub not available or failed ({e}); falling back to model_id: {model_id}")
        return model_id


def main():
    args = parse_args()

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            DataCollatorForSeq2Seq,
            TrainingArguments,
        )
        from trl import DataCollatorForCompletionOnlyLM, SFTConfig, SFTTrainer
    except ImportError as e:
        print(f"[ERROR] Required ML dependencies missing: {e}")
        print("Install via: pip install transformers peft trl bitsandbytes accelerate datasets")
        sys.exit(1)

    print("=" * 65)
    print("🚀 Gemma 4 SuperAgent: QLoRA Fine-Tuning Pipeline (E02)")
    print(f"Base Model Spec: {args.model_id}")
    print(f"Train File:      {args.train_file}")
    print(f"Val File:        {args.val_file}")
    print(f"Output Adapter:  {args.output_dir}")
    print(f"LoRA Target:     Rank={args.lora_rank}, Alpha={args.lora_alpha}")
    print(f"Seq Length:      {args.max_seq_length}")
    print("=" * 65)

    actual_model_path = resolve_model_path(args.model_id)

    use_cuda = torch.cuda.is_available()
    device_map = "auto" if use_cuda else "cpu"
    is_sm80 = use_cuda and torch.cuda.get_device_capability()[0] >= 8

    # 1. 4-bit Quantization Configuration
    if use_cuda:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if is_sm80 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        bnb_config = None

    # 2. Tokenizer Loading
    print(f"[*] Loading tokenizer from {actual_model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(actual_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 3. Model Loading
    print(f"[*] Loading base model (device_map={device_map}, bnb_4bit={bnb_config is not None})...")
    if bnb_config:
        model = AutoModelForCausalLM.from_pretrained(
            actual_model_path,
            quantization_config=bnb_config,
            torch_dtype=torch.bfloat16 if is_sm80 else torch.float16,
            device_map=device_map,
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)
        model.config.use_cache = False
    else:
        model = AutoModelForCausalLM.from_pretrained(
            actual_model_path,
            torch_dtype=torch.float32,
            device_map=device_map,
            trust_remote_code=True,
        )
        model.config.use_cache = False

    # 4. LoRA Architecture Setup
    # Gemma 4 uses standard attention and gated MLP projections
    target_modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 5. Dataset Loading
    print(f"[*] Loading curated dataset: {args.train_file}...")
    dataset = load_dataset(
        "json",
        data_files={
            "train": args.train_file,
            "validation": args.val_file,
        },
    )

    # 6. Response-Only Loss Masking Collator
    # Instruct model only calculates loss on tokens following <start_of_turn>model\n
    response_template = "<start_of_turn>model\n"
    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template,
        tokenizer=tokenizer,
    )

    # 7. SFT Configuration
    output_adapter_path = Path(args.output_dir)
    output_adapter_path.mkdir(parents=True, exist_ok=True)

    sft_config = SFTConfig(
        output_dir="./lora_checkpoints",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=5,
        eval_strategy="epoch" if args.max_steps == -1 else "no",
        save_strategy="epoch" if args.max_steps == -1 else "no",
        save_total_limit=1,
        fp16=use_cuda and not is_sm80,
        bf16=is_sm80,
        gradient_checkpointing=True,
        dataset_text_field="text",
        max_length=args.max_seq_length,
        report_to="none",
    )

    # 8. SFT Trainer Execution
    print("[*] Initializing SFTTrainer with Completion-Only Masking...")
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=collator,
        args=sft_config,
    )

    print("[*] Beginning QLoRA fine-tuning...")
    train_result = trainer.train()

    # 9. Direct Export to adapters/main_lora
    print(f"\n[*] Exporting trained LoRA adapter to {output_adapter_path}...")
    trainer.model.save_pretrained(str(output_adapter_path))
    tokenizer.save_pretrained(str(output_adapter_path))

    metrics = train_result.metrics
    print("\n" + "=" * 65)
    print("✅ Training complete!")
    print(f"  Train Loss:     {metrics.get('train_loss', 'N/A'):.4f}")
    print(f"  Train Runtime:  {metrics.get('train_runtime', 0):.1f}s")
    print(f"  Saved Adapter:  {output_adapter_path.resolve()}")
    print("=" * 65)


if __name__ == "__main__":
    main()
