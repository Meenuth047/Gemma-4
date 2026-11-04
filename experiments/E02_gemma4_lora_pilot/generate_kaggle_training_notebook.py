#!/usr/bin/env python3
"""
Generate Kaggle Training Notebook for Gemma 4 LoRA Fine-Tuning (E02/E06).

Generates:
  - experiments/E02_gemma4_lora_pilot/gemma4_swe_lora_training.ipynb
  - experiments/E02_gemma4_lora_pilot/kernel-metadata.json

Configured for Kaggle L4x4 or T4x2 GPU execution with:
  - Official model attachment: google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2
  - Zero-download local mounting
  - Response-only completion masking
  - Output adapter export matching Google ADK agent.yaml schema
"""

import json
from pathlib import Path


def create_kaggle_notebook(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    
    nb = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.12"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    def add_md(source: str):
        nb["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source.strip().split("\n")]
        })

    def add_code(source: str):
        nb["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source.strip().split("\n")]
        })

    # Header
    add_md(
        "# 🚀 Gemma 4 SuperAgent: QLoRA Fine-Tuning Pipeline\n"
        "> **Google - The Gemma 4 Developer Agent Competition**\n"
        "> Implants autonomous software engineering reflexes into Google Gemma 4 31B:\n"
        "> - Traceback reproduction before editing\n"
        "> - Context-anchored edits (>=3 unchanged context lines)\n"
        "> - Pytest verification and rapid clean submission"
    )

    # Cell 1: Environment & Dependency Installation
    add_code(
        "# 1. Install & Verify Modern ML Stack\n"
        "!pip install -q -U 'transformers>=4.48.0' 'peft>=0.14.0' 'trl>=0.14.0' 'bitsandbytes>=0.45.0' 'accelerate>=1.2.0' datasets kagglehub\n"
        "\n"
        "import torch, os\n"
        "print(f'PyTorch Version: {torch.__version__}')\n"
        "print(f'CUDA Available:  {torch.cuda.is_available()}')\n"
        "if torch.cuda.is_available():\n"
        "    device_name = torch.cuda.get_device_name(0)\n"
        "    cap = torch.cuda.get_device_capability(0)\n"
        "    print(f'GPU Device:      {device_name} (sm_{cap[0]}{cap[1]})')\n"
        "    print(f'GPU Count:       {torch.cuda.device_count()}')\n"
        "    print(f'Native BF16:     {cap[0] >= 8}')\n"
        "else:\n"
        "    print('WARNING: Running on CPU without GPU accelerator!')"
    )

    # Cell 2: Locate Model & Datasets
    add_code(
        "# 2. Locate Attached Gemma 4 Model and Curated Datasets\n"
        "from pathlib import Path\n"
        "import kagglehub\n"
        "\n"
        "# Candidate paths for attached Kaggle models\n"
        "model_candidates = [\n"
        "    Path('/kaggle/input/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2'),\n"
        "    Path('/kaggle/input/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/1'),\n"
        "    Path('/kaggle/input/gemma-4/transformers/gemma-4-e4b-it/1'),\n"
        "]\n"
        "\n"
        "MODEL_PATH = None\n"
        "for cand in model_candidates:\n"
        "    if cand.exists():\n"
        "        MODEL_PATH = str(cand)\n"
        "        print(f'[*] Located local Kaggle model mount: {MODEL_PATH}')\n"
        "        break\n"
        "\n"
        "if not MODEL_PATH:\n"
        "    print('[*] Local mount not found; downloading official weights via kagglehub...')\n"
        "    MODEL_PATH = kagglehub.model_download('google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2')\n"
        "    print(f'[*] Model downloaded to: {MODEL_PATH}')"
    )

    # Cell 3: Load Tokenizer & 4-Bit Quantized Base Model
    add_code(
        "# 3. Load Tokenizer & 4-bit Quantized Base Model\n"
        "from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig\n"
        "from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model\n"
        "\n"
        "is_sm80 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8\n"
        "compute_dtype = torch.bfloat16 if is_sm80 else torch.float16\n"
        "\n"
        "bnb_config = BitsAndBytesConfig(\n"
        "    load_in_4bit=True,\n"
        "    bnb_4bit_quant_type='nf4',\n"
        "    bnb_4bit_compute_dtype=compute_dtype,\n"
        "    bnb_4bit_use_double_quant=True,\n"
        ")\n"
        "\n"
        "print(f'[*] Loading tokenizer for {MODEL_PATH}...')\n"
        "tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)\n"
        "if tokenizer.pad_token is None:\n"
        "    tokenizer.pad_token = tokenizer.eos_token\n"
        "\n"
        "print(f'[*] Loading 4-bit base model (compute_dtype={compute_dtype})...')\n"
        "model = AutoModelForCausalLM.from_pretrained(\n"
        "    MODEL_PATH,\n"
        "    quantization_config=bnb_config,\n"
        "    torch_dtype=compute_dtype,\n"
        "    device_map='auto',\n"
        "    trust_remote_code=True,\n"
        ")\n"
        "model = prepare_model_for_kbit_training(model)\n"
        "model.config.use_cache = False\n"
        "\n"
        "lora_config = LoraConfig(\n"
        "    r=16,\n"
        "    lora_alpha=32,\n"
        "    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],\n"
        "    lora_dropout=0.05,\n"
        "    bias='none',\n"
        "    task_type='CAUSAL_LM',\n"
        ")\n"
        "\n"
        "model = get_peft_model(model, lora_config)\n"
        "model.print_trainable_parameters()"
    )

    # Cell 4: Load Curated Dataset
    add_code(
        "# 4. Load Curated Dataset (Lean Trajectories, Anti-Compaction Sprint)\n"
        "import json\n"
        "from datasets import load_dataset\n"
        "\n"
        "dataset_candidates = [\n"
        "    Path('/kaggle/input/gemma4-agent-bundles/train_curated.jsonl'),\n"
        "    Path('/kaggle/input/gemma-swe-traces-dataset/train_curated.jsonl'),\n"
        "    Path('./train_curated.jsonl'),\n"
        "]\n"
        "\n"
        "train_file = None\n"
        "for cand in dataset_candidates:\n"
        "    if cand.exists():\n"
        "        train_file = str(cand)\n"
        "        print(f'[*] Found training dataset: {train_file}')\n"
        "        break\n"
        "\n"
        "if not train_file:\n"
        "    # Direct fallback: load from Open-SWE-Traces repository\n"
        "    print('[*] Loading dataset directly from HuggingFace dataset...')\n"
        "    from datasets import load_dataset as hf_load\n"
        "    ds = hf_load('nvidia/Open-SWE-Traces', split='train[:150]')\n"
        "    train_file = './fallback_train.jsonl'\n"
        "    with open(train_file, 'w') as f:\n"
        "        for row in ds:\n"
        "            f.write(json.dumps(row) + '\\n')\n"
        "\n"
        "dataset = load_dataset('json', data_files={'train': train_file})\n"
        "print(f'[*] Train samples loaded: {len(dataset[\"train\"])}')"
    )

    # Cell 5: Train with Completion-Only Masking
    add_code(
        "# 5. Execute QLoRA SFT Training with Completion-Only Loss Masking\n"
        "from trl import SFTConfig, SFTTrainer, DataCollatorForCompletionOnlyLM\n"
        "\n"
        "response_template = '<start_of_turn>model\\n'\n"
        "collator = DataCollatorForCompletionOnlyLM(\n"
        "    response_template=response_template,\n"
        "    tokenizer=tokenizer,\n"
        ")\n"
        "\n"
        "output_adapter_dir = Path('./adapters/main_lora')\n"
        "output_adapter_dir.mkdir(parents=True, exist_ok=True)\n"
        "\n"
        "sft_config = SFTConfig(\n"
        "    output_dir='./lora_checkpoints',\n"
        "    num_train_epochs=2,\n"
        "    per_device_train_batch_size=1,\n"
        "    gradient_accumulation_steps=8,\n"
        "    learning_rate=1.5e-4,\n"
        "    lr_scheduler_type='cosine',\n"
        "    warmup_ratio=0.05,\n"
        "    logging_steps=5,\n"
        "    save_strategy='epoch',\n"
        "    save_total_limit=1,\n"
        "    fp16=not is_sm80,\n"
        "    bf16=is_sm80,\n"
        "    gradient_checkpointing=True,\n"
        "    dataset_text_field='text',\n"
        "    max_length=4096,\n"
        "    report_to='none',\n"
        ")\n"
        "\n"
        "trainer = SFTTrainer(\n"
        "    model=model,\n"
        "    train_dataset=dataset['train'],\n"
        "    data_collator=collator,\n"
        "    args=sft_config,\n"
        ")\n"
        "\n"
        "print('[*] Starting training...')\n"
        "trainer.train()\n"
        "\n"
        "print(f'[*] Saving adapter to {output_adapter_dir}...')\n"
        "trainer.model.save_pretrained(str(output_adapter_dir))\n"
        "tokenizer.save_pretrained(str(output_adapter_dir))\n"
        "print('[SUCCESS] Gemma 4 LoRA adapter saved successfully!')"
    )

    # Cell 6: Verify Adapter Artifacts
    add_code(
        "# 6. Verify Adapter Files and Sizes\n"
        "import os\n"
        "print('=' * 60)\n"
        "print(f'{\"File Name\":<35} {\"Size (MB)\":>12}')\n"
        "print('=' * 60)\n"
        "for f in sorted(output_adapter_dir.iterdir()):\n"
        "    sz = f.stat().st_size / (1024 * 1024)\n"
        "    print(f'{f.name:<35} {sz:>12.2f} MB')\n"
        "print('=' * 60)"
    )

    nb_path = output_dir / "gemma4_swe_lora_training.ipynb"
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

    # Generate Kaggle metadata
    metadata = {
        "id": "thakurmeenukumari/gemma-4-swe-lora-training",
        "title": "Gemma 4 SWE LoRA Training",
        "code_file": "gemma4_swe_lora_training.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [
            "thakurmeenukumari/gemma4-agent-bundles"
        ],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [
            "google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2"
        ]
    }

    meta_path = output_dir / "kernel-metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"[COMPLETE] Generated notebook: {nb_path}")
    print(f"[COMPLETE] Generated metadata: {meta_path}")


if __name__ == "__main__":
    work_dir = Path(__file__).resolve().parent
    create_kaggle_notebook(work_dir)
