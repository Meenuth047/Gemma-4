#!/usr/bin/env python3
"""
Generate the Kaggle training notebook for the full-corpus Gemma 4 LoRA run (E08).

Generates:
  - experiments/E08_full_lora_training/gemma4_full_lora_training.ipynb
  - experiments/E08_full_lora_training/kernel-metadata.json

Differences vs. the E02 pilot notebook:
  - max_length 16384 (not 4096) so the fix + submit_patch survive
  - explicit token length audit + hard filter before training
  - per-epoch checkpoints with save_total_limit=None and eval per epoch
  - final cell reports each checkpoint's eval_loss for val-loss selection
"""

import json
from pathlib import Path

KERNEL_ID = "thakurmeenukumari/gemma-4-full-lora-training"
DATASET_ID = "thakurmeenukumari/gemma4-swe-curated-traces"
DATASET_MOUNT = "gemma4-swe-curated-traces"


def create_kaggle_notebook(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    nb = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    def add_md(source: str):
        nb["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source.strip().split("\n")],
        })

    def add_code(source: str):
        nb["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source.strip().split("\n")],
        })

    add_md(
        "# Gemma 4 SuperAgent: Full-Corpus QLoRA Fine-Tuning (E08)\n"
        "> **Google - The Gemma 4 Developer Agent Competition**\n"
        "> Hardened training run over the full curated SWE corpus:\n"
        "> - 16384-token context (prior 4096 run truncated the fix + submit_patch)\n"
        "> - Token length audit + hard filter (no silent truncation)\n"
        "> - Per-epoch checkpoints for validation-loss selection"
    )

    add_code(
        "# 1. Install & Verify Modern ML Stack\n"
        "!pip install -q -U 'transformers>=4.48.0' 'peft>=0.14.0' 'trl>=0.14.0' 'bitsandbytes>=0.45.0' 'accelerate>=1.2.0' datasets kagglehub\n"
        "\n"
        "import torch, os, json, glob\n"
        "print(f'PyTorch Version: {torch.__version__}')\n"
        "print(f'CUDA Available:  {torch.cuda.is_available()}')\n"
        "if torch.cuda.is_available():\n"
        "    cap = torch.cuda.get_device_capability(0)\n"
        "    print(f'GPU Device:      {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]})')\n"
        "    print(f'GPU Count:       {torch.cuda.device_count()}')\n"
        "    print(f'Native BF16:     {cap[0] >= 8}')\n"
        "else:\n"
        "    print('WARNING: Running on CPU without GPU accelerator!')"
    )

    add_code(
        "# 2. Locate Attached Gemma 4 Model and Curated Datasets\n"
        "from pathlib import Path\n"
        "import kagglehub\n"
        "\n"
        "model_candidates = [\n"
        "    Path('/kaggle/input/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2'),\n"
        "    Path('/kaggle/input/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/1'),\n"
        "]\n"
        "MODEL_PATH = next((str(c) for c in model_candidates if c.exists()), None)\n"
        "if not MODEL_PATH:\n"
        "    MODEL_PATH = kagglehub.model_download('google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2')\n"
        "print(f'[*] Model: {MODEL_PATH}')\n"
        "\n"
        "TRAIN_FILE = '/kaggle/input/" + DATASET_MOUNT + "/train_curated_full.jsonl'\n"
        "VAL_FILE = '/kaggle/input/" + DATASET_MOUNT + "/val_curated.jsonl'\n"
        "for f in (TRAIN_FILE, VAL_FILE):\n"
        "    assert Path(f).exists(), f'Missing curated dataset: {f}'\n"
        "print(f'[*] Train: {TRAIN_FILE}')\n"
        "print(f'[*] Val:   {VAL_FILE}')"
    )

    add_code(
        "# 3. Load Tokenizer, 4-bit Base Model, and LoRA\n"
        "from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig\n"
        "from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model\n"
        "\n"
        "MAX_SEQ_LENGTH = 16384\n"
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
        "tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)\n"
        "if tokenizer.pad_token is None:\n"
        "    tokenizer.pad_token = tokenizer.eos_token\n"
        "\n"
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
        "model = get_peft_model(model, lora_config)\n"
        "model.print_trainable_parameters()"
    )

    add_code(
        "# 4. Load Curated Dataset + Token Length Audit / Hard Filter\n"
        "from datasets import Dataset\n"
        "\n"
        "def load_and_filter(path, max_len):\n"
        "    recs = [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]\n"
        "    kept, lens = [], []\n"
        "    for r in recs:\n"
        "        text = r.get('text')\n"
        "        if not text:\n"
        "            continue\n"
        "        n = len(tokenizer(text, add_special_tokens=False)['input_ids'])\n"
        "        lens.append(n)\n"
        "        if n <= max_len:\n"
        "            kept.append(r)\n"
        "    lens.sort()\n"
        "    print(f'{Path(path).name}: total={len(recs)} kept={len(kept)} dropped={len(recs)-len(kept)} '\n"
        "          f'(p50={lens[len(lens)//2]} p95={lens[int(len(lens)*0.95)]} max={lens[-1]})')\n"
        "    return Dataset.from_list(kept)\n"
        "\n"
        "train_dataset = load_and_filter(TRAIN_FILE, MAX_SEQ_LENGTH)\n"
        "val_dataset = load_and_filter(VAL_FILE, MAX_SEQ_LENGTH)\n"
        "assert len(train_dataset) > 0, 'No training samples survived the length filter'"
    )

    add_code(
        "# 5. Execute QLoRA SFT (per-epoch checkpoints, completion-only masking)\n"
        "from trl import SFTConfig, SFTTrainer, DataCollatorForCompletionOnlyLM\n"
        "\n"
        "collator = DataCollatorForCompletionOnlyLM(\n"
        "    response_template='<start_of_turn>model\\n',\n"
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
        "    gradient_accumulation_steps=16,\n"
        "    learning_rate=1.5e-4,\n"
        "    lr_scheduler_type='cosine',\n"
        "    warmup_ratio=0.05,\n"
        "    logging_steps=5,\n"
        "    eval_strategy='epoch',\n"
        "    save_strategy='epoch',\n"
        "    save_total_limit=None,\n"
        "    load_best_model_at_end=True,\n"
        "    metric_for_best_model='eval_loss',\n"
        "    greater_is_better=False,\n"
        "    fp16=not is_sm80,\n"
        "    bf16=is_sm80,\n"
        "    gradient_checkpointing=True,\n"
        "    dataset_text_field='text',\n"
        "    max_length=MAX_SEQ_LENGTH,\n"
        "    report_to='none',\n"
        ")\n"
        "\n"
        "trainer = SFTTrainer(\n"
        "    model=model,\n"
        "    train_dataset=train_dataset,\n"
        "    eval_dataset=val_dataset,\n"
        "    data_collator=collator,\n"
        "    args=sft_config,\n"
        ")\n"
        "\n"
        "print('[*] Starting training...')\n"
        "trainer.train()\n"
        "\n"
        "print(f'[*] Saving best adapter to {output_adapter_dir}...')\n"
        "trainer.model.save_pretrained(str(output_adapter_dir))\n"
        "tokenizer.save_pretrained(str(output_adapter_dir))\n"
        "print('[SUCCESS] Gemma 4 LoRA adapter saved successfully!')"
    )

    add_code(
        "# 6. Report Per-Epoch Checkpoints and Verify Adapter Artifacts\n"
        "print('Per-epoch checkpoint evaluation:')\n"
        "for state_file in sorted(glob.glob('./lora_checkpoints/checkpoint-*/trainer_state.json')):\n"
        "    state = json.loads(open(state_file).read())\n"
        "    losses = [round(e['eval_loss'], 4) for e in state.get('log_history', []) if 'eval_loss' in e]\n"
        "    print(f'  {Path(state_file).parent.name}: eval_losses={losses}')\n"
        "\n"
        "print('\\nAdapter files:')\n"
        "for f in sorted(output_adapter_dir.iterdir()):\n"
        "    print(f'  {f.name:<35} {f.stat().st_size / (1024*1024):>10.2f} MB')"
    )

    nb_path = output_dir / "gemma4_full_lora_training.ipynb"
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

    metadata = {
        "id": KERNEL_ID,
        "title": "Gemma 4 Full LoRA Training",
        "code_file": "gemma4_full_lora_training.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [
            DATASET_ID
        ],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [
            "google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2"
        ],
    }
    meta_path = output_dir / "kernel-metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"[COMPLETE] Generated notebook: {nb_path}")
    print(f"[COMPLETE] Generated metadata: {meta_path}")


if __name__ == "__main__":
    work_dir = Path(__file__).resolve().parent
    create_kaggle_notebook(work_dir)
