#!/usr/bin/env python3
"""
Generate a Colab / big-GPU runner notebook for the E08 Gemma 4 31B QLoRA trainer.

Unlike the Kaggle variant (constrained to 2048 context by 2xT4 memory), this targets
a single large GPU (A100 40-80 GB, H100, L40S...) where 8192+ context is routine.

Generates:
  - experiments/E08_full_lora_training/gemma4_lora_colab.ipynb

The notebook downloads the base model and the curated dataset via kagglehub
(requires Kaggle API credentials: KAGGLE_USERNAME + KAGGLE_KEY, or ~/.kaggle/kaggle.json),
then runs train_gemma4_lora.py verbatim.
"""

import json
from pathlib import Path

DATASET_HANDLE = "thakurmeenukumari/gemma4-swe-curated-traces"
MODEL_HANDLE = "google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2"


def create_colab_notebook(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    nb = {
        "cells": [],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    def add_md(source: str):
        nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in source.strip().split("\n")]})

    def add_code(source: str):
        nb["cells"].append({
            "cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": [l + "\n" for l in source.strip().split("\n")],
        })

    add_md(
        "# Gemma 4 SuperAgent E08 - 31B QLoRA on a large GPU\n"
        "**Run on a single A100 40 GB+ (or H100/L40S).** Kaggle's 2xT4 (29 GiB) cannot fit\n"
        "31B training because the 256k-vocab logits need ~2 GiB fp32 for the loss alone.\n"
        "\n"
        "Grab the adapter from the session files/Drive, then copy its\n"
        "`adapter_config.json` + `adapter_model.safetensors` into\n"
        "`submission_v15/adapters/main_lora/` and run `build_and_validate.py --version v15`."
    )

    add_code(
        "# 1. Dependencies\n"
        "!pip install -q datasets kagglehub 'bitsandbytes>=0.46.1' accelerate peft\n"
        "import torch\n"
        "print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')\n"
        "assert torch.cuda.is_available(), 'Enable a GPU runtime first.'\n"
        "import transformers, peft, bitsandbytes\n",
    )

    add_code(
        "# 2. Kaggle credentials (needed for the gated model + the private dataset)\n"
        "import os\n"
        "# Colab: add KAGGLE_USERNAME and KAGGLE_KEY under the key/lock icon, or paste here.\n"
        "# from google.colab import userdata\n"
        "# os.environ['KAGGLE_USERNAME'] = userdata.get('KAGGLE_USERNAME')\n"
        "# os.environ['KAGGLE_KEY'] = userdata.get('KAGGLE_KEY')\n"
        "print('KAGGLE_USERNAME set:', bool(os.environ.get('KAGGLE_USERNAME')))"
    )

    add_code(
        "# 3. Download the curated dataset and resolve the base model\n"
        "import kagglehub\n"
        f"DATA_DIR = kagglehub.dataset_download('{DATASET_HANDLE}')\n"
        "import glob\n"
        "TRAIN = sorted(glob.glob(DATA_DIR + '/**/train_curated_full.jsonl', recursive=True))[0]\n"
        "VAL = sorted(glob.glob(DATA_DIR + '/**/val_curated.jsonl', recursive=True))[0]\n"
        "print('train:', TRAIN)\nprint('val:  ', VAL)\n"
        f"MODEL = kagglehub.model_download('{MODEL_HANDLE}')\n"
        "print('model:', MODEL)"
    )

    add_code(
        "# 4. Runtime config (A100 40 GB+ comfortably handles 8192 context)\n"
        "import sys\n"
        "sys.argv = ['e08',\n"
        "            '--model_id', MODEL,\n"
        "            '--train_file', TRAIN,\n"
        "            '--val_file', VAL,\n"
        "            '--max_seq_length', '8192',\n"
        "            '--epochs', '2',\n"
        "            '--batch_size', '1',\n"
        "            '--gradient_accumulation_steps', '16']\n"
        "print(sys.argv)"
    )

    script_src = (output_dir / "train_gemma4_lora.py").read_text(encoding="utf-8")
    add_md("## 5. Training (verbatim `train_gemma4_lora.py`)")
    add_code(script_src)

    nb_path = output_dir / "gemma4_lora_colab.ipynb"
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"[COMPLETE] Generated Colab notebook: {nb_path}")


if __name__ == "__main__":
    create_colab_notebook(Path(__file__).resolve().parent)
