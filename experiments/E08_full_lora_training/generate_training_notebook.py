#!/usr/bin/env python3
"""
Generate the Kaggle training notebook for the full-corpus Gemma 4 LoRA run (E08).

The notebook is deliberately thin: a pip cell plus the *verbatim contents* of
train_gemma4_lora.py embedded as one code cell. Embedding the script (rather than
re-encoding each step as separate cells) means the notebook can never drift from
the tested trainer.

Generates:
  - experiments/E08_full_lora_training/gemma4_full_lora_training.ipynb
  - experiments/E08_full_lora_training/kernel-metadata.json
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
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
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
        "# Gemma 4 SuperAgent: Full-Corpus QLoRA (E08)\n"
        "> **Google - The Gemma 4 Developer Agent Competition**\n"
        "> Self-contained QLoRA trainer for Kaggle **GPU T4 x2**:\n"
        "> - 8192-token context, head+tail compaction (issue + fix/submit both kept)\n"
        "> - selective fp32 cast (skips the embedding table)\n"
        "> - LM-scoped LoRA regex (avoids Gemma 4 `Gemma4ClippableLinear` tower wrappers)\n"
        "> - paged 8-bit AdamW, step-wise checkpoints for val-loss selection"
    )

    # Install only what the image lacks / needs a floor on. Do NOT upgrade
    # transformers/peft (image 5.20.2 / 0.21.2 already support Gemma 4); the
    # LM-scoped target_modules regex makes LoRA injection version-independent.
    add_code(
        "# 1. Dependencies\n"
        "!pip install -q datasets kagglehub 'bitsandbytes>=0.46.1' accelerate\n"
        "import torch\n"
        "print('torch', torch.__version__, '| cuda', torch.cuda.is_available(),\n"
        "      '| gpus', torch.cuda.device_count() if torch.cuda.is_available() else 0)\n"
        "import transformers, peft, bitsandbytes\n"
        "print('transformers', transformers.__version__, '| peft', peft.__version__,\n"
        "      '| bitsandbytes', bitsandbytes.__version__)"
    )

    # Embed the trainer verbatim so the notebook cannot drift from the script.
    # sys.argv is set in a preceding cell (parse_args uses parse_known_args, so it
    # tolerates the IPython launcher flags papermill injects).
    add_md("## 2. Runtime config")
    add_code(
        "# Kaggle 2xT4 (29 GiB) cannot fit 31B training at longer context:\n"
        "# the 256k-vocab logits alone need ~2 GiB fp32 for the loss. Constrain to 2048.\n"
        "# For a real GPU (A100/H100), see generate_colab_notebook.py instead.\n"
        "import sys\n"
        "sys.argv = ['e08', '--max_seq_length', '2048', '--epochs', '2']"
    )

    script_path = output_dir / "train_gemma4_lora.py"
    script_src = script_path.read_text(encoding="utf-8")
    add_md("## 3. Training (verbatim `train_gemma4_lora.py`)")
    add_code(script_src)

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
        "machine_shape": "NvidiaTeslaT4",
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [DATASET_ID],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": ["google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2"],
    }
    meta_path = output_dir / "kernel-metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"[COMPLETE] Generated notebook: {nb_path}")
    print(f"[COMPLETE] Generated metadata: {meta_path}")


if __name__ == "__main__":
    create_kaggle_notebook(Path(__file__).resolve().parent)
