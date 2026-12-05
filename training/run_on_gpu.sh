#!/usr/bin/env bash
# Train the Gemma 4 31B QLoRA adapter on a single 24 GB GPU (RTX 4090).
#
#   bash training/run_on_gpu.sh
#
# Override any of these via the environment:
#   MAX_SEQ_LENGTH  (default 2048)  - 4090: 2048 fits; 3072 is tight; 4096 usually OOMs
#   LOSS_CHUNK      (default 256)   - smaller = less peak VRAM in the loss
#   EPOCHS          (default 2)
#   OUT_DIR         (default adapters/main_lora)
#
# Prerequisites: a Python 3.10+ env, ~90 GB free disk (base model is ~62 GB),
# and Kaggle credentials exported (the model and dataset live on Kaggle):
#   export KAGGLE_USERNAME=...   export KAGGLE_KEY=...
set -euo pipefail

MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-2048}"
LOSS_CHUNK="${LOSS_CHUNK:-256}"
EPOCHS="${EPOCHS:-2}"
OUT_DIR="${OUT_DIR:-adapters/main_lora}"
MODEL_HANDLE="google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2"
DATASET_HANDLE="${DATASET_HANDLE:-}"   # optional: a Kaggle dataset holding the curated files
DATA_DIR="${DATA_DIR:-training/data}"

echo "=== GPU ==="
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv || echo "(nvidia-smi unavailable)"

echo "=== Dependencies ==="
python -m pip install -q -U "transformers>=5.0" "peft>=0.19.0" "bitsandbytes>=0.46.1" \
  accelerate datasets kagglehub
python -c "import torch,transformers,peft,bitsandbytes; \
print('torch',torch.__version__,'| cuda',torch.cuda.is_available(),\
'| transformers',transformers.__version__,'| peft',peft.__version__,\
'| bitsandbytes',bitsandbytes.__version__)"

echo "=== Resolve data + base model, then train ==="
MAX_SEQ_LENGTH="$MAX_SEQ_LENGTH" LOSS_CHUNK="$LOSS_CHUNK" EPOCHS="$EPOCHS" \
OUT_DIR="$OUT_DIR" DATA_DIR="$DATA_DIR" MODEL_HANDLE="$MODEL_HANDLE" \
DATASET_HANDLE="$DATASET_HANDLE" \
python - <<'PY'
import glob, os, subprocess, sys, kagglehub

data_dir = os.environ["DATA_DIR"]
train = os.path.join(data_dir, "train_curated_full.jsonl")
val = os.path.join(data_dir, "val_curated.jsonl")
if not (os.path.exists(train) and os.path.exists(val)):
    if not os.environ["DATASET_HANDLE"]:
        raise SystemExit(f"[data] {train} not found: run training/download_traces.py and training/curate_dataset.py first")
    print(f"[data] {data_dir} not found locally; pulling the Kaggle dataset...")
    d = kagglehub.dataset_download(os.environ["DATASET_HANDLE"])
    train = sorted(glob.glob(d + "/**/train_curated_full.jsonl", recursive=True))[0]
    val = sorted(glob.glob(d + "/**/val_curated.jsonl", recursive=True))[0]
print("[data] train:", train)
print("[data] val:  ", val)

print("[model] downloading/resolving base model (this is the ~62 GB step)...")
model = kagglehub.model_download(os.environ["MODEL_HANDLE"])
print("[model]", model)

cmd = [
    sys.executable, "training/train_gemma4_lora.py",
    "--model_id", model,
    "--train_file", train,
    "--val_file", val,
    "--max_seq_length", os.environ["MAX_SEQ_LENGTH"],
    "--loss_chunk_size", os.environ["LOSS_CHUNK"],
    "--epochs", os.environ["EPOCHS"],
    "--output_dir", os.environ["OUT_DIR"],
]
print("[run]", " ".join(cmd), flush=True)
raise SystemExit(subprocess.call(cmd))
PY

echo
echo "=== Done. Adapter written to ${OUT_DIR}/ ==="
ls -la "${OUT_DIR}" || true
