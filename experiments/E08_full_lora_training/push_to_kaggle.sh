#!/usr/bin/env bash
# Stage the curated corpus as a Kaggle dataset and push the E08 training kernel.
#
# Prerequisites: the curated JSONL files exist (run curate_dataset.py first) and
# Kaggle credentials are available (KAGGLE_API_TOKEN / ~/.kaggle/access_token).
#
# Usage: bash experiments/E08_full_lora_training/push_to_kaggle.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CURATED="$REPO_ROOT/experiments/E03_curated_data_pipeline"
STAGE="$REPO_ROOT/build/kaggle_dataset"
DATASET_ID="thakurmeenukumari/gemma4-swe-curated-traces"
KERNEL_DIR="$REPO_ROOT/experiments/E08_full_lora_training"

export KAGGLE_API_TOKEN="${KAGGLE_API_TOKEN:-$(cat "$HOME/.kaggle/access_token")}"
export KAGGLE_USERNAME="${KAGGLE_USERNAME:-thakurmeenukumari}"
export PATH="/home/githubdev/CASMI/work/env312/bin:$PATH"
KAGGLE_BIN="$(command -v kaggle || echo /home/githubdev/CASMI/work/env312/bin/kaggle)"

mkdir -p "$STAGE"
cp "$CURATED/train_curated_full.jsonl" "$CURATED/train_curated_lean.jsonl" "$CURATED/val_curated.jsonl" "$STAGE/"

cat > "$STAGE/dataset-metadata.json" <<EOF
{
  "title": "Gemma4 SWE Curated Traces",
  "id": "$DATASET_ID",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF

echo "[*] Pushing dataset $DATASET_ID ..."
if "$KAGGLE_BIN" datasets files "$DATASET_ID" >/dev/null 2>&1; then
  "$KAGGLE_BIN" datasets version -p "$STAGE" -m "Expanded curated corpus (1829 full / 506 lean / 163 val)"
else
  "$KAGGLE_BIN" datasets create -p "$STAGE"
fi

echo "[*] Pushing training kernel ..."
"$KAGGLE_BIN" kernels push -p "$KERNEL_DIR"

echo "[COMPLETE] Dataset and kernel pushed. Monitor the kernel on Kaggle."
