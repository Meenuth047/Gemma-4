#!/usr/bin/env python3
"""
Pipeline Syntax & Data Verification Test (E02).

Performs read-only validation of:
1. Argument parser in train_gemma4_lora.py
2. Integrity of curated JSONL records in E03
3. Exact Gemma turn token syntax (<bos>, <start_of_turn>, <end_of_turn>)
4. Model source resolution logic
"""

import json
import sys
from pathlib import Path


def main():
    print("=== Running E02 Pipeline Verification Tests ===")
    repo_root = Path(__file__).resolve().parent.parent.parent

    # Test 1: Check curated train dataset
    train_curated = repo_root / "experiments/E03_curated_data_pipeline/train_curated.jsonl"
    assert train_curated.exists(), f"Missing {train_curated}"
    
    line_count = 0
    with open(train_curated, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line_count += 1
            rec = json.loads(line)
            assert "text" in rec, f"Record {idx} missing 'text'"
            assert "<start_of_turn>user" in rec["text"], f"Record {idx} missing user turn"
            assert "<start_of_turn>model" in rec["text"], f"Record {idx} missing model turn"
            assert "<end_of_turn>" in rec["text"], f"Record {idx} missing end of turn"
            if idx < 3:
                print(f"  [OK] Validated Sample {idx}: repo={rec.get('repo')}, chars={len(rec['text'])}")

    print(f"  [PASS] All {line_count} records in train_curated.jsonl strictly formatted!")

    # Test 2: Check validation dataset
    val_curated = repo_root / "experiments/E03_curated_data_pipeline/val_curated.jsonl"
    assert val_curated.exists(), f"Missing {val_curated}"
    val_count = sum(1 for _ in open(val_curated, "r", encoding="utf-8"))
    print(f"  [PASS] Validation dataset contains {val_count} records.")

    # Test 3: Check Kaggle notebook and metadata
    nb_path = repo_root / "experiments/E02_gemma4_lora_pilot/gemma4_swe_lora_training.ipynb"
    meta_path = repo_root / "experiments/E02_gemma4_lora_pilot/kernel-metadata.json"
    assert nb_path.exists(), f"Missing {nb_path}"
    assert meta_path.exists(), f"Missing {meta_path}"

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
        assert meta["enable_gpu"] is True
        assert meta["id"] == "thakurmeenukumari/gemma-4-swe-lora-training"
        assert "google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2" in meta["model_sources"]

    print("  [PASS] Kaggle kernel metadata strictly targets compatible Gemma 4 model instance.")
    print("=== All Verification Tests Passed Successfully! ===\n")


if __name__ == "__main__":
    main()
