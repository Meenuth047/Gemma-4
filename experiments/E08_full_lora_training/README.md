# E08 — Full-Corpus Gemma 4 31B QLoRA Training

Hardened training run that produces the v15 adapter. Supersedes the E02 pilot,
whose `max_length=4096` truncated the fix + `submit_patch` out of most training
trajectories (they run ~4.5k–18k tokens, median ~11k).

## Why this exists

The only adapter ever shipped (v14) was trained on ~14 tasks and scored 0.17 —
no better than the 0.18 base. Prompt/config tuning has plateaued at 0.18–0.20.
This is the model-quality lever: train a rank-16 QLoRA on thousands of resolved
SWE trajectories at full context.

## Pipeline

```
1. Scale corpus      python training/download_swe_traces.py --num_shards 14 --min_turns 3 --max_turns 70
2. Re-curate         python experiments/E03_curated_data_pipeline/curate_dataset.py
3. Publish + push    bash experiments/E08_full_lora_training/push_to_kaggle.sh
                       # pushes dataset thakurmeenukumari/gemma4-swe-curated-traces + the training kernel
4. Train (GPU)       runs gemma4_full_lora_training.ipynb on Kaggle (per-epoch checkpoints)
5. Select checkpoint lowest eval_loss among ./lora_checkpoints/checkpoint-*
6. Package           copy checkpoint adapter_config.json + adapter_model.safetensors into submission_v15/adapters/main_lora/
7. Validate+submit   python build_and_validate.py --version v15 --output build/submission.zip [--submit]
```

## Configuration

| Setting | Value |
|---|---|
| Base | `google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2` |
| Method | 4-bit QLoRA (NF4, double quant) |
| LoRA | r=16, alpha=32, dropout 0.05, targets q/k/v/o/gate/up/down_proj |
| Context | 16384 tokens (hard filter, no truncation) |
| Masking | completion-only (`<start_of_turn>model\n`) |
| Epochs | 2, lr 1.5e-4 cosine, warmup 5%, grad-accum 16 |
| Selection | lowest per-epoch `eval_loss` on the zero-leak val set |

Constant across runs: `timeout_seconds=300`, `verification_timeout_seconds=300`,
`max_tool_calls=36`, `max_time_minutes=8`, `max_turns=60` (identical to the
proven v13 config). The **adapter is the only variable** vs. v14.

## Dataset (expanded, 2026-11-16)

Shards 0000–0013 of `nvidia/Open-SWE-Traces` v1.2 (`sweagent`) exist; shards 0000–0008
were harvested (later shards yield <1% Python and were skipped).

- Raw resolved Python trajectories: **1,992** (601 unique repos), up from 609 (320 repos)
- `train_curated_full.jsonl`: **1,829** trajectories — token p50 ≈ 12.2k, p90 ≈ 15.5k, ~4.6% drop over 16k
- `train_curated_lean.jsonl`: **506** trajectories (≤50 turns, 0% over 16k) — matches the inference sprint
- `val_curated.jsonl`: **163** trajectories, zero repo overlap with train

## Runtime caveat

1,829 samples × ~12k tokens × 2 epochs ≈ 44M tokens. On a single Kaggle GPU session
(≈12 h cap) this is near the limit. Per-epoch checkpoints are enabled, so the epoch-1
adapter is preserved if epoch 2 is cut off — or set `num_train_epochs=1` in the
notebook to stay comfortably inside the session.

## Notes / risks

- **Format fidelity**: E03 renders tool calls as fenced ```tool_call blocks, a
  synthetic format — the harness uses ADK `function_call`/`function_response`.
  Verify against `experiments/audits/harness_adapter_schema_audit.md` before
  spending a submission if the adapter underperforms.
- **Overtraining**: the v14 "version 2" adapter went 0.17 → 0.13. Keep
  per-epoch checkpoints and prefer fewer epochs.
- **Harness rank limit**: the runner loads LoRA with `max_lora_rank=16`, so keep
  r=16 for v15.
