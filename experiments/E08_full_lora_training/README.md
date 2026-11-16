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
| Trainer | plain `transformers.Trainer` + custom completion-mask collator (**no trl dependency**) |
| LoRA | r=16, alpha=32, dropout 0.05, **LM-scoped regex** (see below) |
| Context | 8192 by default; Kaggle 2×T4 must use 2048 (see "Hardware" below) |
| Masking | completion-only (`<start_of_turn>model\n`), implemented in-script (no trl) |
| Optimizer | paged AdamW 8-bit, lr 1.5e-4 cosine, warmup 5%, grad-accum 16 |
| Memory | selective fp32 cast (norms only, **not** the embedding table), **chunked loss** (never materialises the fp32 logits), **vision/audio towers dropped** (text-only), gradient checkpointing, `expandable_segments:True`, balanced `max_memory` sharding |
| Hardware | **single A100 40 GB+ / H100** (recommended). Kaggle 2×T4 (29 GiB) only fits 2048 context |
| Epochs | 2, per-epoch checkpoints; selection by lowest `eval_loss` on the zero-leak val set |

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

## Hardware — why this runs on a big GPU, not Kaggle

Kaggle's push API only provisions **T4 ×2** (2×14.56 GiB, sm_75). The documented
`machine_shape` values are only `NvidiaTeslaT4 | NvidiaTeslaP100 | Tpu1VmV38` — there
is no L4/A100 upgrade available programmatically. On 29 GiB, 31B training hit a memory
wall three times in a row, each a different tensor:

1. PEFT upcasts every non-quantized param to fp32 — Gemma 4's 256k-vocab embedding
   alone is ~5.25 GiB → OOM in `prepare_model_for_kbit_training`. Fixed by the
   selective cast (norms only) below.
2. Forward at 8192 context: checkpoint-boundary activations ~5.3 GiB, worsened by
   `device_map="auto"` piling ~10 GiB of weights on GPU 0.
3. Loss at 2048 context: `ForCausalLMLoss` does `logits.float()`, needing ~2 GiB for
   the `[2048 × 262144]` logits tensor — with <1 GiB free on GPU 0.

(2) and (3) are arithmetic, not bugs: the 4-bit weights take ~14 GiB and the 256k-vocab
logits cannot be made small enough. **Use a single A100 40 GB+ / H100 / L40S.**

### Running on a large GPU

```bash
# 1. Generate the Colab/big-GPU notebook
python experiments/E08_full_lora_training/generate_colab_notebook.py

# 2. Open gemma4_lora_colab.ipynb on an A100 runtime; it downloads the model and the
#    curated dataset via kagglehub, then runs the trainer at 8192 context.

# Or run the script directly on any CUDA box:
python experiments/E08_full_lora_training/train_gemma4_lora.py \
  --train_file experiments/E03_curated_data_pipeline/train_curated_full.jsonl \
  --val_file experiments/E03_curated_data_pipeline/val_curated.jsonl \
  --max_seq_length 8192 --epochs 2
```

On a single 40 GB A100, 8-bit AdamW + gradient checkpointing fits 31B QLoRA at 8192
context comfortably. Checkpoints are written every `save_steps` (100) with
`save_total_limit=3`; the best `eval_loss` wins.

The Kaggle notebook (`generate_training_notebook.py`) still exists but pins 2048
context and is the fallback if no other GPU is available.

## Notes / risks

- **`Gemma4ClippableLinear`**: Gemma 4 wraps its vision/audio tower projections in
  this `nn.Module` wrapper, which PEFT refuses to inject into — an explicit
  `["q_proj", ...]` list recurses into the towers and raises. The trainer passes a
  regex scoped to the language model only, which also produces the exact
  `...language_model.layers.N.<proj>.lora_A` key layout the competition harness loads
  (same as the v14 adapter). See `experiments/audits/harness_adapter_schema_audit.md`.
- **Format fidelity**: E03 renders tool calls as fenced ```tool_call blocks, a
  synthetic format — the harness uses ADK `function_call`/`function_response`.
- **Overtraining**: the v14 "version 2" adapter went 0.17 → 0.13. Checkpoints are now
  saved every `save_steps` with `save_total_limit=3` and the best `eval_loss` wins.
- **Harness rank limit**: the runner loads LoRA with `max_lora_rank=16`, so keep
  r=16 for v15.
