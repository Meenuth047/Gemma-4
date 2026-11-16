#!/usr/bin/env python3
"""
Gemma 4 Full-Corpus QLoRA SFT Training (E08) — self-contained, no trl dependency.

Targets Kaggle GPU T4 x2 (2x14.56 GiB, sm_75). Addresses four failures hit during
development:

  1. OOM in PEFT's fp32 upcast of the 256k-vocab embedding table
     -> prepare_model_for_kbit_training_selective() (norms only) + 8192 context.
  2. Head-only truncation discarding the fix + submit_patch
     -> truncate_head_tail() keeps the opening issue and the closing resolution.
  3. `Gemma4ClippableLinear is not supported` (Gemma 4 vision/audio towers)
     -> target_modules is a regex scoped to language_model.layers.N.* only,
        matching the v14 adapter key layout the competition harness loads.
  4. trl / transformers version drift
     -> plain transformers Trainer + a completion-only masking collator written
        here, so no trl is required.

Base Model: google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2
Method:     4-bit QLoRA (NF4) rank 16 / alpha 32, paged 8-bit AdamW
Masking:    loss computed only on assistant turns (<start_of_turn>model ...)
Output:     adapters/main_lora/ ready for ADK packaging
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Scope LoRA to the language model only. Gemma 4 wraps its vision/audio tower
# projections in Gemma4ClippableLinear (an nn.Module, not nn.Linear), which PEFT
# refuses to inject into. This regex never matches those towers.
TARGET_MODULES_REGEX = (
    r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune Gemma 4 on the curated SWE corpus using QLoRA.")
    # parse_known_args: under Kaggle/IPython, sys.argv carries the launcher flags
    # (-f <file>, --HistoryManager.hist_file=...), which must not abort the run.
    parser.add_argument(
        "--model_id",
        default="google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2",
        help="Base Gemma 4 model path or Kaggle/HF slug",
    )
    parser.add_argument(
        "--train_file",
        default="experiments/E03_curated_data_pipeline/train_curated_full.jsonl",
        help="Path to curated training JSONL",
    )
    parser.add_argument(
        "--val_file",
        default="experiments/E03_curated_data_pipeline/val_curated.jsonl",
        help="Path to curated validation JSONL",
    )
    parser.add_argument("--output_dir", default="adapters/main_lora", help="Output directory for the LoRA adapter")
    parser.add_argument("--batch_size", type=int, default=1, help="Per-device train batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16, help="Gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=1.5e-4, help="Peak learning rate")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--max_seq_length", type=int, default=8192, help="Maximum sequence length")
    parser.add_argument("--lora_rank", type=int, default=16, help="LoRA rank dimension")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha parameter")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout")
    parser.add_argument("--eval_samples", type=int, default=20, help="Validation samples used for eval (speed cap)")
    parser.add_argument("--save_steps", type=int, default=100, help="Checkpoint/eval interval in steps")
    parser.add_argument("--loss_chunk_size", type=int, default=512, help="Sequence chunk for the memory-efficient loss")
    parser.add_argument("--max_steps", type=int, default=-1, help="Cap training steps for a pilot (-1 for full epochs)")
    return parser.parse_known_args()[0]


def resolve_model_path(model_id: str) -> str:
    if os.path.exists(model_id):
        return model_id
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        candidates = [
            kaggle_input / "gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2",
            kaggle_input / "gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/1",
            kaggle_input / "models/google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2",
        ]
        for c in candidates:
            if c.exists():
                print(f"[*] Found attached Kaggle model mount: {c}")
                return str(c)
    try:
        import kagglehub
        path = kagglehub.model_download(model_id)
        print(f"[*] Resolved via kagglehub: {path}")
        return path
    except Exception as e:
        print(f"[*] kagglehub unavailable ({e}); using model_id: {model_id}")
        return model_id


def resolve_data_path(file_arg: str, filename: str) -> str:
    if os.path.exists(file_arg):
        return file_arg
    kaggle = Path("/kaggle/input") / "gemma4-swe-curated-traces" / filename
    if kaggle.exists():
        print(f"[*] Found mounted dataset: {kaggle}")
        return str(kaggle)
    return file_arg


def chunked_causal_lm_loss(logits, labels, vocab_size, num_items_in_batch=None,
                           ignore_index=-100, shift_labels=None, chunk_size=512, **kwargs):
    """Drop-in replacement for transformers' ForCausalLMLoss that never materialises
    the full fp32 logits tensor.

    ForCausalLMLoss does `logits = logits.float()`. At 2048 context the fp16 logits
    are ~1 GiB, so the fp32 copy is ~2 GiB - which is exactly what OOM'd GPU 0 on
    Kaggle's 2xT4. Beta: identical semantics (sum/num_items_in_batch when the Trainer
    supplies it, else mean over non-ignored tokens), computed chunk-by-chunk.
    """
    import torch
    import torch.nn.functional as F

    if shift_labels is None:
        labels = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)
        shift_labels = labels[..., 1:].contiguous()

    n = min(logits.size(-2), shift_labels.size(-1))
    flat_logits = logits[..., :n, :].reshape(-1, logits.size(-1))
    flat_labels = shift_labels[..., :n].reshape(-1)

    total = flat_logits.size(0)
    reduction = "sum" if num_items_in_batch is not None else "mean"
    loss_sum = torch.zeros((), dtype=torch.float32, device=flat_logits.device)
    count = 0
    for i in range(0, total, chunk_size):
        lb = flat_labels[i:i + chunk_size]
        lg = flat_logits[i:i + chunk_size].float()
        loss_sum = loss_sum + F.cross_entropy(lg, lb, ignore_index=ignore_index, reduction="sum")
        if reduction == "mean":
            count += int((lb != ignore_index).sum().item())

    if reduction == "sum":
        return loss_sum / num_items_in_batch
    return loss_sum / max(count, 1)


def drop_unused_towers(model):
    """Free the vision/audio encoder towers - we train text-only, so they never run.

    Returns a list of (module_path, param_count) that were dropped.
    """
    removed = []

    def recurse(parent, prefix=""):
        for name, child in list(parent.named_children()):
            if child is None:
                continue
            full = f"{prefix}{name}"
            low = name.lower()
            if any(t in low for t in ("vision_tower", "audio_tower", "vision_model", "audio_model")):
                n = sum(p.numel() for p in child.parameters())
                setattr(parent, name, None)
                removed.append((full, n))
            else:
                recurse(child, full + ".")

    recurse(model)
    return removed


def build_completion_labels(ids, tpl, end_id):
    """Labels for completion-only training: keep tokens inside `<start_of_turn>model`
    turns, mask (-100) everything else. `tpl` is the tokenized `<start_of_turn>model\\n`
    marker; a span runs until the next `<end_of_turn>` (end_id) token."""
    labels = [-100] * len(ids)
    n = len(tpl)
    i = 0
    while i <= len(ids) - n:
        if ids[i:i + n] == tpl:
            j = i + n
            while j < len(ids) and ids[j] != end_id:
                labels[j] = ids[j]
                j += 1
            i = j
        else:
            i += 1
    return labels


def truncate_head_tail(tokenizer, text: str, max_len: int, head_frac: float = 0.5):
    """Fit a trajectory into max_len tokens by keeping BOTH ends.

    Head-only truncation discards the final edit and the submit_patch turn. Keeping
    the head (issue + exploration) and the tail (resolution + submit) preserves both.
    """
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_len:
        return text, len(ids), False
    head_n = int(max_len * head_frac)
    tail_n = max_len - head_n
    head_txt = tokenizer.decode(ids[:head_n], skip_special_tokens=False)
    tail_txt = tokenizer.decode(ids[-tail_n:], skip_special_tokens=False)
    return head_txt + "\n... [MIDDLE COMPACTED FOR CONTEXT] ...\n" + tail_txt, max_len, True


def load_and_truncate(tokenizer, path: str, max_seq_length: int):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    kept, truncated = [], 0
    for rec in records:
        text = rec.get("text")
        if not text:
            continue
        new_text, _, was_trunc = truncate_head_tail(tokenizer, text, max_seq_length)
        truncated += int(was_trunc)
        rec = dict(rec)
        rec["text"] = new_text
        kept.append(rec)
    print(f"  -> {Path(path).name}: total={len(records)} kept={len(kept)} middle_compacted={truncated}")
    return kept


def prepare_model_for_kbit_training_selective(model):
    """PEFT's prepare_model_for_kbit_training minus the embedding-table fp32 upcast.

    For Gemma 4 31B the 256k-vocab embedding is ~1.3B params -> ~5.25 GiB in fp32,
    which alone OOMs a 14.5 GiB T4. Upcasting only 1-D norm/bias params keeps the
    numerical-stability benefit without the memory blowup.
    """
    import torch

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    skipped = ("embed_tokens", "lm_head")
    for name, param in model.named_parameters():
        if (param.dtype in (torch.float16, torch.bfloat16)) and param.__class__.__name__ != "Params4bit":
            if any(s in name for s in skipped):
                continue
            param.data = param.data.to(torch.float32)

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    else:
        def _req_grad(module, _inp, output):
            output.requires_grad_(True)

        model.get_input_embeddings().register_forward_hook(_req_grad)
    return model


def main():
    args = parse_args()

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
        )
    except ImportError as e:
        print(f"[ERROR] Missing ML dependencies: {e}")
        sys.exit(1)

    print("=" * 65)
    print("Gemma 4 SuperAgent: Full-Corpus QLoRA (E08)")
    print(f"Model:       {args.model_id}")
    print(f"LoRA:        rank={args.lora_rank} alpha={args.lora_alpha}")
    print(f"Seq length:  {args.max_seq_length}")
    print("=" * 65)

    model_path = resolve_model_path(args.model_id)
    train_file = resolve_data_path(args.train_file, "train_curated_full.jsonl")
    val_file = resolve_data_path(args.val_file, "val_curated.jsonl")

    use_cuda = torch.cuda.is_available()
    n_gpu = torch.cuda.device_count() if use_cuda else 0
    is_sm80 = use_cuda and torch.cuda.get_device_capability()[0] >= 8
    # Single big GPU (A100/H100): keep it all on one device. Multiple smaller GPUs
    # (e.g. Kaggle 2xT4): "balanced" splits parameters evenly - "auto" piles most of
    # the 4-bit weights on GPU 0 and OOMs on the forward pass.
    device_map = "balanced" if n_gpu > 1 else ("auto" if use_cuda else "cpu")
    print(f"[*] Detected {n_gpu} GPU(s); device_map={device_map}")

    print(f"[*] Loading tokenizer from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # --- tokenize + completion-only masking ---------------------------------
    tpl = tokenizer("<start_of_turn>model\n", add_special_tokens=False)["input_ids"]
    end_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    print(f"[*] Completion template tokens={tpl}  end_of_turn={end_id}")

    def encode(rec):
        ids = tokenizer(rec["text"], add_special_tokens=False)["input_ids"]
        return {"input_ids": ids, "labels": build_completion_labels(ids, tpl, end_id)}

    train_records = load_and_truncate(tokenizer, train_file, args.max_seq_length)
    val_records = load_and_truncate(tokenizer, val_file, args.max_seq_length)

    train_rows, skipped = [], 0
    for r in train_records:
        row = encode(r)
        if not any(l != -100 for l in row["labels"]):
            skipped += 1
            continue
        train_rows.append(row)
    print(f"  -> Train rows with assistant tokens: {len(train_rows)} (skipped {skipped} with no masked tokens)")
    if not train_rows:
        print("[ERROR] No trainable rows. Check the completion template tokenization.")
        sys.exit(1)

    val_rows = []
    for r in val_records[: args.eval_samples]:
        row = encode(r)
        if any(l != -100 for l in row["labels"]):
            val_rows.append(row)
    train_ds = Dataset.from_list(train_rows)
    val_ds = Dataset.from_list(val_rows) if val_rows else None

    # --- model + LoRA --------------------------------------------------------
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if is_sm80 else torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"[*] Loading 4-bit base model (device_map={device_map})...")
    max_memory = None
    if use_cuda:
        # device_map="auto" alone piles ~10 GiB of weights on GPU 0, leaving no room
        # for activations. Cap each GPU so shards are balanced.
        max_memory = {}
        for i in range(torch.cuda.device_count()):
            gib = torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)
            max_memory[i] = f"{int(gib * 0.9)}GiB"
        print(f"[*] max_memory={max_memory}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16 if is_sm80 else torch.float16,
        device_map=device_map,
        max_memory=max_memory,
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training_selective(model)

    # Free the vision/audio towers - our data is text-only, so they never run but still
    # occupy VRAM. Skipped silently if the checkpoint has no such submodules.
    try:
        dropped = drop_unused_towers(model)
        if dropped:
            total = sum(n for _, n in dropped)
            print(f"[*] Dropped unused towers: {dropped} (~{total / 1e9:.2f}B params)")
        else:
            print("[*] No separate vision/audio towers found.")
    except Exception as e:
        print(f"[*] Tower drop skipped ({e})")

    # Chunked loss: never materialise the full fp32 logits copy that OOM'd 2xT4.
    import functools
    model.loss_function = functools.partial(chunked_causal_lm_loss, chunk_size=args.loss_chunk_size)
    print(f"[*] Using chunked causal-LM loss (chunk_size={args.loss_chunk_size})")

    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES_REGEX,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # --- trainer -------------------------------------------------------------
    class PadCollator:
        def __call__(self, features):
            maxlen = max(len(f["input_ids"]) for f in features)
            input_ids, attn, labels = [], [], []
            for f in features:
                pad = maxlen - len(f["input_ids"])
                input_ids.append(f["input_ids"] + [tokenizer.pad_token_id] * pad)
                attn.append([1] * len(f["input_ids"]) + [0] * pad)
                labels.append(f["labels"] + [-100] * pad)
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attn, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            }

    do_eval = val_ds is not None and args.max_steps == -1

    import inspect
    steps_per_epoch = max(1, len(train_rows) // (args.batch_size * args.gradient_accumulation_steps))
    total_steps = args.max_steps if args.max_steps != -1 else steps_per_epoch * args.epochs
    warmup_steps = max(1, int(0.05 * total_steps))

    candidate = dict(
        output_dir="./lora_checkpoints",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,  # transformers >=5.15 removed warmup_ratio
        logging_steps=5,
        eval_strategy="steps" if do_eval else "no",
        eval_steps=args.save_steps,
        save_strategy="steps" if args.max_steps == -1 else "no",
        save_steps=args.save_steps,
        save_total_limit=3,
        load_best_model_at_end=do_eval,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=use_cuda and not is_sm80,
        bf16=is_sm80,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        report_to="none",
    )
    # Tolerate TrainingArguments churn across transformers versions.
    supported = set(inspect.signature(TrainingArguments.__init__).parameters)
    dropped = sorted(k for k in candidate if k not in supported)
    if dropped:
        print(f"[*] Dropping TrainingArguments kwargs unsupported by this transformers: {dropped}")
    targs = TrainingArguments(**{k: v for k, v in candidate.items() if k in supported})

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=PadCollator(),
    )

    print("[*] Starting QLoRA training...")
    train_result = trainer.train()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[*] Saving adapter to {out.resolve()}...")
    trainer.model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))

    print("\n[*] Per-checkpoint evaluation:")
    for state_file in sorted(Path("./lora_checkpoints").glob("checkpoint-*/trainer_state.json")):
        try:
            state = json.loads(state_file.read_text(encoding="utf-8"))
            losses = [round(e["eval_loss"], 4) for e in state.get("log_history", []) if "eval_loss" in e]
            print(f"  {state_file.parent.name}: best={state.get('best_metric')} eval_losses={losses}")
        except Exception as e:
            print(f"  {state_file.parent.name}: (unreadable: {e})")

    m = train_result.metrics
    print("\n" + "=" * 65)
    print("Training complete")
    print(f"  Train Loss:   {m.get('train_loss', float('nan')):.4f}")
    print(f"  Runtime:      {m.get('train_runtime', 0):.1f}s")
    print(f"  Train rows:   {len(train_rows)}")
    print(f"  Saved:        {out.resolve()}")
    print("=" * 65)


if __name__ == "__main__":
    main()
