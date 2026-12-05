# Gemma 4 Developer Agent

My entry for the Kaggle competition
[Google - The Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent).

**Final result: rank 162 of 7,142 teams (top 2.3%), private score 0.18.**

## The task

Build a coding agent on Gemma 4 31B (4-bit, `gemma-4-31b-it-qat-w4a16-ct`) that fixes real bugs
in Python repositories. A submission is a small folder: `agent.yaml`, a system prompt, sampling
settings and time limits. Kaggle runs it offline on hidden tasks and scores the share of tasks
whose tests pass after the agent's patch. Rules that shaped the work:

- one submission per day
- a 12-hour runtime limit for all tasks together
- the score is cut to two decimals, so one task is worth about 0.017

## Result

| Leaderboard | Score | Rank |
|---|---|---|
| Public | 0.20 | 623 |
| Private (final) | 0.18 | 162 of 7,142 |

All 24 submissions with both scores are in [docs/results.md](docs/results.md).

## Why rank 162

Private leaderboard, by score:

| Score | Teams | Ranks |
|---|---|---|
| 0.34 | 1 | 1 |
| 0.22 | 3 | 2-4 |
| 0.20 | 37 | 5-41 |
| **0.18** | **253** | **42-294** |
| 0.17 | 954 | 295-1248 |

1. **The score band.** 0.18 is about 10-11 fixed tasks. Only 41 teams scored higher, and most
   of those by a single task (0.20). One more fixed task would have meant a rank of 41 or better.
2. **The tie.** 253 teams tied at 0.18. Kaggle ranks tied teams by who submitted first. My 0.18
   came from a submission on 12 November, which put me in the middle of the tie (rank 162 within
   ranks 42-294).
3. **Public vs private.** I moved up from public rank 623 to private rank 162. Across my 19 scored
   submissions the public and private scores were almost unrelated (correlation 0.09), and the same
   files can score 1-2 tasks apart on a rerun. Many teams that looked better on the public set
   dropped on the private set.
4. **Which submission it was.** The 0.18 came from the configuration in `best_submission/`, a
   public baseline I chose and packaged (see Credits). My own versions v01-v15 scored 0.10-0.15
   on the private set; one later submission (27 November, files not kept) also reached 0.18.

## What I learned

- **Noise is larger than most changes.** With one submission per day and a score that moves by
  1-2 tasks between identical runs, most prompt and setting changes could not be told apart from
  luck. Changes that looked large on the public set (single agent instead of sub-agents, token
  limits) did not show up on the private set. The right tool is an offline benchmark with repeated
  runs, not the daily leaderboard.
- **The runtime limit is a hard wall.** A 12-minute-per-task version ran past the 12-hour limit and
  scored nothing; a non-integer time limit and an adapter built for another model size were
  rejected. That is why `tools/build_submission.py` validates every folder before it is zipped.
- **Fine-tuning needs enough data to beat the base model.** Two LoRA adapters (0.13 / 0.12 and
  0.17 / 0.15) did not beat the untuned model. The training pipeline in `training/` scales the
  data to about 1,800 curated trajectories.

## Repository

```
best_submission/      the configuration that scored 0.18 private
notebooks/            Kaggle notebook that builds that submission.zip
submissions/v01-v15/  my own versions, in order (scores in docs/results.md)
training/             QLoRA fine-tuning pipeline for Gemma 4 31B
tools/                build_submission.py: validate a folder and build submission.zip
docs/results.md       every submission with public and private score
```

## Build a submission

```bash
pip install pyyaml
python tools/build_submission.py best_submission              # writes submission.zip
python tools/build_submission.py submissions/v13 --output build/submission.zip
```

`--submit` uploads to Kaggle (needs Kaggle API credentials). v14 and v15 use a LoRA adapter whose
weights are too large for git, so they only build after the adapter is placed in
`adapters/main_lora/` inside the folder.

## Fine-tuning pipeline

Trains a rank-16 QLoRA adapter for Gemma 4 31B on resolved Python bug-fix trajectories from
[nvidia/Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces) (CC BY 4.0).

```bash
python training/download_traces.py --num_shards 9          # resolved Python trajectories
python training/curate_dataset.py                          # train/val split with no shared repos
python training/test_trainer_logic.py                      # unit tests, no GPU needed
python training/test_chunked_loss.py                       # needs torch, no GPU needed
bash training/run_on_gpu.sh                                # trains on one 24 GB+ GPU
```

Engineering problems solved to fit a 31B model on small GPUs:

- loss computed in chunks, so the 262k-vocabulary logits are never held in fp32 at once
- only norm layers cast to fp32 (casting the embedding table alone needs about 5 GB)
- vision and audio towers dropped, LoRA scoped to the language model layers
- head and tail truncation, so long trajectories keep both the issue and the final fix
- loss only on the model's turns, with a custom collator (no trl dependency)

## Credits

Built with ideas from public notebooks and discussions in this competition. The configuration in
`best_submission/` is taken unchanged from a
[public Kaggle notebook](https://www.kaggle.com/code/flexonafft/gemma-4-budget-aware-coding-agent-v2);
my part there was choosing it, packaging it reproducibly and checking it byte for byte.
