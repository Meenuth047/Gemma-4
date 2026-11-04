# Experiment E01: Gemma 4 Baseline Reproduction

## 1. Objective
Establish and verify the exact configuration baseline that achieved our highest verified public score of **0.18** on the Kaggle leaderboard (Submissions `56933906` [v3], `57168229` [v5], and `57256786` [v6], Rank 388).

---

## 2. Baseline Architecture Invariants

- **Base Model:** `gemma-4-31b-it-qat-w4a16-ct`
- **Sampling Parameters:**
  - `temperature: 0.2`
  - `top_p: 0.95`
  - `max_output_tokens: 8192`
  - `thinking_budget: 3584`
- **Evaluation Budget:**
  - `max_time_minutes: 8` (integer)
  - `timeout_seconds: 300`
  - `verification_timeout_seconds: 300`
  - `max_tool_calls: 36`
  - `max_turns: 80`
- **Key Prompt Rules:**
  - Fast traceback reproduction in `/tmp/reproduce.py`
  - Context-anchored `edit_file` ($\ge 3$ unchanged context lines)
  - Mandatory `py_compile` check
  - Emergency submission gate at Turn 26

---

## 3. Verification Evidence
Executed `experiments/E01_baseline_reproduction/verify_baseline.py`:
- All manifests, configurations, and prompts verified without discrepancies.
- Root `submission.zip` SHA-256 confirmed identical to baseline `5558f9b6ceed3ecb...`.
