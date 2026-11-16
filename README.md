# Gemma 4 SuperAgent

> Autonomous Software Engineering Agent for **Google - The Gemma 4 Developer Agent Competition** on Kaggle.

---

## 🏆 Competition Summary

* **Competition Link:** [Google - The Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent)
* **Goal:** Create an autonomous, offline-capable developer agent powered by Google's **Gemma 4** (`gemma-4-31b-it-qat-w4a16-ct`) capable of navigating complex repositories, identifying bug root causes, executing targeted code repairs, verifying fixes via pytest, and producing valid git diff patches.
* **Evaluation Benchmark:** Evaluated against ~120 real-world software engineering tasks (SWE-bench benchmark) inside an isolated Docker sandbox.
* **Format:** Declarative Google ADK submission archive (`submission.zip`) with root-level `agent.yaml`.

---

## 📈 Version Progression & Leaderboard

| Version | Status | Public Score | Key Improvements |
| :--- | :--- | :--- | :--- |
| **v1** | Complete | **0.10** | Baseline multi-agent decomposition (`code_analyzer`, `code_verifier`), strict test protection rules, 5min per-task budget. |
| **v2** | Complete | **0.06** | Multi-agent + thinking 4096 hit vLLM reasoning-drop, 60s timeout killed pytest on large repos (`requests`), turns exhausted. |
| **v3** | Complete | **0.18** | Single-agent budget-fit architecture, increased command timeout (`timeout_seconds: 240`), 28 tool calls, 8min per task. |
| **v4** | Complete | **0.15** | Single-agent, thinking 2048, max output tokens 4096, dual-track reproduction, 3-tier localization. (4096 output cap risked edit truncation). |
| **v5** | Complete | **0.18** | Restored `max_output_tokens: 8192`, calibrated `thinking_budget: 3584`, edit-by-turn-10 rule. Hit the 0.18 ceiling. |
| **v6** | Complete | **0.18** | Traceback-first localization in `/tmp`, context-anchored `edit_file`, verification timeout 300s, 36 calls. (8.0m budget hit 12h global limit). |
| **v7** | Complete | **Error** | Tested `max_time_minutes: 5.2` (float rejected by Kaggle integer schema parser). |
| **v8** | Complete | **Error** | Tested Gemma 2 9B adapter on Gemma 4 31B (dimension mismatch) + invalid `lora_path:` schema key. |
| **v9** | Complete | **0.12** | 16k output tokens caused ~25s/turn generation latency; no emergency gate led to empty diffs on timeout. |
| **v10** | Complete | **0.13** | 5-minute task budget starved complex repos (`sympy`, `scikit-learn`); Turn 18 gate triggered premature partial edits. |
| **v11** | Complete | **0.13** | `python3 -c "import <mod>"` crashed unconfigured repos, triggering self-reversion; 38 calls breached 14k ADK compaction limit. |
| **v12** | Complete | **0.17** | **+30.7% relative rebound** (Ref `57972175`). Anti-compaction sprint (32 calls / 8 min), Turn 22 emergency gate, elimination of fragile import check, multi-tier traceback-first. Solved 10/58 tasks cleanly. |
| **v13** | Complete | **0.18** | Controlled budget recovery (Ref `58010917`). Restored 300s timeout and 36 tool calls, Turn 25 emergency gate, anti-compaction sprint. Re-established top score parity of 0.18 (11/58 tasks). |
| **v14** | Complete | **0.13** | LoRA + sprint combo (Ref `58048914`). External 31B SWE LoRA (`main_lora`, r=16, a=32) bound to `gemma-4-31b-it-qat-w4a16-ct` over the v13 budget. The adapter did **not** beat the base — trained on only ~14 tasks. |
| _(unattributed)_ | Complete | **0.15** | Submission Ref `58186363` (2026-11-10), bundle not recorded in-repo. |
| _(unattributed)_ | Complete | **0.20** | Submission Ref `58264058` (2026-11-12). **Peak observed score** (≈12/58 tasks), bundle not recorded in-repo. |
| **v15** | **Candidate / In progress** | **Pending** | **Trained 31B QLoRA adapter.** Full-corpus training (`experiments/E08_full_lora_training/`) at 16384-token context over the expanded curated traces, checkpoint selected by validation loss, bound to the proven v13/v14 budget. Adapter is the only variable vs. v14. |

---

## 📂 Project Structure

```text
/home/githubdev/Gemma-4/
├── submission.zip                   # 📦 Active submission archive (v8, 86.3 MB)
├── submission_v8/                   # 🚀 Version 8 configuration bundle (LoRA + Top-3 Runtime)
│   ├── agent.yaml                   # ⚙️ Manifest with lora_path: adapters/main_lora/
│   ├── eval_config.yaml             # ⏱️ 26 tool calls, 240s timeout, integer 5min/task, 60 turns
│   ├── adapters/main_lora/          # 🧠 Fine-tuned LoRA weights (108 MB safetensors)
│   ├── configs/
│   │   └── sampling.yaml            # 🧠 Thinking: 3584 tokens, max output: 8192, temp: 0.2
│   └── prompts/
│       └── system.md                # ⚡ High-speed traceback-first system prompt
├── submission_v7/                   # 📁 Version 7 configuration bundle
├── submission_v6/                   # 📁 Version 6 configuration bundle (Score: 0.18)
├── submission_v5/                   # 📁 Version 5 configuration bundle (Score: 0.18)
├── submission_v4/                   # 📁 Version 4 configuration bundle (Score: 0.15)
├── submission_v2/                   # 📁 Version 2 configuration bundle (Score: 0.06)
├── submission_v1/                   # 📁 Version 1 configuration bundle (Score: 0.10)
├── training/                        # 🏋️ Standalone QLoRA training pipeline on NVIDIA SWE-Traces
├── build_and_validate.py            # 🛠️ Validation, packager, and Kaggle API submitter
└── README.md                        # 📖 Documentation
```

---

## 🧠 Version 7 Architectural Enhancements (Top-3 Breakthrough)

1. **12-Hour Global Limit Calibration (`max_time_minutes: 5.2`):**
   - In 12 hours (720 minutes), 120 tasks $\times$ 5.2 min = 624 minutes, leaving a 96-minute safety cushion.
   - **Guarantees that 100% of all public and private tasks are executed**. Previous runs at 8.0 min timed out after ~90 tasks, leaving ~30 tasks (including ~15 public tasks) unattempted!
2. **Traceback-Driven Localization in `/tmp`:**
   - Rather than grepping blindly across 1,000+ files, running the problem reproduction snippet in `/tmp` triggers a Python stack trace that outputs the exact culprit file and line number in `/workspace/` in <1 second.
3. **Context-Anchored `edit_file` Protocol ($\ge 3$ lines):**
   - Mandates $\ge 3$ lines of surrounding unchanged context in `old_str` before and after modifications, preventing ambiguous single-line replacement errors in quantized models.
4. **Mandatory Syntax Gate (`py_compile`) & Self-Healing Rollback:**
   - Catches syntax/indentation errors immediately after editing and cleanly reverts broken edits after 2 failed attempts.
5. **Turn 18 Rapid Submission Gate:**
   - At Turn 18, if any non-empty diff compiles cleanly, the agent sanitizes tests (`git checkout -- tests/`) and submits immediately, preventing wasted turns and timeouts.

---

## 🚀 Rebuilding & Submitting

### Build & Submit v7 via CLI:
```bash
python3 build_and_validate.py --version v7 --submit
```

### Build without submitting:
```bash
python3 build_and_validate.py --version v7
```
